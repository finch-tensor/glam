module Glam_betweenness

using Finch

const GLAM_ARG_NAMES = ("G", "S", )

first_arg(x, y...) = x
# Python modes count from the last Julia axis, starting at 0.
finch_size(t, mode) = size(t)[length(size(t)) - mode]

# The value of the 0-d tensor t, which a kernel takes as a Finch.Scalar.
function glam_scalar_value(t)
    val = t.lvl.val
    return isempty(val) ? Finch.fill_value(t) : val[1]
end

# Store the value of the Finch.Scalar s, which a kernel ran on, in the 0-d
# tensor t it stands for.
function glam_scalar_store!(t, s)
    val = t.lvl.val
    isempty(val) ? push!(val, s.val) : (val[1] = s.val)
    return t
end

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
# arguments: S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_nnz_count#37 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, #unvisited_nnz_count#37
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v7 = Finch.Scalar{0, Int64}(0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = Finch.Scalar{false, Bool}(false)
        v12 = Finch.Scalar{0, Int64}(0)
        v13 = 1
        v14 = 1
        v17 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_7d18a60f39c0446398e9b3f7eaa7dc5a_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v17,v18)
        v9 .= 0.0
        for v32 = 1:v13
            for v33 = 1:v14
                let v34 = v0[v33,v32]
                    if !isequal(ifelse(v34,1.0,0.0),0.0)
                        v9[v33,v32] <<Finch.initwrite(0.0)>>= ifelse(v34,1.0,0.0)
                    end
                end
            end
        end
        v1 .= 0.0
        v12 .= 0
        for v35 = 1:v17
            for v36 = 1:v18
                v2[v36,v35] := true
                v12[] += !isequal(true,false)
            end
        end
        v10[] := 0
        v11[] := true
        return v3,v4,v5,v6,v10,v9,v7,v11,v1,v2,v8,v12
    end
end)

function kernel_7d18a60f39c0446398e9b3f7eaa7dc5a(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v17, v18)
    glam_s_v7 = Finch.Scalar{0, Int64}(glam_scalar_value(v7))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_results = kernel_7d18a60f39c0446398e9b3f7eaa7dc5a_scalars(v0, v1, v2, v3, v4, v5, v6, glam_s_v7, v8, v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, v17, v18)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    return map(x -> x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v7 ? v7 : x, glam_results)
end

# block kernel 1
# arguments: #frontier#6 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#17 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_in_dense#20 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #frontier#6, #frontier_alt#17, #frontier_in_dense#20, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v6 = Finch.Scalar{0, Int64}(0)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Scalar{0, Int64}(0)
        v9 = Finch.Scalar{false, Bool}(false)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_707fa7ed6d194e2abae4b7fcbbff3b85_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v13[] := false
        return v0,v1,v13,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12
    end
end)

function kernel_707fa7ed6d194e2abae4b7fcbbff3b85(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13)
    glam_s_v6 = Finch.Scalar{0, Int64}(glam_scalar_value(v6))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{false, Bool}(glam_scalar_value(v9))
    glam_s_v13 = Finch.Scalar{false, Bool}(glam_scalar_value(v13))
    glam_results = kernel_707fa7ed6d194e2abae4b7fcbbff3b85_scalars(v0, v1, v2, v3, v4, v5, glam_s_v6, v7, glam_s_v8, glam_s_v9, v10, v11, v12, glam_s_v13)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v13, glam_s_v13)
    return map(x -> x === glam_s_v13 ? v13 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v6 ? v6 : x, glam_results)
end

# block kernel 2
# arguments: #frontier#6 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#17 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_in_dense#20 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#33 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_dense#36 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #frontier#6, #frontier_alt#17, #frontier_in_dense#20, #unvisited_alt#33, #unvisited_in_dense#36, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v2 = Finch.Scalar{false, Bool}(false)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v8 = Finch.Scalar{0, Int64}(0)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = Finch.Scalar{false, Bool}(false)
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_c0d6645881dc4d7ba0ab57b1abb82566_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v15[] := true
        return v0,v1,v2,v3,v15,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14
    end
end)

function kernel_c0d6645881dc4d7ba0ab57b1abb82566(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_s_v15 = Finch.Scalar{false, Bool}(glam_scalar_value(v15))
    glam_results = kernel_c0d6645881dc4d7ba0ab57b1abb82566_scalars(v0, v1, glam_s_v2, v3, v4, v5, v6, v7, glam_s_v8, v9, glam_s_v10, glam_s_v11, v12, v13, v14, glam_s_v15)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v15, glam_s_v15)
    return map(x -> x === glam_s_v15 ? v15 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v8 ? v8 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 3
# arguments: ##frontier#6_alt#81 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier#6 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#17 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_in_dense#20 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#33 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#36 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#6_in_dense#84 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#6_alt#81, ##frontier#6_in_dense#84, #frontier#6, #frontier_alt#17, #frontier_in_dense#20, #unvisited_alt#33, #unvisited_in_dense#36, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v3 = Finch.Scalar{false, Bool}(false)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Scalar{false, Bool}(false)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Scalar{0, Int64}(0)
        v13 = Finch.Scalar{false, Bool}(false)
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_041805705995450bb3eb594d02655024_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v17[] := false
        return v0,v17,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16
    end
end)

function kernel_041805705995450bb3eb594d02655024(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17)
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{false, Bool}(glam_scalar_value(v13))
    glam_s_v17 = Finch.Scalar{false, Bool}(glam_scalar_value(v17))
    glam_results = kernel_041805705995450bb3eb594d02655024_scalars(v0, v1, v2, glam_s_v3, v4, glam_s_v5, v6, v7, v8, v9, glam_s_v10, v11, glam_s_v12, glam_s_v13, v14, v15, v16, glam_s_v17)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v17, glam_s_v17)
    return map(x -> x === glam_s_v17 ? v17 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v10 ? v10 : x === glam_s_v5 ? v5 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 4
# arguments: d :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#6_alt#81 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#108 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#138 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#93 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#6 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#17 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_in_dense#20 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#33 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#36 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##frontier#6_alt#81, #G_stored#108, #G_stored#123, #G_stored#138, #G_stored#93, #frontier#6, #frontier_alt#17, #frontier_in_dense#20, #unvisited_alt#33, #unvisited_in_dense#36, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Scalar{0, Int64}(0)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v8 = Finch.Scalar{false, Bool}(false)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Scalar{false, Bool}(false)
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Scalar{0, Int64}(0)
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
    Finch.@finch_kernel function kernel_2526051f5e994edd863697fa561a8ff4_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v0[] += 1
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v0,v15,v16,v17,v18,v19
    end
end)

function kernel_2526051f5e994edd863697fa561a8ff4(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19)
    glam_s_v0 = Finch.Scalar{0, Int64}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v8 = Finch.Scalar{false, Bool}(glam_scalar_value(v8))
    glam_s_v10 = Finch.Scalar{false, Bool}(glam_scalar_value(v10))
    glam_s_v16 = Finch.Scalar{0, Int64}(glam_scalar_value(v16))
    glam_results = kernel_2526051f5e994edd863697fa561a8ff4_scalars(glam_s_v0, v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, v7, glam_s_v8, v9, glam_s_v10, v11, v12, v13, v14, v15, glam_s_v16, v17, v18, v19)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v16, glam_s_v16)
    return map(x -> x === glam_s_v16 ? v16 : x === glam_s_v10 ? v10 : x === glam_s_v8 ? v8 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 5
# arguments: paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#17 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), ##frontier#6_alt#81 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#108 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#138 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#93 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#6 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#33 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#36 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #init_arg#13 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##frontier#6_alt#81, #G_stored#108, #G_stored#123, #G_stored#138, #G_stored#93, #frontier#6, #frontier_alt#17, #unvisited_alt#33, #unvisited_in_dense#36, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v2 = Finch.Scalar{0, Int64}(0)
        v3 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Scalar{false, Bool}(false)
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Scalar{0, Int64}(0)
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Scalar{0, Int64}(0)
        v20 = 1
        v21 = 1
    Finch.@finch_kernel function kernel_38c8bc4c64644cd790c222434016425e_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        for v45 = 1:v20
            for v46 = 1:v21
                v0[v46,v45] += v1[v46,v45]
            end
        end
        v19[] := (v2[] - 1)
        for v47 = 1:v20
            for v48 = 1:v21
                let v49 = v1[v48,v47]
                    if !isequal((v49 > 0.0),false)
                        v3[v48,v47,identity(v19[] + 1)] <<Finch.initwrite(false)>>= (v49 > 0.0)
                    end
                end
            end
        end
        return v4,v5,v6,v7,v8,v9,v1,v10,v11,v12,v3,v13,v14,v2,v15,v16,v0,v17,v18
    end
end)

function kernel_38c8bc4c64644cd790c222434016425e(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21)
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_s_v16 = Finch.Scalar{0, Int64}(glam_scalar_value(v16))
    glam_s_v19 = Finch.Scalar{0, Int64}(glam_scalar_value(v19))
    glam_results = kernel_38c8bc4c64644cd790c222434016425e_scalars(v0, v1, glam_s_v2, v3, v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, v9, v10, glam_s_v11, v12, v13, v14, v15, glam_s_v16, v17, v18, glam_s_v19, v20, v21)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v16, glam_s_v16)
    glam_scalar_store!(v19, glam_s_v19)
    return map(x -> x === glam_s_v19 ? v19 : x === glam_s_v16 ? v16 : x === glam_s_v11 ? v11 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 6
# arguments: #unvisited_stored#41 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#42 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#39 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#40 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#6_alt#81 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#108 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#138 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#93 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#6 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#17 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#33 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_est#43 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_use_dense#38 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#6_alt#81, #G_stored#108, #G_stored#123, #G_stored#138, #G_stored#93, #frontier#6, #frontier_alt#17, #unvisited_alt#33, #unvisited_use_dense#38, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Scalar{0, Int64}(0)
        v3 = Finch.Scalar{0, Int64}(0)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v16 = Finch.Scalar{0, Int64}(0)
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Scalar{0, Int64}(0)
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v22 = Finch.Scalar{0.0, Float64}(0.0)
        v23 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_f8a76c64c3164d99b298e82b2887d8c3_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
        v22[] := min((v0[] * v1[]),(v2[] * v3[]))
        v23[] := (v22[] > (0.04 * (v2[] * v3[])))
        return v4,v5,v6,v7,v8,v9,v10,v11,v23,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21
    end
end)

function kernel_f8a76c64c3164d99b298e82b2887d8c3(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0, Int64}(glam_scalar_value(v3))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v16 = Finch.Scalar{0, Int64}(glam_scalar_value(v16))
    glam_s_v18 = Finch.Scalar{0, Int64}(glam_scalar_value(v18))
    glam_s_v22 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v22))
    glam_s_v23 = Finch.Scalar{false, Bool}(glam_scalar_value(v23))
    glam_results = kernel_f8a76c64c3164d99b298e82b2887d8c3_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, v9, v10, v11, v12, v13, v14, v15, glam_s_v16, v17, glam_s_v18, v19, v20, v21, glam_s_v22, glam_s_v23)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v16, glam_s_v16)
    glam_scalar_store!(v18, glam_s_v18)
    glam_scalar_store!(v22, glam_s_v22)
    glam_scalar_store!(v23, glam_s_v23)
    return map(x -> x === glam_s_v23 ? v23 : x === glam_s_v22 ? v22 : x === glam_s_v18 ? v18 : x === glam_s_v16 ? v16 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 7
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#17 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#6_alt#81 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#108 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#138 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#93 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#6 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#33 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_nnz_count#37 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_nnz_delta#744 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##frontier#6_alt#81, #G_stored#108, #G_stored#123, #G_stored#138, #G_stored#93, #frontier#6, #frontier_alt#17, #unvisited_alt#33, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, #unvisited_nnz_count#37
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Scalar{0, Int64}(0)
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Scalar{0, Int64}(0)
        v19 = Finch.Scalar{0, Int64}(0)
        v20 = 1
        v21 = 1
    Finch.@finch_kernel function kernel_74b083563eda430b9be9ad1d2025995b_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        v19 .= 0
        for v45 = 1:v20
            for v46 = 1:v21
                v19[] += Finch.and(v0[v46,v45],!(isequal(v1[v46,v45],0.0)))
            end
        end
        v18[] += -(v19[])
        for v47 = 1:v20
            for v48 = 1:v21
                v0[v48,v47] &= isequal(v1[v48,v47],0.0)
            end
        end
        return v2,v3,v4,v5,v6,v7,v1,v8,v9,v10,v11,v12,v13,v14,v15,v16,v0,v17,v18
    end
end)

function kernel_74b083563eda430b9be9ad1d2025995b(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_s_v15 = Finch.Scalar{0, Int64}(glam_scalar_value(v15))
    glam_s_v18 = Finch.Scalar{0, Int64}(glam_scalar_value(v18))
    glam_s_v19 = Finch.Scalar{0, Int64}(glam_scalar_value(v19))
    glam_results = kernel_74b083563eda430b9be9ad1d2025995b_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, v8, v9, v10, v11, v12, glam_s_v13, v14, glam_s_v15, v16, v17, glam_s_v18, glam_s_v19, v20, v21)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v18, glam_s_v18)
    glam_scalar_store!(v19, glam_s_v19)
    return map(x -> x === glam_s_v19 ? v19 : x === glam_s_v18 ? v18 : x === glam_s_v15 ? v15 : x === glam_s_v13 ? v13 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 8
# arguments: #unvisited_stored#44 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#45 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#46 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#47 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#6_alt#81 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#108 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#138 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#93 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#6 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#17 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#33 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#38 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_to_sparse#48 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#6_alt#81, #G_stored#108, #G_stored#123, #G_stored#138, #G_stored#93, #frontier#6, #frontier_alt#17, #unvisited_alt#33, #unvisited_to_sparse#48, #unvisited_use_dense#38, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Scalar{0, Int64}(0)
        v3 = Finch.Scalar{0, Int64}(0)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v16 = Finch.Scalar{0, Int64}(0)
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Scalar{0, Int64}(0)
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v22 = Finch.Scalar{false, Bool}(false)
        v23 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_559f132c2015417e9a1806e7fb3f3f9a_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
        v22[] := ((v0[] * v1[]) > (0.04 * (v2[] * v3[])))
        v23 .= false
        v23[] <<Finch.initwrite(false)>>= !(v22[])
        return v4,v5,v6,v7,v8,v9,v10,v11,v23,v22,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21
    end
end)

function kernel_559f132c2015417e9a1806e7fb3f3f9a(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0, Int64}(glam_scalar_value(v3))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v16 = Finch.Scalar{0, Int64}(glam_scalar_value(v16))
    glam_s_v18 = Finch.Scalar{0, Int64}(glam_scalar_value(v18))
    glam_s_v22 = Finch.Scalar{false, Bool}(glam_scalar_value(v22))
    glam_s_v23 = Finch.Scalar{false, Bool}(glam_scalar_value(v23))
    glam_results = kernel_559f132c2015417e9a1806e7fb3f3f9a_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, v9, v10, v11, v12, v13, v14, v15, glam_s_v16, v17, glam_s_v18, v19, v20, v21, glam_s_v22, glam_s_v23)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v16, glam_s_v16)
    glam_scalar_store!(v18, glam_s_v18)
    glam_scalar_store!(v22, glam_s_v22)
    glam_scalar_store!(v23, glam_s_v23)
    return map(x -> x === glam_s_v23 ? v23 : x === glam_s_v22 ? v22 : x === glam_s_v18 ? v18 : x === glam_s_v16 ? v16 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 9
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#6_alt#81 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#108 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#138 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#93 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#6 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#17 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#38 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#33 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#6_alt#81, #G_stored#108, #G_stored#123, #G_stored#138, #G_stored#93, #frontier#6, #frontier_alt#17, #unvisited_alt#33, #unvisited_use_dense#38, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v8 = Finch.Scalar{false, Bool}(false)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Scalar{0, Int64}(0)
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v19 = 1
        v20 = 1
    Finch.@finch_kernel function kernel_ddcfb84b8ea84706899dd9c1bc93885d_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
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

function kernel_ddcfb84b8ea84706899dd9c1bc93885d(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20)
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v8 = Finch.Scalar{false, Bool}(glam_scalar_value(v8))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_s_v15 = Finch.Scalar{0, Int64}(glam_scalar_value(v15))
    glam_results = kernel_ddcfb84b8ea84706899dd9c1bc93885d_scalars(v0, v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, v7, glam_s_v8, v9, v10, v11, v12, glam_s_v13, v14, glam_s_v15, v16, v17, v18, v19, v20)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v15, glam_s_v15)
    return map(x -> x === glam_s_v15 ? v15 : x === glam_s_v13 ? v13 : x === glam_s_v8 ? v8 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 10
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#17 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#6_alt#81 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#108 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#138 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#93 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#6 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#38 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#33 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#6_alt#81, #G_stored#108, #G_stored#123, #G_stored#138, #G_stored#93, #frontier#6, #frontier_alt#17, #unvisited_alt#33, #unvisited_use_dense#38, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Scalar{false, Bool}(false)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Scalar{0, Int64}(0)
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v19 = 1
        v20 = 1
    Finch.@finch_kernel function kernel_e474d51df7e44ebdb3d68b30d43f6762_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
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

function kernel_e474d51df7e44ebdb3d68b30d43f6762(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v8 = Finch.Scalar{false, Bool}(glam_scalar_value(v8))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_s_v15 = Finch.Scalar{0, Int64}(glam_scalar_value(v15))
    glam_results = kernel_e474d51df7e44ebdb3d68b30d43f6762_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, glam_s_v8, v9, v10, v11, v12, glam_s_v13, v14, glam_s_v15, v16, v17, v18, v19, v20)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v15, glam_s_v15)
    return map(x -> x === glam_s_v15 ? v15 : x === glam_s_v13 ? v13 : x === glam_s_v8 ? v8 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 11
# arguments: ##unvisited_alt#33_stored#51 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##unvisited_alt#33_stored#52 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#49 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#50 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#6_alt#81 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#108 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#138 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#93 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#6 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#17 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#33 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_est#53 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_use_dense#38 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#6_alt#81, #G_stored#108, #G_stored#123, #G_stored#138, #G_stored#93, #frontier#6, #frontier_alt#17, #unvisited_alt#33, #unvisited_use_dense#38, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_f8a76c64c3164d99b298e82b2887d8c3

# block kernel 12
# arguments: #unvisited_alt#33 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#17 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#6_alt#81 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#108 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#138 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#93 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#6 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #unvisited_nnz_count#37 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##frontier#6_alt#81, #G_stored#108, #G_stored#123, #G_stored#138, #G_stored#93, #frontier#6, #frontier_alt#17, #unvisited_alt#33, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, #unvisited_nnz_count#37
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v12 = Finch.Scalar{0, Int64}(0)
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Scalar{0, Int64}(0)
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v18 = Finch.Scalar{0, Int64}(0)
        v19 = 1
        v20 = 1
    Finch.@finch_kernel function kernel_cb404c954a104a88967f46d921321137_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v17 .= false
        v18 .= 0
        for v44 = 1:v19
            for v45 = 1:v20
                let v46 = v1[v45,v44]
                    let v47 = v0[v45,v44]
                        v17[v45,v44] <<Finch.initwrite(false)>>= Finch.and(v47,isequal(v46,0.0))
                        v18[] += !isequal(Finch.and(v47,isequal(v46,0.0)),false)
                    end
                end
            end
        end
        return v2,v3,v4,v5,v6,v7,v1,v0,v8,v9,v10,v11,v12,v13,v14,v15,v17,v16,v18
    end
end)

function kernel_cb404c954a104a88967f46d921321137(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_s_v14 = Finch.Scalar{0, Int64}(glam_scalar_value(v14))
    glam_s_v18 = Finch.Scalar{0, Int64}(glam_scalar_value(v18))
    glam_results = kernel_cb404c954a104a88967f46d921321137_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, v8, v9, v10, v11, glam_s_v12, v13, glam_s_v14, v15, v16, v17, glam_s_v18, v19, v20)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v18, glam_s_v18)
    return map(x -> x === glam_s_v18 ? v18 : x === glam_s_v14 ? v14 : x === glam_s_v12 ? v12 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 13
# arguments: #unvisited_stored#54 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#55 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#56 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#57 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#6_alt#81 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#108 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#138 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#93 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#6 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#17 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#33 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#38 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_to_sparse#58 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#6_alt#81, #G_stored#108, #G_stored#123, #G_stored#138, #G_stored#93, #frontier#6, #frontier_alt#17, #unvisited_alt#33, #unvisited_to_sparse#58, #unvisited_use_dense#38, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_559f132c2015417e9a1806e7fb3f3f9a

# block kernel 14
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#6_alt#81 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#108 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#138 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#93 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#6 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#17 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#38 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#33 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#6_alt#81, #G_stored#108, #G_stored#123, #G_stored#138, #G_stored#93, #frontier#6, #frontier_alt#17, #unvisited_alt#33, #unvisited_use_dense#38, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_ddcfb84b8ea84706899dd9c1bc93885d

# block kernel 15
# arguments: #unvisited_alt#33 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#17 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#6_alt#81 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#108 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#138 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#93 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#6 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#38 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##frontier#6_alt#81, #G_stored#108, #G_stored#123, #G_stored#138, #G_stored#93, #frontier#6, #frontier_alt#17, #unvisited_alt#33, #unvisited_use_dense#38, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Scalar{false, Bool}(false)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Scalar{0, Int64}(0)
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v19 = 1
        v20 = 1
    Finch.@finch_kernel function kernel_5ccd8ca05c8e452283a81ccb42f5b410_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        for v44 = 1:v19
            for v45 = 1:v20
                v0[v45,v44] &= isequal(v1[v45,v44],0.0)
            end
        end
        return v2,v3,v4,v5,v6,v7,v1,v0,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18
    end
end)

function kernel_5ccd8ca05c8e452283a81ccb42f5b410(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v8 = Finch.Scalar{false, Bool}(glam_scalar_value(v8))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_s_v15 = Finch.Scalar{0, Int64}(glam_scalar_value(v15))
    glam_results = kernel_5ccd8ca05c8e452283a81ccb42f5b410_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, glam_s_v8, v9, v10, v11, v12, glam_s_v13, v14, glam_s_v15, v16, v17, v18, v19, v20)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v15, glam_s_v15)
    return map(x -> x === glam_s_v15 ? v15 : x === glam_s_v13 ? v13 : x === glam_s_v8 ? v8 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 16
# arguments: #unvisited_use_dense#38 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#6_alt#81 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#108 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#138 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#93 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#6 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#17 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#33 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_dense#36 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#6_alt#81, #G_stored#108, #G_stored#123, #G_stored#138, #G_stored#93, #frontier#6, #frontier_alt#17, #unvisited_alt#33, #unvisited_in_dense#36, #unvisited_use_dense#38, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Scalar{false, Bool}(false)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Scalar{0, Int64}(0)
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_d8506a4adaca45468cbb00da9cc40bac_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v19 .= false
        v19[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v5,v6,v7,v8,v19,v0,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18
    end
end)

function kernel_d8506a4adaca45468cbb00da9cc40bac(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_s_v15 = Finch.Scalar{0, Int64}(glam_scalar_value(v15))
    glam_s_v19 = Finch.Scalar{false, Bool}(glam_scalar_value(v19))
    glam_results = kernel_d8506a4adaca45468cbb00da9cc40bac_scalars(glam_s_v0, v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, v7, v8, v9, v10, v11, v12, glam_s_v13, v14, glam_s_v15, v16, v17, v18, glam_s_v19)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v19, glam_s_v19)
    return map(x -> x === glam_s_v19 ? v19 : x === glam_s_v15 ? v15 : x === glam_s_v13 ? v13 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 17
# arguments: ##frontier_alt#17_size#89 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_stored#90 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#17_size#91 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_size#92 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#93 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#94 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#6_alt#81_size#87 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#6_alt#81_size#88 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#6_alt#81 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#108 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#138 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#6 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#17 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#33 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#36 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#6_est#95 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#6_use_dense#86 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#6_alt#81, ##frontier#6_use_dense#86, #G_stored#108, #G_stored#123, #G_stored#138, #G_stored#93, #frontier#6, #frontier_alt#17, #unvisited_alt#33, #unvisited_in_dense#36, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Scalar{0, Int64}(0)
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Scalar{0, Int64}(0)
        v3 = Finch.Scalar{0, Int64}(0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0, Int64}(0)
        v7 = Finch.Scalar{0, Int64}(0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Scalar{false, Bool}(false)
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v20 = Finch.Scalar{0, Int64}(0)
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v22 = Finch.Scalar{0, Int64}(0)
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v26 = Finch.Scalar{0.0, Float64}(0.0)
        v27 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_6a57f21c670c4f7795ff240675e4cc74_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27)
        v26[] := min(((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)) * max(min(v4[],v5[]),1)),(v6[] * v7[]))
        v27[] := (v26[] > (0.04 * (v6[] * v7[])))
        return v8,v27,v9,v10,v11,v4,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25
    end
end)

function kernel_6a57f21c670c4f7795ff240675e4cc74(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27)
    glam_s_v0 = Finch.Scalar{0, Int64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0, Int64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0, Int64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0, Int64}(glam_scalar_value(v7))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v15 = Finch.Scalar{false, Bool}(glam_scalar_value(v15))
    glam_s_v20 = Finch.Scalar{0, Int64}(glam_scalar_value(v20))
    glam_s_v22 = Finch.Scalar{0, Int64}(glam_scalar_value(v22))
    glam_s_v26 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v26))
    glam_s_v27 = Finch.Scalar{false, Bool}(glam_scalar_value(v27))
    glam_results = kernel_6a57f21c670c4f7795ff240675e4cc74_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, v12, v13, v14, glam_s_v15, v16, v17, v18, v19, glam_s_v20, v21, glam_s_v22, v23, v24, v25, glam_s_v26, glam_s_v27)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v20, glam_s_v20)
    glam_scalar_store!(v22, glam_s_v22)
    glam_scalar_store!(v26, glam_s_v26)
    glam_scalar_store!(v27, glam_s_v27)
    return map(x -> x === glam_s_v27 ? v27 : x === glam_s_v26 ? v26 : x === glam_s_v22 ? v22 : x === glam_s_v20 ? v20 : x === glam_s_v15 ? v15 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 18
# arguments: #frontier_alt#17 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_stored#108 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#138 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#93 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#6 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#33 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#36 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#6_alt#81 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ###frontier#6_alt#81_nnz_count#85 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##frontier#6_alt#81, #G_stored#108, #G_stored#123, #G_stored#138, #G_stored#93, #frontier#6, #frontier_alt#17, #unvisited_alt#33, #unvisited_in_dense#36, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ###frontier#6_alt#81_nnz_count#85
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Scalar{false, Bool}(false)
        v10 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Scalar{0, Int64}(0)
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v19 = Finch.Scalar{0, Int64}(0)
        v20 = 1
        v21 = 1
        v23 = 1
    Finch.@finch_kernel function kernel_e5b954b7b3d44bafa161e2897709bdbc_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v23)
        v18 .= 0.0
        for v45 = 1:v20
            for v46 = 1:v21
                let v47 = v0[v46,v45]
                    if !isequal(v47,0.0)
                        for v48 = 1:v23
                            v18[v48,v45] += ((v47 * v1[v48,v46]) * v2[v48,v45])
                        end
                    end
                end
            end
        end
        v19 .= 0
        for v49 = 1:v20
            for v50 = 1:v23
                v19[] += !isequal(v18[v50,v49],0.0)
            end
        end
        return v18,v3,v4,v5,v6,v7,v0,v8,v9,v1,v10,v11,v12,v13,v14,v15,v16,v2,v17,v19
    end
end)

function kernel_e5b954b7b3d44bafa161e2897709bdbc(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v23)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v9 = Finch.Scalar{false, Bool}(glam_scalar_value(v9))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_s_v15 = Finch.Scalar{0, Int64}(glam_scalar_value(v15))
    glam_s_v19 = Finch.Scalar{0, Int64}(glam_scalar_value(v19))
    glam_results = kernel_e5b954b7b3d44bafa161e2897709bdbc_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, v8, glam_s_v9, v10, v11, v12, glam_s_v13, v14, glam_s_v15, v16, v17, v18, glam_s_v19, v20, v21, v23)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v19, glam_s_v19)
    return map(x -> x === glam_s_v19 ? v19 : x === glam_s_v15 ? v15 : x === glam_s_v13 ? v13 : x === glam_s_v9 ? v9 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 19
# arguments: ###frontier#6_alt#81_stored#96 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#6_alt#81_stored#97 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#6_alt#81_size#98 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#6_alt#81_size#99 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#6_alt#81 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#108 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#138 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#93 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#6 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#17 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#33 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#36 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#6_use_dense#86 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#6_to_sparse#100 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#6_alt#81, ##frontier#6_to_sparse#100, ##frontier#6_use_dense#86, #G_stored#108, #G_stored#123, #G_stored#138, #G_stored#93, #frontier#6, #frontier_alt#17, #unvisited_alt#33, #unvisited_in_dense#36, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Scalar{0, Int64}(0)
        v3 = Finch.Scalar{0, Int64}(0)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Scalar{false, Bool}(false)
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v17 = Finch.Scalar{0, Int64}(0)
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Scalar{0, Int64}(0)
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v23 = Finch.Scalar{false, Bool}(false)
        v24 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_972b5c1242ed4730b4cb9dc2bea279b9_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
        v23[] := ((v0[] * v1[]) > (0.04 * (v2[] * v3[])))
        v24 .= false
        v24[] <<Finch.initwrite(false)>>= !(v23[])
        return v4,v24,v23,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22
    end
end)

function kernel_972b5c1242ed4730b4cb9dc2bea279b9(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0, Int64}(glam_scalar_value(v3))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v12 = Finch.Scalar{false, Bool}(glam_scalar_value(v12))
    glam_s_v17 = Finch.Scalar{0, Int64}(glam_scalar_value(v17))
    glam_s_v19 = Finch.Scalar{0, Int64}(glam_scalar_value(v19))
    glam_s_v23 = Finch.Scalar{false, Bool}(glam_scalar_value(v23))
    glam_s_v24 = Finch.Scalar{false, Bool}(glam_scalar_value(v24))
    glam_results = kernel_972b5c1242ed4730b4cb9dc2bea279b9_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, v9, v10, v11, glam_s_v12, v13, v14, v15, v16, glam_s_v17, v18, glam_s_v19, v20, v21, v22, glam_s_v23, glam_s_v24)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v17, glam_s_v17)
    glam_scalar_store!(v19, glam_s_v19)
    glam_scalar_store!(v23, glam_s_v23)
    glam_scalar_store!(v24, glam_s_v24)
    return map(x -> x === glam_s_v24 ? v24 : x === glam_s_v23 ? v23 : x === glam_s_v19 ? v19 : x === glam_s_v17 ? v17 : x === glam_s_v12 ? v12 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 20
# arguments: ##frontier#6_alt#81 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#6_use_dense#86 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#108 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#138 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#93 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#17 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#33 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#36 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#6 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##frontier#6_alt#81, ##frontier#6_use_dense#86, #G_stored#108, #G_stored#123, #G_stored#138, #G_stored#93, #frontier#6, #frontier_alt#17, #unvisited_alt#33, #unvisited_in_dense#36, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v1 = Finch.Scalar{false, Bool}(false)
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Scalar{false, Bool}(false)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Scalar{0, Int64}(0)
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v20 = 1
        v21 = 1
    Finch.@finch_kernel function kernel_1b8d5dded0d44c24b3168b73354e4581_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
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

function kernel_1b8d5dded0d44c24b3168b73354e4581(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21)
    glam_s_v1 = Finch.Scalar{false, Bool}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v8 = Finch.Scalar{false, Bool}(glam_scalar_value(v8))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_s_v15 = Finch.Scalar{0, Int64}(glam_scalar_value(v15))
    glam_results = kernel_1b8d5dded0d44c24b3168b73354e4581_scalars(v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, v7, glam_s_v8, v9, v10, v11, v12, glam_s_v13, v14, glam_s_v15, v16, v17, v18, v19, v20, v21)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v15, glam_s_v15)
    return map(x -> x === glam_s_v15 ? v15 : x === glam_s_v13 ? v13 : x === glam_s_v8 ? v8 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 21
# arguments: #frontier_alt#17 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#6_alt#81 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#6_use_dense#86 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#108 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#138 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#93 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_alt#33 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#36 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#6 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##frontier#6_alt#81, ##frontier#6_use_dense#86, #G_stored#108, #G_stored#123, #G_stored#138, #G_stored#93, #frontier#6, #frontier_alt#17, #unvisited_alt#33, #unvisited_in_dense#36, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v4 = Finch.Scalar{false, Bool}(false)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Scalar{false, Bool}(false)
        v11 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v14 = Finch.Scalar{0, Int64}(0)
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Scalar{0, Int64}(0)
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v20 = 1
        v21 = 1
        v23 = 1
    Finch.@finch_kernel function kernel_37c781cf601b4b2bb4f04f50c61c7d42_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v23)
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

function kernel_37c781cf601b4b2bb4f04f50c61c7d42(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v23)
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v10 = Finch.Scalar{false, Bool}(glam_scalar_value(v10))
    glam_s_v14 = Finch.Scalar{0, Int64}(glam_scalar_value(v14))
    glam_s_v16 = Finch.Scalar{0, Int64}(glam_scalar_value(v16))
    glam_results = kernel_37c781cf601b4b2bb4f04f50c61c7d42_scalars(v0, v1, v2, v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, v9, glam_s_v10, v11, v12, v13, glam_s_v14, v15, glam_s_v16, v17, v18, v19, v20, v21, v23)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v16, glam_s_v16)
    return map(x -> x === glam_s_v16 ? v16 : x === glam_s_v14 ? v14 : x === glam_s_v10 ? v10 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 22
# arguments: ##frontier#6_use_dense#86 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#6_alt#81 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#108 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#138 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#93 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#6 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#17 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#33 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#36 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#6_in_dense#84 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#6_alt#81, ##frontier#6_in_dense#84, #G_stored#108, #G_stored#123, #G_stored#138, #G_stored#93, #frontier#6, #frontier_alt#17, #unvisited_alt#33, #unvisited_in_dense#36, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Scalar{false, Bool}(false)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Scalar{false, Bool}(false)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v14 = Finch.Scalar{0, Int64}(0)
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Scalar{0, Int64}(0)
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v20 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_dd1a821496ea4bb69772b183deca9a0b_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v20 .= false
        v20[] <<Finch.initwrite(false)>>= v0[]
        return v1,v20,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19
    end
end)

function kernel_dd1a821496ea4bb69772b183deca9a0b(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v9 = Finch.Scalar{false, Bool}(glam_scalar_value(v9))
    glam_s_v14 = Finch.Scalar{0, Int64}(glam_scalar_value(v14))
    glam_s_v16 = Finch.Scalar{0, Int64}(glam_scalar_value(v16))
    glam_s_v20 = Finch.Scalar{false, Bool}(glam_scalar_value(v20))
    glam_results = kernel_dd1a821496ea4bb69772b183deca9a0b_scalars(glam_s_v0, v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, v7, v8, glam_s_v9, v10, v11, v12, v13, glam_s_v14, v15, glam_s_v16, v17, v18, v19, glam_s_v20)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v16, glam_s_v16)
    glam_scalar_store!(v20, glam_s_v20)
    return map(x -> x === glam_s_v20 ? v20 : x === glam_s_v16 ? v16 : x === glam_s_v14 ? v14 : x === glam_s_v9 ? v9 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 23
# arguments: ##frontier_alt#17_size#104 :: FiberTensorFType(ElementLevelFType(fv=0)), ##unvisited_alt#33_size#105 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier_alt#17_size#106 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_size#107 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#108 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##unvisited_alt#33_stored#109 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#6_alt#81_size#102 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#6_alt#81_size#103 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#6_alt#81 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#138 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#93 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#6 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#17 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#33 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#36 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#6_est#110 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#6_use_dense#101 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#6_alt#81, ##frontier#6_use_dense#101, #G_stored#108, #G_stored#123, #G_stored#138, #G_stored#93, #frontier#6, #frontier_alt#17, #unvisited_alt#33, #unvisited_in_dense#36, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Scalar{0, Int64}(0)
        v1 = Finch.Scalar{0, Int64}(0)
        v2 = Finch.Scalar{0, Int64}(0)
        v3 = Finch.Scalar{0, Int64}(0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0, Int64}(0)
        v7 = Finch.Scalar{0, Int64}(0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Scalar{false, Bool}(false)
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v20 = Finch.Scalar{0, Int64}(0)
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v22 = Finch.Scalar{0, Int64}(0)
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v26 = Finch.Scalar{0.0, Float64}(0.0)
        v27 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_aabaa978929b4ab4a2f32d717449316a_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27)
        v26[] := min(((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)) * max(min(v4[],v5[]),1)),(v6[] * v7[]))
        v27[] := (v26[] > (0.04 * (v6[] * v7[])))
        return v8,v27,v4,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25
    end
end)

function kernel_aabaa978929b4ab4a2f32d717449316a(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27)
    glam_s_v0 = Finch.Scalar{0, Int64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0, Int64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0, Int64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0, Int64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0, Int64}(glam_scalar_value(v7))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v15 = Finch.Scalar{false, Bool}(glam_scalar_value(v15))
    glam_s_v20 = Finch.Scalar{0, Int64}(glam_scalar_value(v20))
    glam_s_v22 = Finch.Scalar{0, Int64}(glam_scalar_value(v22))
    glam_s_v26 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v26))
    glam_s_v27 = Finch.Scalar{false, Bool}(glam_scalar_value(v27))
    glam_results = kernel_aabaa978929b4ab4a2f32d717449316a_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, v12, v13, v14, glam_s_v15, v16, v17, v18, v19, glam_s_v20, v21, glam_s_v22, v23, v24, v25, glam_s_v26, glam_s_v27)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v20, glam_s_v20)
    glam_scalar_store!(v22, glam_s_v22)
    glam_scalar_store!(v26, glam_s_v26)
    glam_scalar_store!(v27, glam_s_v27)
    return map(x -> x === glam_s_v27 ? v27 : x === glam_s_v26 ? v26 : x === glam_s_v22 ? v22 : x === glam_s_v20 ? v20 : x === glam_s_v15 ? v15 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 24
# arguments: #frontier_alt#17 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#33 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #G_stored#108 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#138 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#93 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#6 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_dense#36 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#6_alt#81 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ###frontier#6_alt#81_nnz_count#85 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##frontier#6_alt#81, #G_stored#108, #G_stored#123, #G_stored#138, #G_stored#93, #frontier#6, #frontier_alt#17, #unvisited_alt#33, #unvisited_in_dense#36, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ###frontier#6_alt#81_nnz_count#85
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Scalar{false, Bool}(false)
        v9 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v12 = Finch.Scalar{0, Int64}(0)
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Scalar{0, Int64}(0)
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v19 = Finch.Scalar{0, Int64}(0)
        v20 = 1
        v21 = 1
        v23 = 1
    Finch.@finch_kernel function kernel_7350a8a2fe4c4f30aef7f020ace55fd5_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v23)
        v18 .= 0.0
        for v45 = 1:v20
            for v46 = 1:v21
                let v47 = v0[v46,v45]
                    if !isequal(v47,0.0)
                        for v48 = 1:v23
                            v18[v48,v45] += ((v47 * v1[v48,v46]) * v2[Finch.follow(v48),v45])
                        end
                    end
                end
            end
        end
        v19 .= 0
        for v49 = 1:v20
            for v50 = 1:v23
                v19[] += !isequal(v18[v50,v49],0.0)
            end
        end
        return v18,v3,v4,v5,v6,v7,v0,v2,v8,v1,v9,v10,v11,v12,v13,v14,v15,v16,v17,v19
    end
end)

function kernel_7350a8a2fe4c4f30aef7f020ace55fd5(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v23)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v8 = Finch.Scalar{false, Bool}(glam_scalar_value(v8))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_s_v14 = Finch.Scalar{0, Int64}(glam_scalar_value(v14))
    glam_s_v19 = Finch.Scalar{0, Int64}(glam_scalar_value(v19))
    glam_results = kernel_7350a8a2fe4c4f30aef7f020ace55fd5_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, glam_s_v8, v9, v10, v11, glam_s_v12, v13, glam_s_v14, v15, v16, v17, v18, glam_s_v19, v20, v21, v23)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v19, glam_s_v19)
    return map(x -> x === glam_s_v19 ? v19 : x === glam_s_v14 ? v14 : x === glam_s_v12 ? v12 : x === glam_s_v8 ? v8 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 25
# arguments: ###frontier#6_alt#81_stored#111 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#6_alt#81_stored#112 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#6_alt#81_size#113 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#6_alt#81_size#114 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#6_alt#81 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#108 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#138 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#93 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#6 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#17 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#33 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#36 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#6_use_dense#101 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#6_to_sparse#115 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#6_alt#81, ##frontier#6_to_sparse#115, ##frontier#6_use_dense#101, #G_stored#108, #G_stored#123, #G_stored#138, #G_stored#93, #frontier#6, #frontier_alt#17, #unvisited_alt#33, #unvisited_in_dense#36, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_972b5c1242ed4730b4cb9dc2bea279b9

# block kernel 26
# arguments: ##frontier#6_alt#81 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#6_use_dense#101 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#108 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#138 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#93 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#17 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#33 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#36 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#6 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##frontier#6_alt#81, ##frontier#6_use_dense#101, #G_stored#108, #G_stored#123, #G_stored#138, #G_stored#93, #frontier#6, #frontier_alt#17, #unvisited_alt#33, #unvisited_in_dense#36, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_1b8d5dded0d44c24b3168b73354e4581

# block kernel 27
# arguments: #frontier_alt#17 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#33 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#6_alt#81 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#6_use_dense#101 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#108 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#138 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#93 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_in_dense#36 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#6 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##frontier#6_alt#81, ##frontier#6_use_dense#101, #G_stored#108, #G_stored#123, #G_stored#138, #G_stored#93, #frontier#6, #frontier_alt#17, #unvisited_alt#33, #unvisited_in_dense#36, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v4 = Finch.Scalar{false, Bool}(false)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{false, Bool}(false)
        v10 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Scalar{0, Int64}(0)
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v20 = 1
        v21 = 1
        v23 = 1
    Finch.@finch_kernel function kernel_c20d599870514d119cb36552f3e614c6_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v23)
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

function kernel_c20d599870514d119cb36552f3e614c6(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v23)
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{false, Bool}(glam_scalar_value(v9))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_s_v15 = Finch.Scalar{0, Int64}(glam_scalar_value(v15))
    glam_results = kernel_c20d599870514d119cb36552f3e614c6_scalars(v0, v1, v2, v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, v10, v11, v12, glam_s_v13, v14, glam_s_v15, v16, v17, v18, v19, v20, v21, v23)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v15, glam_s_v15)
    return map(x -> x === glam_s_v15 ? v15 : x === glam_s_v13 ? v13 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 28
# arguments: ##frontier#6_use_dense#101 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#6_alt#81 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#108 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#138 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#93 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#6 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#17 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#33 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#36 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#6_in_dense#84 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#6_alt#81, ##frontier#6_in_dense#84, #G_stored#108, #G_stored#123, #G_stored#138, #G_stored#93, #frontier#6, #frontier_alt#17, #unvisited_alt#33, #unvisited_in_dense#36, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_dd1a821496ea4bb69772b183deca9a0b

# block kernel 29
# arguments: paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), ##frontier#6_alt#81 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#108 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#138 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#93 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#6 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#17 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#33 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#36 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #init_arg#13 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##frontier#6_alt#81, #G_stored#108, #G_stored#123, #G_stored#138, #G_stored#93, #frontier#6, #frontier_alt#17, #unvisited_alt#33, #unvisited_in_dense#36, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Scalar{0, Int64}(0)
        v3 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Scalar{false, Bool}(false)
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v16 = Finch.Scalar{0, Int64}(0)
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Scalar{0, Int64}(0)
        v20 = 1
        v21 = 1
    Finch.@finch_kernel function kernel_d17811f86e71423fb107e4157d9d978a_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        for v45 = 1:v20
            for v46 = 1:v21
                v0[v46,v45] += v1[v46,v45]
            end
        end
        v19[] := (v2[] - 1)
        for v47 = 1:v20
            for v48 = 1:v21
                let v49 = v1[v48,v47]
                    if !isequal((v49 > 0.0),false)
                        v3[v48,v47,identity(v19[] + 1)] <<Finch.initwrite(false)>>= (v49 > 0.0)
                    end
                end
            end
        end
        return v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v3,v14,v15,v2,v1,v16,v0,v17,v18
    end
end)

function kernel_d17811f86e71423fb107e4157d9d978a(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21)
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v12 = Finch.Scalar{false, Bool}(glam_scalar_value(v12))
    glam_s_v16 = Finch.Scalar{0, Int64}(glam_scalar_value(v16))
    glam_s_v19 = Finch.Scalar{0, Int64}(glam_scalar_value(v19))
    glam_results = kernel_d17811f86e71423fb107e4157d9d978a_scalars(v0, v1, glam_s_v2, v3, v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, v9, v10, v11, glam_s_v12, v13, v14, v15, glam_s_v16, v17, v18, glam_s_v19, v20, v21)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v16, glam_s_v16)
    glam_scalar_store!(v19, glam_s_v19)
    return map(x -> x === glam_s_v19 ? v19 : x === glam_s_v16 ? v16 : x === glam_s_v12 ? v12 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 30
# arguments: #unvisited_stored#62 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#63 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#60 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#61 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#6_alt#81 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#108 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#138 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#93 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#6 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#17 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#33 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_est#64 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_use_dense#59 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#6_alt#81, #G_stored#108, #G_stored#123, #G_stored#138, #G_stored#93, #frontier#6, #frontier_alt#17, #unvisited_alt#33, #unvisited_use_dense#59, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_f8a76c64c3164d99b298e82b2887d8c3

# block kernel 31
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#6_alt#81 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#108 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#138 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#93 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#6 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#17 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#33 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_nnz_count#37 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_nnz_delta#2352 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##frontier#6_alt#81, #G_stored#108, #G_stored#123, #G_stored#138, #G_stored#93, #frontier#6, #frontier_alt#17, #unvisited_alt#33, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, #unvisited_nnz_count#37
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v14 = Finch.Scalar{0, Int64}(0)
        v15 = Finch.Scalar{0, Int64}(0)
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Scalar{0, Int64}(0)
        v19 = Finch.Scalar{0, Int64}(0)
        v20 = 1
        v21 = 1
    Finch.@finch_kernel function kernel_e337b90f69f3492d94ea003e7449f198_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        v19 .= 0
        for v45 = 1:v20
            for v46 = 1:v21
                v19[] += Finch.and(v0[v46,v45],!(isequal(v1[v46,v45],0.0)))
            end
        end
        v18[] += -(v19[])
        for v47 = 1:v20
            for v48 = 1:v21
                v0[v48,v47] &= isequal(v1[v48,v47],0.0)
            end
        end
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v1,v15,v16,v0,v17,v18
    end
end)

function kernel_e337b90f69f3492d94ea003e7449f198(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v14 = Finch.Scalar{0, Int64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{0, Int64}(glam_scalar_value(v15))
    glam_s_v18 = Finch.Scalar{0, Int64}(glam_scalar_value(v18))
    glam_s_v19 = Finch.Scalar{0, Int64}(glam_scalar_value(v19))
    glam_results = kernel_e337b90f69f3492d94ea003e7449f198_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, v8, v9, v10, v11, v12, v13, glam_s_v14, glam_s_v15, v16, v17, glam_s_v18, glam_s_v19, v20, v21)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v18, glam_s_v18)
    glam_scalar_store!(v19, glam_s_v19)
    return map(x -> x === glam_s_v19 ? v19 : x === glam_s_v18 ? v18 : x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 32
# arguments: #unvisited_stored#65 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#66 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#67 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#68 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#6_alt#81 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#108 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#138 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#93 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#6 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#17 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#33 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#59 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_to_sparse#69 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#6_alt#81, #G_stored#108, #G_stored#123, #G_stored#138, #G_stored#93, #frontier#6, #frontier_alt#17, #unvisited_alt#33, #unvisited_to_sparse#69, #unvisited_use_dense#59, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_559f132c2015417e9a1806e7fb3f3f9a

# block kernel 33
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#6_alt#81 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#108 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#138 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#93 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#6 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#17 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#59 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#33 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#6_alt#81, #G_stored#108, #G_stored#123, #G_stored#138, #G_stored#93, #frontier#6, #frontier_alt#17, #unvisited_alt#33, #unvisited_use_dense#59, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_ddcfb84b8ea84706899dd9c1bc93885d

# block kernel 34
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#6_alt#81 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#108 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#138 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#93 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#6 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#17 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#59 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#33 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#6_alt#81, #G_stored#108, #G_stored#123, #G_stored#138, #G_stored#93, #frontier#6, #frontier_alt#17, #unvisited_alt#33, #unvisited_use_dense#59, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v9 = Finch.Scalar{false, Bool}(false)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v14 = Finch.Scalar{0, Int64}(0)
        v15 = Finch.Scalar{0, Int64}(0)
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v19 = 1
        v20 = 1
    Finch.@finch_kernel function kernel_cb76f57dca954788b44f9e2035a032b1_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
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

function kernel_cb76f57dca954788b44f9e2035a032b1(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v9 = Finch.Scalar{false, Bool}(glam_scalar_value(v9))
    glam_s_v14 = Finch.Scalar{0, Int64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{0, Int64}(glam_scalar_value(v15))
    glam_results = kernel_cb76f57dca954788b44f9e2035a032b1_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, v8, glam_s_v9, v10, v11, v12, v13, glam_s_v14, glam_s_v15, v16, v17, v18, v19, v20)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v15, glam_s_v15)
    return map(x -> x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v9 ? v9 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 35
# arguments: ##unvisited_alt#33_stored#72 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##unvisited_alt#33_stored#73 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#70 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#71 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#6_alt#81 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#108 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#138 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#93 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#6 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#17 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#33 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_est#74 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_use_dense#59 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#6_alt#81, #G_stored#108, #G_stored#123, #G_stored#138, #G_stored#93, #frontier#6, #frontier_alt#17, #unvisited_alt#33, #unvisited_use_dense#59, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_f8a76c64c3164d99b298e82b2887d8c3

# block kernel 36
# arguments: #unvisited_alt#33 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#6_alt#81 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#108 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#138 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#93 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#6 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#17 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #unvisited_nnz_count#37 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##frontier#6_alt#81, #G_stored#108, #G_stored#123, #G_stored#138, #G_stored#93, #frontier#6, #frontier_alt#17, #unvisited_alt#33, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, #unvisited_nnz_count#37
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = Finch.Scalar{0, Int64}(0)
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v18 = Finch.Scalar{0, Int64}(0)
        v19 = 1
        v20 = 1
    Finch.@finch_kernel function kernel_5ff057ee30824e5bac100467904ea9ec_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v17 .= false
        v18 .= 0
        for v44 = 1:v19
            for v45 = 1:v20
                let v46 = v1[v45,v44]
                    let v47 = v0[v45,v44]
                        v17[v45,v44] <<Finch.initwrite(false)>>= Finch.and(v47,isequal(v46,0.0))
                        v18[] += !isequal(Finch.and(v47,isequal(v46,0.0)),false)
                    end
                end
            end
        end
        return v2,v3,v4,v5,v6,v7,v8,v0,v9,v10,v11,v12,v13,v1,v14,v15,v17,v16,v18
    end
end)

function kernel_5ff057ee30824e5bac100467904ea9ec(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0, Int64}(glam_scalar_value(v14))
    glam_s_v18 = Finch.Scalar{0, Int64}(glam_scalar_value(v18))
    glam_results = kernel_5ff057ee30824e5bac100467904ea9ec_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, v8, v9, v10, v11, v12, glam_s_v13, glam_s_v14, v15, v16, v17, glam_s_v18, v19, v20)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v18, glam_s_v18)
    return map(x -> x === glam_s_v18 ? v18 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 37
# arguments: #unvisited_stored#75 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#76 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#77 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#78 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#6_alt#81 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#108 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#138 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#93 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#6 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#17 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#33 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#59 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_to_sparse#79 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#6_alt#81, #G_stored#108, #G_stored#123, #G_stored#138, #G_stored#93, #frontier#6, #frontier_alt#17, #unvisited_alt#33, #unvisited_to_sparse#79, #unvisited_use_dense#59, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_559f132c2015417e9a1806e7fb3f3f9a

# block kernel 38
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#6_alt#81 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#108 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#138 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#93 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#6 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#17 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#59 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#33 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#6_alt#81, #G_stored#108, #G_stored#123, #G_stored#138, #G_stored#93, #frontier#6, #frontier_alt#17, #unvisited_alt#33, #unvisited_use_dense#59, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_ddcfb84b8ea84706899dd9c1bc93885d

# block kernel 39
# arguments: #unvisited_alt#33 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#6_alt#81 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#108 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#138 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#93 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#6 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#17 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#59 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##frontier#6_alt#81, #G_stored#108, #G_stored#123, #G_stored#138, #G_stored#93, #frontier#6, #frontier_alt#17, #unvisited_alt#33, #unvisited_use_dense#59, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v9 = Finch.Scalar{false, Bool}(false)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v14 = Finch.Scalar{0, Int64}(0)
        v15 = Finch.Scalar{0, Int64}(0)
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v19 = 1
        v20 = 1
    Finch.@finch_kernel function kernel_f51aaa38b40a4c3e89964d0aff649cc1_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        for v44 = 1:v19
            for v45 = 1:v20
                v0[v45,v44] &= isequal(v1[v45,v44],0.0)
            end
        end
        return v2,v3,v4,v5,v6,v7,v8,v0,v9,v10,v11,v12,v13,v14,v1,v15,v16,v17,v18
    end
end)

function kernel_f51aaa38b40a4c3e89964d0aff649cc1(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v9 = Finch.Scalar{false, Bool}(glam_scalar_value(v9))
    glam_s_v14 = Finch.Scalar{0, Int64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{0, Int64}(glam_scalar_value(v15))
    glam_results = kernel_f51aaa38b40a4c3e89964d0aff649cc1_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, v8, glam_s_v9, v10, v11, v12, v13, glam_s_v14, glam_s_v15, v16, v17, v18, v19, v20)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v15, glam_s_v15)
    return map(x -> x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v9 ? v9 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 40
# arguments: #unvisited_use_dense#59 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#6_alt#81 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#108 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#138 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#93 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#6 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#17 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#33 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_dense#36 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#6_alt#81, #G_stored#108, #G_stored#123, #G_stored#138, #G_stored#93, #frontier#6, #frontier_alt#17, #unvisited_alt#33, #unvisited_in_dense#36, #unvisited_use_dense#59, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_d8506a4adaca45468cbb00da9cc40bac

# block kernel 41
# arguments: #frontier_stored#119 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#120 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_stored#121 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_size#122 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#124 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#6_alt#81_size#117 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#6_alt#81_size#118 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#6_alt#81 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#108 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#138 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#93 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#6 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#17 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#33 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#36 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#6_est#125 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#6_use_dense#116 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#6_alt#81, ##frontier#6_use_dense#116, #G_stored#108, #G_stored#123, #G_stored#138, #G_stored#93, #frontier#6, #frontier_alt#17, #unvisited_alt#33, #unvisited_in_dense#36, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0, Int64}(0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0, Int64}(0)
        v7 = Finch.Scalar{0, Int64}(0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Scalar{false, Bool}(false)
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v20 = Finch.Scalar{0, Int64}(0)
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v22 = Finch.Scalar{0, Int64}(0)
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v26 = Finch.Scalar{0.0, Float64}(0.0)
        v27 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_d9abb72fae284f149021757b9f550b2e_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27)
        v26[] := min(((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)) * max(min(v4[],v5[]),1)),(v6[] * v7[]))
        v27[] := (v26[] > (0.04 * (v6[] * v7[])))
        return v8,v27,v9,v4,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25
    end
end)

function kernel_d9abb72fae284f149021757b9f550b2e(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0, Int64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0, Int64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0, Int64}(glam_scalar_value(v7))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v15 = Finch.Scalar{false, Bool}(glam_scalar_value(v15))
    glam_s_v20 = Finch.Scalar{0, Int64}(glam_scalar_value(v20))
    glam_s_v22 = Finch.Scalar{0, Int64}(glam_scalar_value(v22))
    glam_s_v26 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v26))
    glam_s_v27 = Finch.Scalar{false, Bool}(glam_scalar_value(v27))
    glam_results = kernel_d9abb72fae284f149021757b9f550b2e_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, v12, v13, v14, glam_s_v15, v16, v17, v18, v19, glam_s_v20, v21, glam_s_v22, v23, v24, v25, glam_s_v26, glam_s_v27)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v20, glam_s_v20)
    glam_scalar_store!(v22, glam_s_v22)
    glam_scalar_store!(v26, glam_s_v26)
    glam_scalar_store!(v27, glam_s_v27)
    return map(x -> x === glam_s_v27 ? v27 : x === glam_s_v26 ? v26 : x === glam_s_v22 ? v22 : x === glam_s_v20 ? v20 : x === glam_s_v15 ? v15 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 42
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_stored#108 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#138 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#93 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#6 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#17 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#33 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#36 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#6_alt#81 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ###frontier#6_alt#81_nnz_count#85 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##frontier#6_alt#81, #G_stored#108, #G_stored#123, #G_stored#138, #G_stored#93, #frontier#6, #frontier_alt#17, #unvisited_alt#33, #unvisited_in_dense#36, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ###frontier#6_alt#81_nnz_count#85
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Scalar{false, Bool}(false)
        v11 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v14 = Finch.Scalar{0, Int64}(0)
        v15 = Finch.Scalar{0, Int64}(0)
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v19 = Finch.Scalar{0, Int64}(0)
        v20 = 1
        v21 = 1
        v23 = 1
    Finch.@finch_kernel function kernel_f9614bccb466491bb08a5b4934b3ce0d_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v23)
        v18 .= 0.0
        for v45 = 1:v20
            for v46 = 1:v21
                let v47 = v0[v46,v45]
                    if !isequal(v47,0.0)
                        for v48 = 1:v23
                            v18[v48,v45] += ((v47 * v1[v48,v46]) * v2[v48,v45])
                        end
                    end
                end
            end
        end
        v19 .= 0
        for v49 = 1:v20
            for v50 = 1:v23
                v19[] += !isequal(v18[v50,v49],0.0)
            end
        end
        return v18,v3,v4,v5,v6,v7,v8,v9,v10,v1,v11,v12,v13,v14,v0,v15,v16,v2,v17,v19
    end
end)

function kernel_f9614bccb466491bb08a5b4934b3ce0d(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v23)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v10 = Finch.Scalar{false, Bool}(glam_scalar_value(v10))
    glam_s_v14 = Finch.Scalar{0, Int64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{0, Int64}(glam_scalar_value(v15))
    glam_s_v19 = Finch.Scalar{0, Int64}(glam_scalar_value(v19))
    glam_results = kernel_f9614bccb466491bb08a5b4934b3ce0d_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, v8, v9, glam_s_v10, v11, v12, v13, glam_s_v14, glam_s_v15, v16, v17, v18, glam_s_v19, v20, v21, v23)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v19, glam_s_v19)
    return map(x -> x === glam_s_v19 ? v19 : x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v10 ? v10 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 43
# arguments: ###frontier#6_alt#81_stored#126 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#6_alt#81_stored#127 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#6_alt#81_size#128 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#6_alt#81_size#129 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#6_alt#81 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#108 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#138 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#93 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#6 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#17 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#33 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#36 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#6_use_dense#116 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#6_to_sparse#130 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#6_alt#81, ##frontier#6_to_sparse#130, ##frontier#6_use_dense#116, #G_stored#108, #G_stored#123, #G_stored#138, #G_stored#93, #frontier#6, #frontier_alt#17, #unvisited_alt#33, #unvisited_in_dense#36, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_972b5c1242ed4730b4cb9dc2bea279b9

# block kernel 44
# arguments: ##frontier#6_alt#81 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#6_use_dense#116 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#108 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#138 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#93 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#17 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#33 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#36 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#6 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##frontier#6_alt#81, ##frontier#6_use_dense#116, #G_stored#108, #G_stored#123, #G_stored#138, #G_stored#93, #frontier#6, #frontier_alt#17, #unvisited_alt#33, #unvisited_in_dense#36, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_1b8d5dded0d44c24b3168b73354e4581

# block kernel 45
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#6_alt#81 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#6_use_dense#116 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#108 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#138 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#93 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#17 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#33 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#36 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#6 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##frontier#6_alt#81, ##frontier#6_use_dense#116, #G_stored#108, #G_stored#123, #G_stored#138, #G_stored#93, #frontier#6, #frontier_alt#17, #unvisited_alt#33, #unvisited_in_dense#36, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v4 = Finch.Scalar{false, Bool}(false)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Scalar{false, Bool}(false)
        v12 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v15 = Finch.Scalar{0, Int64}(0)
        v16 = Finch.Scalar{0, Int64}(0)
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v20 = 1
        v21 = 1
        v23 = 1
    Finch.@finch_kernel function kernel_d4772eb2bbbd412c91d5d87dd23a2878_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v23)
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

function kernel_d4772eb2bbbd412c91d5d87dd23a2878(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v23)
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_s_v15 = Finch.Scalar{0, Int64}(glam_scalar_value(v15))
    glam_s_v16 = Finch.Scalar{0, Int64}(glam_scalar_value(v16))
    glam_results = kernel_d4772eb2bbbd412c91d5d87dd23a2878_scalars(v0, v1, v2, v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, v9, v10, glam_s_v11, v12, v13, v14, glam_s_v15, glam_s_v16, v17, v18, v19, v20, v21, v23)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v16, glam_s_v16)
    return map(x -> x === glam_s_v16 ? v16 : x === glam_s_v15 ? v15 : x === glam_s_v11 ? v11 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 46
# arguments: ##frontier#6_use_dense#116 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#6_alt#81 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#108 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#138 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#93 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#6 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#17 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#33 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#36 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#6_in_dense#84 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#6_alt#81, ##frontier#6_in_dense#84, #G_stored#108, #G_stored#123, #G_stored#138, #G_stored#93, #frontier#6, #frontier_alt#17, #unvisited_alt#33, #unvisited_in_dense#36, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_dd1a821496ea4bb69772b183deca9a0b

# block kernel 47
# arguments: #frontier_stored#134 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##unvisited_alt#33_size#135 :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_stored#136 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_size#137 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#138 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##unvisited_alt#33_stored#139 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#6_alt#81_size#132 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#6_alt#81_size#133 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#6_alt#81 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#108 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#93 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#6 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#17 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#33 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#36 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#6_est#140 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#6_use_dense#131 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#6_alt#81, ##frontier#6_use_dense#131, #G_stored#108, #G_stored#123, #G_stored#138, #G_stored#93, #frontier#6, #frontier_alt#17, #unvisited_alt#33, #unvisited_in_dense#36, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Scalar{0, Int64}(0)
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0, Int64}(0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0, Int64}(0)
        v7 = Finch.Scalar{0, Int64}(0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Scalar{false, Bool}(false)
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v20 = Finch.Scalar{0, Int64}(0)
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v22 = Finch.Scalar{0, Int64}(0)
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v26 = Finch.Scalar{0.0, Float64}(0.0)
        v27 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_9d4f0f3d2dca479090fc867cf9561c6d_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27)
        v26[] := min(((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)) * max(min(v4[],v5[]),1)),(v6[] * v7[]))
        v27[] := (v26[] > (0.04 * (v6[] * v7[])))
        return v8,v27,v9,v10,v4,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25
    end
end)

function kernel_9d4f0f3d2dca479090fc867cf9561c6d(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0, Int64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0, Int64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0, Int64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0, Int64}(glam_scalar_value(v7))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v15 = Finch.Scalar{false, Bool}(glam_scalar_value(v15))
    glam_s_v20 = Finch.Scalar{0, Int64}(glam_scalar_value(v20))
    glam_s_v22 = Finch.Scalar{0, Int64}(glam_scalar_value(v22))
    glam_s_v26 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v26))
    glam_s_v27 = Finch.Scalar{false, Bool}(glam_scalar_value(v27))
    glam_results = kernel_9d4f0f3d2dca479090fc867cf9561c6d_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, v12, v13, v14, glam_s_v15, v16, v17, v18, v19, glam_s_v20, v21, glam_s_v22, v23, v24, v25, glam_s_v26, glam_s_v27)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v20, glam_s_v20)
    glam_scalar_store!(v22, glam_s_v22)
    glam_scalar_store!(v26, glam_s_v26)
    glam_scalar_store!(v27, glam_s_v27)
    return map(x -> x === glam_s_v27 ? v27 : x === glam_s_v26 ? v26 : x === glam_s_v22 ? v22 : x === glam_s_v20 ? v20 : x === glam_s_v15 ? v15 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 48
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#33 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #G_stored#108 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#138 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#93 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#6 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#17 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_dense#36 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#6_alt#81 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ###frontier#6_alt#81_nnz_count#85 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##frontier#6_alt#81, #G_stored#108, #G_stored#123, #G_stored#138, #G_stored#93, #frontier#6, #frontier_alt#17, #unvisited_alt#33, #unvisited_in_dense#36, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ###frontier#6_alt#81_nnz_count#85
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v9 = Finch.Scalar{false, Bool}(false)
        v10 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = Finch.Scalar{0, Int64}(0)
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v19 = Finch.Scalar{0, Int64}(0)
        v20 = 1
        v21 = 1
        v23 = 1
    Finch.@finch_kernel function kernel_f8b68dbf64d34be4ae3b5c99072e4f27_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v23)
        v18 .= 0.0
        for v45 = 1:v20
            for v46 = 1:v21
                let v47 = v0[v46,v45]
                    if !isequal(v47,0.0)
                        for v48 = 1:v23
                            v18[v48,v45] += ((v47 * v1[v48,v46]) * v2[Finch.follow(v48),v45])
                        end
                    end
                end
            end
        end
        v19 .= 0
        for v49 = 1:v20
            for v50 = 1:v23
                v19[] += !isequal(v18[v50,v49],0.0)
            end
        end
        return v18,v3,v4,v5,v6,v7,v8,v2,v9,v1,v10,v11,v12,v13,v0,v14,v15,v16,v17,v19
    end
end)

function kernel_f8b68dbf64d34be4ae3b5c99072e4f27(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v23)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v9 = Finch.Scalar{false, Bool}(glam_scalar_value(v9))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0, Int64}(glam_scalar_value(v14))
    glam_s_v19 = Finch.Scalar{0, Int64}(glam_scalar_value(v19))
    glam_results = kernel_f8b68dbf64d34be4ae3b5c99072e4f27_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, v8, glam_s_v9, v10, v11, v12, glam_s_v13, glam_s_v14, v15, v16, v17, v18, glam_s_v19, v20, v21, v23)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v19, glam_s_v19)
    return map(x -> x === glam_s_v19 ? v19 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v9 ? v9 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 49
# arguments: ###frontier#6_alt#81_stored#141 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#6_alt#81_stored#142 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#6_alt#81_size#143 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#6_alt#81_size#144 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#6_alt#81 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#108 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#138 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#93 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#6 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#17 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#33 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#36 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#6_use_dense#131 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#6_to_sparse#145 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#6_alt#81, ##frontier#6_to_sparse#145, ##frontier#6_use_dense#131, #G_stored#108, #G_stored#123, #G_stored#138, #G_stored#93, #frontier#6, #frontier_alt#17, #unvisited_alt#33, #unvisited_in_dense#36, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_972b5c1242ed4730b4cb9dc2bea279b9

# block kernel 50
# arguments: ##frontier#6_alt#81 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#6_use_dense#131 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#108 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#138 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#93 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#17 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#33 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#36 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#6 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##frontier#6_alt#81, ##frontier#6_use_dense#131, #G_stored#108, #G_stored#123, #G_stored#138, #G_stored#93, #frontier#6, #frontier_alt#17, #unvisited_alt#33, #unvisited_in_dense#36, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_1b8d5dded0d44c24b3168b73354e4581

# block kernel 51
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#33 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#6_alt#81 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#6_use_dense#131 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#108 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#138 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#93 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#17 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_dense#36 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#6 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##frontier#6_alt#81, ##frontier#6_use_dense#131, #G_stored#108, #G_stored#123, #G_stored#138, #G_stored#93, #frontier#6, #frontier_alt#17, #unvisited_alt#33, #unvisited_in_dense#36, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v4 = Finch.Scalar{false, Bool}(false)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v10 = Finch.Scalar{false, Bool}(false)
        v11 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v14 = Finch.Scalar{0, Int64}(0)
        v15 = Finch.Scalar{0, Int64}(0)
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v20 = 1
        v21 = 1
        v23 = 1
    Finch.@finch_kernel function kernel_7004899534514a79bea998c0d42d3bd6_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v23)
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

function kernel_7004899534514a79bea998c0d42d3bd6(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v23)
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v10 = Finch.Scalar{false, Bool}(glam_scalar_value(v10))
    glam_s_v14 = Finch.Scalar{0, Int64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{0, Int64}(glam_scalar_value(v15))
    glam_results = kernel_7004899534514a79bea998c0d42d3bd6_scalars(v0, v1, v2, v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, v9, glam_s_v10, v11, v12, v13, glam_s_v14, glam_s_v15, v16, v17, v18, v19, v20, v21, v23)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v15, glam_s_v15)
    return map(x -> x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v10 ? v10 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 52
# arguments: ##frontier#6_use_dense#131 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#6_alt#81 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#108 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#138 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#93 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#6 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#17 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#33 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#36 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#6_in_dense#84 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#6_alt#81, ##frontier#6_in_dense#84, #G_stored#108, #G_stored#123, #G_stored#138, #G_stored#93, #frontier#6, #frontier_alt#17, #unvisited_alt#33, #unvisited_in_dense#36, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_dd1a821496ea4bb69772b183deca9a0b

# block kernel 53
# arguments: ##frontier#6_stored#25 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#6_stored#26 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#17_size#23 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier_alt#17_size#24 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#6_alt#81 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#6_in_dense#84 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#108 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#138 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#93 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#6 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#17 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#33 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#36 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_est#27 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_use_dense#22 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#6_alt#81, ##frontier#6_in_dense#84, #G_stored#108, #G_stored#123, #G_stored#138, #G_stored#93, #frontier#6, #frontier_alt#17, #frontier_use_dense#22, #unvisited_alt#33, #unvisited_in_dense#36, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Scalar{0, Int64}(0)
        v3 = Finch.Scalar{0, Int64}(0)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v5 = Finch.Scalar{false, Bool}(false)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Scalar{false, Bool}(false)
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v18 = Finch.Scalar{0, Int64}(0)
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v20 = Finch.Scalar{0, Int64}(0)
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v24 = Finch.Scalar{0.0, Float64}(0.0)
        v25 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_3e95eaad3d284b1a8496d23dca8163ec_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25)
        v24[] := min((max(v0[],1) * max(v1[],1)),(v2[] * v3[]))
        v25[] := (v24[] > (0.04 * (v2[] * v3[])))
        return v4,v5,v6,v7,v8,v9,v10,v11,v25,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23
    end
end)

function kernel_3e95eaad3d284b1a8496d23dca8163ec(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0, Int64}(glam_scalar_value(v3))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v13 = Finch.Scalar{false, Bool}(glam_scalar_value(v13))
    glam_s_v18 = Finch.Scalar{0, Int64}(glam_scalar_value(v18))
    glam_s_v20 = Finch.Scalar{0, Int64}(glam_scalar_value(v20))
    glam_s_v24 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v24))
    glam_s_v25 = Finch.Scalar{false, Bool}(glam_scalar_value(v25))
    glam_results = kernel_3e95eaad3d284b1a8496d23dca8163ec_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, v10, v11, v12, glam_s_v13, v14, v15, v16, v17, glam_s_v18, v19, glam_s_v20, v21, v22, v23, glam_s_v24, glam_s_v25)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v18, glam_s_v18)
    glam_scalar_store!(v20, glam_s_v20)
    glam_scalar_store!(v24, glam_s_v24)
    glam_scalar_store!(v25, glam_s_v25)
    return map(x -> x === glam_s_v25 ? v25 : x === glam_s_v24 ? v24 : x === glam_s_v20 ? v20 : x === glam_s_v18 ? v18 : x === glam_s_v13 ? v13 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 54
# arguments: ##frontier#6_alt#81 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#6_in_dense#84 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#108 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#138 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#93 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#6 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#33 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#36 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#17 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier_alt#17_nnz_count#21 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##frontier#6_alt#81, ##frontier#6_in_dense#84, #G_stored#108, #G_stored#123, #G_stored#138, #G_stored#93, #frontier#6, #frontier_alt#17, #unvisited_alt#33, #unvisited_in_dense#36, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ##frontier_alt#17_nnz_count#21
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v1 = Finch.Scalar{false, Bool}(false)
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Scalar{false, Bool}(false)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Scalar{0, Int64}(0)
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v20 = Finch.Scalar{0, Int64}(0)
        v21 = 1
        v22 = 1
    Finch.@finch_kernel function kernel_277b90e88ac14d1cb7dd7069cc89885d_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        v19 .= 0.0
        v20 .= 0
        for v46 = 1:v21
            for v47 = 1:v22
                let v48 = v0[v47,v46]
                    v19[v47,v46] <<Finch.initwrite(0.0)>>= v48
                    v20[] += !isequal(v48,0.0)
                end
            end
        end
        return v0,v1,v2,v3,v4,v5,v6,v19,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v20
    end
end)

function kernel_277b90e88ac14d1cb7dd7069cc89885d(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22)
    glam_s_v1 = Finch.Scalar{false, Bool}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v8 = Finch.Scalar{false, Bool}(glam_scalar_value(v8))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_s_v15 = Finch.Scalar{0, Int64}(glam_scalar_value(v15))
    glam_s_v20 = Finch.Scalar{0, Int64}(glam_scalar_value(v20))
    glam_results = kernel_277b90e88ac14d1cb7dd7069cc89885d_scalars(v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, v7, glam_s_v8, v9, v10, v11, v12, glam_s_v13, v14, glam_s_v15, v16, v17, v18, v19, glam_s_v20, v21, v22)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v20, glam_s_v20)
    return map(x -> x === glam_s_v20 ? v20 : x === glam_s_v15 ? v15 : x === glam_s_v13 ? v13 : x === glam_s_v8 ? v8 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 55
# arguments: ##frontier_alt#17_stored#28 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#17_stored#29 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#17_size#30 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier_alt#17_size#31 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#6_alt#81 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#6_in_dense#84 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#108 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#138 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#93 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#6 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#17 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#33 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#36 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_use_dense#22 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_to_sparse#32 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#6_alt#81, ##frontier#6_in_dense#84, #G_stored#108, #G_stored#123, #G_stored#138, #G_stored#93, #frontier#6, #frontier_alt#17, #frontier_to_sparse#32, #frontier_use_dense#22, #unvisited_alt#33, #unvisited_in_dense#36, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Scalar{0, Int64}(0)
        v3 = Finch.Scalar{0, Int64}(0)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v5 = Finch.Scalar{false, Bool}(false)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Scalar{false, Bool}(false)
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v18 = Finch.Scalar{0, Int64}(0)
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v20 = Finch.Scalar{0, Int64}(0)
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v24 = Finch.Scalar{false, Bool}(false)
        v25 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_4acd532de7d146e291e0d755dd0b8ab1_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25)
        v24[] := ((v0[] * v1[]) > (0.04 * (v2[] * v3[])))
        v25 .= false
        v25[] <<Finch.initwrite(false)>>= !(v24[])
        return v4,v5,v6,v7,v8,v9,v10,v11,v25,v24,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23
    end
end)

function kernel_4acd532de7d146e291e0d755dd0b8ab1(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0, Int64}(glam_scalar_value(v3))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v13 = Finch.Scalar{false, Bool}(glam_scalar_value(v13))
    glam_s_v18 = Finch.Scalar{0, Int64}(glam_scalar_value(v18))
    glam_s_v20 = Finch.Scalar{0, Int64}(glam_scalar_value(v20))
    glam_s_v24 = Finch.Scalar{false, Bool}(glam_scalar_value(v24))
    glam_s_v25 = Finch.Scalar{false, Bool}(glam_scalar_value(v25))
    glam_results = kernel_4acd532de7d146e291e0d755dd0b8ab1_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, v10, v11, v12, glam_s_v13, v14, v15, v16, v17, glam_s_v18, v19, glam_s_v20, v21, v22, v23, glam_s_v24, glam_s_v25)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v18, glam_s_v18)
    glam_scalar_store!(v20, glam_s_v20)
    glam_scalar_store!(v24, glam_s_v24)
    glam_scalar_store!(v25, glam_s_v25)
    return map(x -> x === glam_s_v25 ? v25 : x === glam_s_v24 ? v24 : x === glam_s_v20 ? v20 : x === glam_s_v18 ? v18 : x === glam_s_v13 ? v13 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 56
# arguments: ##frontier#6_alt#81 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#6_in_dense#84 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#108 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#138 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#93 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#6 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#17 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_use_dense#22 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#33 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#36 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##frontier#6_alt#81, ##frontier#6_in_dense#84, #G_stored#108, #G_stored#123, #G_stored#138, #G_stored#93, #frontier#6, #frontier_alt#17, #frontier_use_dense#22, #unvisited_alt#33, #unvisited_in_dense#36, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v1 = Finch.Scalar{false, Bool}(false)
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v8 = Finch.Scalar{false, Bool}(false)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Scalar{false, Bool}(false)
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v15 = Finch.Scalar{0, Int64}(0)
        v16 = Finch.Scalar{0, Int64}(0)
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v21 = 1
        v22 = 1
    Finch.@finch_kernel function kernel_ad37394eab9c42c8ba75a90da1c51a54_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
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

function kernel_ad37394eab9c42c8ba75a90da1c51a54(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22)
    glam_s_v1 = Finch.Scalar{false, Bool}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v8 = Finch.Scalar{false, Bool}(glam_scalar_value(v8))
    glam_s_v10 = Finch.Scalar{false, Bool}(glam_scalar_value(v10))
    glam_s_v15 = Finch.Scalar{0, Int64}(glam_scalar_value(v15))
    glam_s_v16 = Finch.Scalar{0, Int64}(glam_scalar_value(v16))
    glam_results = kernel_ad37394eab9c42c8ba75a90da1c51a54_scalars(v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, v7, glam_s_v8, v9, glam_s_v10, v11, v12, v13, v14, glam_s_v15, glam_s_v16, v17, v18, v19, v20, v21, v22)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v16, glam_s_v16)
    return map(x -> x === glam_s_v16 ? v16 : x === glam_s_v15 ? v15 : x === glam_s_v10 ? v10 : x === glam_s_v8 ? v8 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 57
# arguments: ##frontier#6_alt#81 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#6_in_dense#84 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#108 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#138 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#93 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#6 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#17 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_use_dense#22 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#33 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#36 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##frontier#6_alt#81, ##frontier#6_in_dense#84, #G_stored#108, #G_stored#123, #G_stored#138, #G_stored#93, #frontier#6, #frontier_alt#17, #frontier_use_dense#22, #unvisited_alt#33, #unvisited_in_dense#36, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_ad37394eab9c42c8ba75a90da1c51a54

# block kernel 58
# arguments: ##frontier#6_stored#25 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#6_stored#26 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#17_size#23 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier_alt#17_size#24 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#6_alt#81 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#6_in_dense#84 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#108 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#138 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#93 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#6 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#17 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#33 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#36 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_est#27 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_use_dense#22 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#6_alt#81, ##frontier#6_in_dense#84, #G_stored#108, #G_stored#123, #G_stored#138, #G_stored#93, #frontier#6, #frontier_alt#17, #frontier_use_dense#22, #unvisited_alt#33, #unvisited_in_dense#36, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_3e95eaad3d284b1a8496d23dca8163ec

# block kernel 59
# arguments: #frontier#6 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#6_alt#81 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#6_in_dense#84 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#108 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#138 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#93 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_alt#33 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#36 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#17 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier_alt#17_nnz_count#21 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##frontier#6_alt#81, ##frontier#6_in_dense#84, #G_stored#108, #G_stored#123, #G_stored#138, #G_stored#93, #frontier#6, #frontier_alt#17, #unvisited_alt#33, #unvisited_in_dense#36, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ##frontier_alt#17_nnz_count#21
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v2 = Finch.Scalar{false, Bool}(false)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Scalar{false, Bool}(false)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Scalar{0, Int64}(0)
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v20 = Finch.Scalar{0, Int64}(0)
        v21 = 1
        v22 = 1
    Finch.@finch_kernel function kernel_a9bd4628bd5b432598a8f76eb6834361_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        v19 .= 0.0
        v20 .= 0
        for v46 = 1:v21
            for v47 = 1:v22
                let v48 = v0[v47,v46]
                    v19[v47,v46] <<Finch.initwrite(0.0)>>= v48
                    v20[] += !isequal(v48,0.0)
                end
            end
        end
        return v1,v2,v3,v4,v5,v6,v0,v19,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v20
    end
end)

function kernel_a9bd4628bd5b432598a8f76eb6834361(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v8 = Finch.Scalar{false, Bool}(glam_scalar_value(v8))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_s_v15 = Finch.Scalar{0, Int64}(glam_scalar_value(v15))
    glam_s_v20 = Finch.Scalar{0, Int64}(glam_scalar_value(v20))
    glam_results = kernel_a9bd4628bd5b432598a8f76eb6834361_scalars(v0, v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, glam_s_v8, v9, v10, v11, v12, glam_s_v13, v14, glam_s_v15, v16, v17, v18, v19, glam_s_v20, v21, v22)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v20, glam_s_v20)
    return map(x -> x === glam_s_v20 ? v20 : x === glam_s_v15 ? v15 : x === glam_s_v13 ? v13 : x === glam_s_v8 ? v8 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 60
# arguments: ##frontier_alt#17_stored#28 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#17_stored#29 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#17_size#30 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier_alt#17_size#31 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#6_alt#81 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#6_in_dense#84 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#108 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#138 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#93 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#6 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#17 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#33 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#36 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_use_dense#22 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_to_sparse#32 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#6_alt#81, ##frontier#6_in_dense#84, #G_stored#108, #G_stored#123, #G_stored#138, #G_stored#93, #frontier#6, #frontier_alt#17, #frontier_to_sparse#32, #frontier_use_dense#22, #unvisited_alt#33, #unvisited_in_dense#36, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_4acd532de7d146e291e0d755dd0b8ab1

# block kernel 61
# arguments: #frontier_alt#17 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#6_alt#81 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#6_in_dense#84 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#108 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#138 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#93 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#6 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_use_dense#22 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#33 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#36 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##frontier#6_alt#81, ##frontier#6_in_dense#84, #G_stored#108, #G_stored#123, #G_stored#138, #G_stored#93, #frontier#6, #frontier_alt#17, #frontier_use_dense#22, #unvisited_alt#33, #unvisited_in_dense#36, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v2 = Finch.Scalar{false, Bool}(false)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Scalar{false, Bool}(false)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Scalar{false, Bool}(false)
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v15 = Finch.Scalar{0, Int64}(0)
        v16 = Finch.Scalar{0, Int64}(0)
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v21 = 1
        v22 = 1
    Finch.@finch_kernel function kernel_28f0f2d077ba42db94a30cb48f700e7b_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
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

function kernel_28f0f2d077ba42db94a30cb48f700e7b(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v8 = Finch.Scalar{false, Bool}(glam_scalar_value(v8))
    glam_s_v10 = Finch.Scalar{false, Bool}(glam_scalar_value(v10))
    glam_s_v15 = Finch.Scalar{0, Int64}(glam_scalar_value(v15))
    glam_s_v16 = Finch.Scalar{0, Int64}(glam_scalar_value(v16))
    glam_results = kernel_28f0f2d077ba42db94a30cb48f700e7b_scalars(v0, v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, glam_s_v8, v9, glam_s_v10, v11, v12, v13, v14, glam_s_v15, glam_s_v16, v17, v18, v19, v20, v21, v22)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v16, glam_s_v16)
    return map(x -> x === glam_s_v16 ? v16 : x === glam_s_v15 ? v15 : x === glam_s_v10 ? v10 : x === glam_s_v8 ? v8 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 62
# arguments: #frontier#6 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#6_alt#81 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#6_in_dense#84 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#108 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#138 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#93 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#17 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_use_dense#22 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#33 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#36 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##frontier#6_alt#81, ##frontier#6_in_dense#84, #G_stored#108, #G_stored#123, #G_stored#138, #G_stored#93, #frontier#6, #frontier_alt#17, #frontier_use_dense#22, #unvisited_alt#33, #unvisited_in_dense#36, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v2 = Finch.Scalar{false, Bool}(false)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v8 = Finch.Scalar{false, Bool}(false)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Scalar{false, Bool}(false)
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v15 = Finch.Scalar{0, Int64}(0)
        v16 = Finch.Scalar{0, Int64}(0)
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v21 = 1
        v22 = 1
    Finch.@finch_kernel function kernel_09cb69903b6a4c14b6d3372df2d4e90e_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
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

function kernel_09cb69903b6a4c14b6d3372df2d4e90e(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v8 = Finch.Scalar{false, Bool}(glam_scalar_value(v8))
    glam_s_v10 = Finch.Scalar{false, Bool}(glam_scalar_value(v10))
    glam_s_v15 = Finch.Scalar{0, Int64}(glam_scalar_value(v15))
    glam_s_v16 = Finch.Scalar{0, Int64}(glam_scalar_value(v16))
    glam_results = kernel_09cb69903b6a4c14b6d3372df2d4e90e_scalars(v0, v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, glam_s_v8, v9, glam_s_v10, v11, v12, v13, v14, glam_s_v15, glam_s_v16, v17, v18, v19, v20, v21, v22)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v16, glam_s_v16)
    return map(x -> x === glam_s_v16 ? v16 : x === glam_s_v15 ? v15 : x === glam_s_v10 ? v10 : x === glam_s_v8 ? v8 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 63
# arguments: #frontier_use_dense#22 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#6_alt#81 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#6_in_dense#84 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#108 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#138 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#93 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#6 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#17 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#33 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#36 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_in_dense#20 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#6_alt#81, ##frontier#6_in_dense#84, #G_stored#108, #G_stored#123, #G_stored#138, #G_stored#93, #frontier#6, #frontier_alt#17, #frontier_in_dense#20, #frontier_use_dense#22, #unvisited_alt#33, #unvisited_in_dense#36, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Scalar{false, Bool}(false)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v2 = Finch.Scalar{false, Bool}(false)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Scalar{false, Bool}(false)
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v15 = Finch.Scalar{0, Int64}(0)
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Scalar{0, Int64}(0)
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v21 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_5208e60c384840b086fb5f9f88265d35_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        v21 .= false
        v21[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v5,v6,v7,v8,v21,v0,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20
    end
end)

function kernel_5208e60c384840b086fb5f9f88265d35(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v10 = Finch.Scalar{false, Bool}(glam_scalar_value(v10))
    glam_s_v15 = Finch.Scalar{0, Int64}(glam_scalar_value(v15))
    glam_s_v17 = Finch.Scalar{0, Int64}(glam_scalar_value(v17))
    glam_s_v21 = Finch.Scalar{false, Bool}(glam_scalar_value(v21))
    glam_results = kernel_5208e60c384840b086fb5f9f88265d35_scalars(glam_s_v0, v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, v8, v9, glam_s_v10, v11, v12, v13, v14, glam_s_v15, v16, glam_s_v17, v18, v19, v20, glam_s_v21)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v17, glam_s_v17)
    glam_scalar_store!(v21, glam_s_v21)
    return map(x -> x === glam_s_v21 ? v21 : x === glam_s_v17 ? v17 : x === glam_s_v15 ? v15 : x === glam_s_v10 ? v10 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 64
# arguments: #frontier_alt#17 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#6_alt#81 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#6_in_dense#84 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#108 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#138 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#93 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#6 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_in_dense#20 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#33 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#36 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nonempty :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#6_alt#81, ##frontier#6_in_dense#84, #G_stored#108, #G_stored#123, #G_stored#138, #G_stored#93, #frontier#6, #frontier_alt#17, #frontier_in_dense#20, #unvisited_alt#33, #unvisited_in_dense#36, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v2 = Finch.Scalar{false, Bool}(false)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Scalar{false, Bool}(false)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Scalar{false, Bool}(false)
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v15 = Finch.Scalar{0, Int64}(0)
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Scalar{0, Int64}(0)
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v21 = Finch.Scalar{false, Bool}(false)
        v22 = 1
        v23 = 1
    Finch.@finch_kernel function kernel_74702585293745d4aace021f3f86c57f_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
        v21 .= false
        for v47 = 1:v22
            for v48 = 1:v23
                v21[] |= (v0[v48,v47] > 0.0)
            end
        end
        return v1,v2,v3,v4,v5,v6,v7,v0,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v21,v18,v19,v20
    end
end)

function kernel_74702585293745d4aace021f3f86c57f(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v8 = Finch.Scalar{false, Bool}(glam_scalar_value(v8))
    glam_s_v10 = Finch.Scalar{false, Bool}(glam_scalar_value(v10))
    glam_s_v15 = Finch.Scalar{0, Int64}(glam_scalar_value(v15))
    glam_s_v17 = Finch.Scalar{0, Int64}(glam_scalar_value(v17))
    glam_s_v21 = Finch.Scalar{false, Bool}(glam_scalar_value(v21))
    glam_results = kernel_74702585293745d4aace021f3f86c57f_scalars(v0, v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, glam_s_v8, v9, glam_s_v10, v11, v12, v13, v14, glam_s_v15, v16, glam_s_v17, v18, v19, v20, glam_s_v21, v22, v23)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v17, glam_s_v17)
    glam_scalar_store!(v21, glam_s_v21)
    return map(x -> x === glam_s_v21 ? v21 : x === glam_s_v17 ? v17 : x === glam_s_v15 ? v15 : x === glam_s_v10 ? v10 : x === glam_s_v8 ? v8 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 65
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#6_alt#81 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#6_in_dense#84 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#108 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#138 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#93 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#6 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#17 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_in_dense#20 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#33 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#36 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nonempty :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#6_alt#81, ##frontier#6_in_dense#84, #G_stored#108, #G_stored#123, #G_stored#138, #G_stored#93, #frontier#6, #frontier_alt#17, #frontier_in_dense#20, #unvisited_alt#33, #unvisited_in_dense#36, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v2 = Finch.Scalar{false, Bool}(false)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v9 = Finch.Scalar{false, Bool}(false)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Scalar{false, Bool}(false)
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v16 = Finch.Scalar{0, Int64}(0)
        v17 = Finch.Scalar{0, Int64}(0)
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v21 = Finch.Scalar{false, Bool}(false)
        v22 = 1
        v23 = 1
    Finch.@finch_kernel function kernel_be47e619edde4b2cb88cb4db4246e6f7_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
        v21 .= false
        for v47 = 1:v22
            for v48 = 1:v23
                v21[] |= (v0[v48,v47] > 0.0)
            end
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v0,v17,v21,v18,v19,v20
    end
end)

function kernel_be47e619edde4b2cb88cb4db4246e6f7(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v9 = Finch.Scalar{false, Bool}(glam_scalar_value(v9))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_s_v16 = Finch.Scalar{0, Int64}(glam_scalar_value(v16))
    glam_s_v17 = Finch.Scalar{0, Int64}(glam_scalar_value(v17))
    glam_s_v21 = Finch.Scalar{false, Bool}(glam_scalar_value(v21))
    glam_results = kernel_be47e619edde4b2cb88cb4db4246e6f7_scalars(v0, v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, v8, glam_s_v9, v10, glam_s_v11, v12, v13, v14, v15, glam_s_v16, glam_s_v17, v18, v19, v20, glam_s_v21, v22, v23)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v16, glam_s_v16)
    glam_scalar_store!(v17, glam_s_v17)
    glam_scalar_store!(v21, glam_s_v21)
    return map(x -> x === glam_s_v21 ? v21 : x === glam_s_v17 ? v17 : x === glam_s_v16 ? v16 : x === glam_s_v11 ? v11 : x === glam_s_v9 ? v9 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 66
# arguments: #unvisited_in_dense#36 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#6_in_dense#84 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_alt#80 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#6_in_dense#84, #unvisited_in_alt#80, G, H, W, bc_update, d, nS0, paths, upd
eval(let
        v0 = Finch.Scalar{false, Bool}(false)
        v1 = Finch.Scalar{false, Bool}(false)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v6 = Finch.Scalar{0, Int64}(0)
        v7 = Finch.Scalar{0, Int64}(0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_f201f68183974becab9dcc8225b244e3_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v10 .= false
        v10[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v10,v2,v3,v4,v5,v6,v7,v8,v9
    end
end)

function kernel_f201f68183974becab9dcc8225b244e3(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{false, Bool}(glam_scalar_value(v1))
    glam_s_v6 = Finch.Scalar{0, Int64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0, Int64}(glam_scalar_value(v7))
    glam_s_v10 = Finch.Scalar{false, Bool}(glam_scalar_value(v10))
    glam_results = kernel_f201f68183974becab9dcc8225b244e3_scalars(glam_s_v0, glam_s_v1, v2, v3, v4, v5, glam_s_v6, glam_s_v7, v8, v9, glam_s_v10)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v10, glam_s_v10)
    return map(x -> x === glam_s_v10 ? v10 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 67
# arguments: bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #condition#14 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #condition#14, G, H, W, bc_update, d, nS0, paths, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v1 = Finch.Scalar{0, Int64}(0)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Scalar{0, Int64}(0)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Scalar{false, Bool}(false)
        v9 = 1
        v10 = 1
    Finch.@finch_kernel function kernel_13c29860ac8e4d8e9cd84222ffe8a08d_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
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

function kernel_13c29860ac8e4d8e9cd84222ffe8a08d(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10)
    glam_s_v1 = Finch.Scalar{0, Int64}(glam_scalar_value(v1))
    glam_s_v5 = Finch.Scalar{0, Int64}(glam_scalar_value(v5))
    glam_s_v8 = Finch.Scalar{false, Bool}(glam_scalar_value(v8))
    glam_results = kernel_13c29860ac8e4d8e9cd84222ffe8a08d_scalars(v0, glam_s_v1, v2, v3, v4, glam_s_v5, v6, v7, glam_s_v8, v9, v10)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v8, glam_s_v8)
    return map(x -> x === glam_s_v8 ? v8 : x === glam_s_v5 ? v5 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 68
# arguments: #W_alt#146 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #condition#14 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#149 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #W_alt#146, #W_in_dense#149, #condition#14, G, H, W, bc_update, d, nS0, paths, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v1 = Finch.Scalar{false, Bool}(false)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v6 = Finch.Scalar{0, Int64}(0)
        v7 = Finch.Scalar{0, Int64}(0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_0a328cdc72f345389717575316881997_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v10[] := false
        return v0,v10,v1,v2,v3,v4,v5,v6,v7,v8,v9
    end
end)

function kernel_0a328cdc72f345389717575316881997(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10)
    glam_s_v1 = Finch.Scalar{false, Bool}(glam_scalar_value(v1))
    glam_s_v6 = Finch.Scalar{0, Int64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0, Int64}(glam_scalar_value(v7))
    glam_s_v10 = Finch.Scalar{false, Bool}(glam_scalar_value(v10))
    glam_results = kernel_0a328cdc72f345389717575316881997_scalars(v0, glam_s_v1, v2, v3, v4, v5, glam_s_v6, glam_s_v7, v8, v9, glam_s_v10)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v10, glam_s_v10)
    return map(x -> x === glam_s_v10 ? v10 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 69
# arguments: #W_alt#146 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#149 :: FiberTensorFType(ElementLevelFType(fv=False)), #condition#14 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#162 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_in_dense#165 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #W_alt#146, #W_in_dense#149, #condition#14, #upd_alt#162, #upd_in_dense#165, G, H, W, bc_update, d, nS0, paths, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v1 = Finch.Scalar{false, Bool}(false)
        v2 = Finch.Scalar{false, Bool}(false)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v8 = Finch.Scalar{0, Int64}(0)
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_100e9eb1044d4f8fa69538bd1842625b_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12[] := false
        return v0,v1,v2,v3,v12,v4,v5,v6,v7,v8,v9,v10,v11
    end
end)

function kernel_100e9eb1044d4f8fa69538bd1842625b(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12)
    glam_s_v1 = Finch.Scalar{false, Bool}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v12 = Finch.Scalar{false, Bool}(glam_scalar_value(v12))
    glam_results = kernel_100e9eb1044d4f8fa69538bd1842625b_scalars(v0, glam_s_v1, glam_s_v2, v3, v4, v5, v6, v7, glam_s_v8, glam_s_v9, v10, v11, glam_s_v12)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v12, glam_s_v12)
    return map(x -> x === glam_s_v12 ? v12 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 70
# arguments: d :: FiberTensorFType(ElementLevelFType(fv=0)), #H_slice#0 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), #H_size#1 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#2 :: FiberTensorFType(ElementLevelFType(fv=0)), #W_alt#146 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_alt#162 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #init_arg#15 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #H_size#1, #H_size#2, #H_slice#0, #W_alt#146, #upd_alt#162, G, H, W, bc_update, d, nS0, paths, upd
eval(let
        v0 = Finch.Scalar{0, Int64}(0)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v3 = Finch.Scalar{0, Int64}(0)
        v4 = Finch.Scalar{0, Int64}(0)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Scalar{0, Int64}(0)
        v17 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_531abc131bd64126a8697a229bd64a42_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v17,v18)
        v13[] := (v0[] - 1)
        v1 .= false
        for v33 = 1:v17
            for v34 = 1:v18
                let v35 = v2[v34,v33,identity(v13[] + 1)]
                    if !isequal(v35,false)
                        v1[v34,v33] <<Finch.initwrite(false)>>= v35
                    end
                end
            end
        end
        return v3,v4,v1,v5,v6,v7,v2,v8,v9,v0,v10,v11,v12
    end
end)

function kernel_531abc131bd64126a8697a229bd64a42(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v17, v18)
    glam_s_v0 = Finch.Scalar{0, Int64}(glam_scalar_value(v0))
    glam_s_v3 = Finch.Scalar{0, Int64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0, Int64}(glam_scalar_value(v4))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_results = kernel_531abc131bd64126a8697a229bd64a42_scalars(glam_s_v0, v1, v2, glam_s_v3, glam_s_v4, v5, v6, v7, v8, v9, glam_s_v10, v11, v12, glam_s_v13, v17, v18)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v13, glam_s_v13)
    return map(x -> x === glam_s_v13 ? v13 : x === glam_s_v10 ? v10 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 71
# arguments: ##H_slice#0_stored#154 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##H_slice#0_stored#155 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##W_alt#146_size#152 :: FiberTensorFType(ElementLevelFType(fv=0)), ##W_alt#146_size#153 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#1 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#2 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_slice#0 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #W_alt#146 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_alt#162 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #W_est#156 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #W_use_dense#151 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #H_size#1, #H_size#2, #H_slice#0, #W_alt#146, #W_use_dense#151, #upd_alt#162, G, H, W, bc_update, d, nS0, paths, upd
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Scalar{0, Int64}(0)
        v3 = Finch.Scalar{0, Int64}(0)
        v4 = Finch.Scalar{0, Int64}(0)
        v5 = Finch.Scalar{0, Int64}(0)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = Finch.Scalar{0, Int64}(0)
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Scalar{0.0, Float64}(0.0)
        v18 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_6d2b7809a8d34efab4d67854a0c47b8b_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v17[] := min((v0[] * v1[]),(v2[] * v3[]))
        v18[] := (v17[] > (0.04 * (v2[] * v3[])))
        return v4,v5,v6,v7,v18,v8,v9,v10,v11,v12,v13,v14,v15,v16
    end
end)

function kernel_6d2b7809a8d34efab4d67854a0c47b8b(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0, Int64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0, Int64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0, Int64}(glam_scalar_value(v5))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0, Int64}(glam_scalar_value(v14))
    glam_s_v17 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v17))
    glam_s_v18 = Finch.Scalar{false, Bool}(glam_scalar_value(v18))
    glam_results = kernel_6d2b7809a8d34efab4d67854a0c47b8b_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, v7, v8, v9, v10, v11, v12, glam_s_v13, glam_s_v14, v15, v16, glam_s_v17, glam_s_v18)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v17, glam_s_v17)
    glam_scalar_store!(v18, glam_s_v18)
    return map(x -> x === glam_s_v18 ? v18 : x === glam_s_v17 ? v17 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 72
# arguments: #H_slice#0 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #H_size#1 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#2 :: FiberTensorFType(ElementLevelFType(fv=0)), #upd_alt#162 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #W_alt#146 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##W_alt#146_nnz_count#150 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #H_size#1, #H_size#2, #W_alt#146, #upd_alt#162, G, H, W, bc_update, d, nS0, paths, upd, ##W_alt#146_nnz_count#150
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v3 = Finch.Scalar{0, Int64}(0)
        v4 = Finch.Scalar{0, Int64}(0)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = 1
        v15 = 1
    Finch.@finch_kernel function kernel_852390d1a6e44752b2920ee82ffb56c7_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v12 .= 0.0
        v13 .= 0
        for v33 = 1:v14
            for v34 = 1:v15
                let v35 = v2[v34,v33]
                    let v36 = v1[v34,v33]
                        let v37 = v0[v34,v33]
                            v12[v34,v33] <<Finch.initwrite(0.0)>>= ifelse(v37,(v36 / v35),0.0)
                            v13[] += !isequal(ifelse(v37,(v36 / v35),0.0),0.0)
                        end
                    end
                end
            end
        end
        return v3,v4,v12,v5,v6,v7,v8,v1,v9,v10,v2,v11,v13
    end
end)

function kernel_852390d1a6e44752b2920ee82ffb56c7(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15)
    glam_s_v3 = Finch.Scalar{0, Int64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0, Int64}(glam_scalar_value(v4))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_results = kernel_852390d1a6e44752b2920ee82ffb56c7_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, v5, v6, v7, v8, glam_s_v9, glam_s_v10, v11, v12, glam_s_v13, v14, v15)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v13, glam_s_v13)
    return map(x -> x === glam_s_v13 ? v13 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 73
# arguments: ##W_alt#146_stored#157 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##W_alt#146_stored#158 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##W_alt#146_size#159 :: FiberTensorFType(ElementLevelFType(fv=0)), ##W_alt#146_size#160 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#1 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#2 :: FiberTensorFType(ElementLevelFType(fv=0)), #W_alt#146 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_alt#162 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #W_use_dense#151 :: FiberTensorFType(ElementLevelFType(fv=False)), #W_to_sparse#161 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #H_size#1, #H_size#2, #W_alt#146, #W_to_sparse#161, #W_use_dense#151, #upd_alt#162, G, H, W, bc_update, d, nS0, paths, upd
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Scalar{0, Int64}(0)
        v3 = Finch.Scalar{0, Int64}(0)
        v4 = Finch.Scalar{0, Int64}(0)
        v5 = Finch.Scalar{0, Int64}(0)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v12 = Finch.Scalar{0, Int64}(0)
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Scalar{false, Bool}(false)
        v17 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_27c4264ef2364290bbdad9d1cc38f540_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v16[] := ((v0[] * v1[]) > (0.04 * (v2[] * v3[])))
        v17 .= false
        v17[] <<Finch.initwrite(false)>>= !(v16[])
        return v4,v5,v6,v17,v16,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

function kernel_27c4264ef2364290bbdad9d1cc38f540(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0, Int64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0, Int64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0, Int64}(glam_scalar_value(v5))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_s_v16 = Finch.Scalar{false, Bool}(glam_scalar_value(v16))
    glam_s_v17 = Finch.Scalar{false, Bool}(glam_scalar_value(v17))
    glam_results = kernel_27c4264ef2364290bbdad9d1cc38f540_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, v7, v8, v9, v10, v11, glam_s_v12, glam_s_v13, v14, v15, glam_s_v16, glam_s_v17)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v16, glam_s_v16)
    glam_scalar_store!(v17, glam_s_v17)
    return map(x -> x === glam_s_v17 ? v17 : x === glam_s_v16 ? v16 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 74
# arguments: #W_alt#146 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #H_size#1 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#2 :: FiberTensorFType(ElementLevelFType(fv=0)), #W_use_dense#151 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#162 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: #H_size#1, #H_size#2, #W_alt#146, #W_use_dense#151, #upd_alt#162, G, H, W, bc_update, d, nS0, paths, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v1 = Finch.Scalar{0, Int64}(0)
        v2 = Finch.Scalar{0, Int64}(0)
        v3 = Finch.Scalar{false, Bool}(false)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v8 = Finch.Scalar{0, Int64}(0)
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = 1
        v14 = 1
    Finch.@finch_kernel function kernel_e233e930d44c4054982f928d69642185_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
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

function kernel_e233e930d44c4054982f928d69642185(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14)
    glam_s_v1 = Finch.Scalar{0, Int64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_results = kernel_e233e930d44c4054982f928d69642185_scalars(v0, glam_s_v1, glam_s_v2, glam_s_v3, v4, v5, v6, v7, glam_s_v8, glam_s_v9, v10, v11, v12, v13, v14)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    return map(x -> x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 75
# arguments: #H_slice#0 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #H_size#1 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#2 :: FiberTensorFType(ElementLevelFType(fv=0)), #W_alt#146 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_use_dense#151 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#162 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: #H_size#1, #H_size#2, #W_alt#146, #W_use_dense#151, #upd_alt#162, G, H, W, bc_update, d, nS0, paths, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v3 = Finch.Scalar{0, Int64}(0)
        v4 = Finch.Scalar{0, Int64}(0)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v6 = Finch.Scalar{false, Bool}(false)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = Finch.Scalar{0, Int64}(0)
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v14 = 1
        v15 = 1
    Finch.@finch_kernel function kernel_7ce655d53f0545f0bfea4cbf539d3e06_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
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

function kernel_7ce655d53f0545f0bfea4cbf539d3e06(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15)
    glam_s_v3 = Finch.Scalar{0, Int64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0, Int64}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_results = kernel_7ce655d53f0545f0bfea4cbf539d3e06_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, v5, glam_s_v6, v7, v8, v9, glam_s_v10, glam_s_v11, v12, v13, v14, v15)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    return map(x -> x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v6 ? v6 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 76
# arguments: #W_use_dense#151 :: FiberTensorFType(ElementLevelFType(fv=False)), #H_size#1 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#2 :: FiberTensorFType(ElementLevelFType(fv=0)), #W_alt#146 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_alt#162 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#149 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #H_size#1, #H_size#2, #W_alt#146, #W_in_dense#149, #W_use_dense#151, #upd_alt#162, G, H, W, bc_update, d, nS0, paths, upd
eval(let
        v0 = Finch.Scalar{false, Bool}(false)
        v1 = Finch.Scalar{0, Int64}(0)
        v2 = Finch.Scalar{0, Int64}(0)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_7e1082a206f148db87fbc25d496f8de9_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v13,v0,v4,v5,v6,v7,v8,v9,v10,v11,v12
    end
end)

function kernel_7e1082a206f148db87fbc25d496f8de9(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0, Int64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v13 = Finch.Scalar{false, Bool}(glam_scalar_value(v13))
    glam_results = kernel_7e1082a206f148db87fbc25d496f8de9_scalars(glam_s_v0, glam_s_v1, glam_s_v2, v3, v4, v5, v6, v7, v8, glam_s_v9, glam_s_v10, v11, v12, glam_s_v13)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v13, glam_s_v13)
    return map(x -> x === glam_s_v13 ? v13 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 77
# arguments: d :: FiberTensorFType(ElementLevelFType(fv=0)), #H_slice#3 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), #W_alt#146 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#149 :: FiberTensorFType(ElementLevelFType(fv=False)), #W_use_dense#151 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#162 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #init_arg#16 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #H_slice#3, #W_alt#146, #W_in_dense#149, #W_use_dense#151, #upd_alt#162, G, H, W, bc_update, d, nS0, paths, upd
eval(let
        v0 = Finch.Scalar{0, Int64}(0)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v4 = Finch.Scalar{false, Bool}(false)
        v5 = Finch.Scalar{false, Bool}(false)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Scalar{0, Int64}(0)
        v17 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_e602ce10eafe40c8bba73e3b97d678d4_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v17,v18)
        v13[] := (v0[] - 2)
        v1 .= false
        for v33 = 1:v17
            for v34 = 1:v18
                let v35 = v2[v34,v33,identity(v13[] + 1)]
                    if !isequal(v35,false)
                        v1[v34,v33] <<Finch.initwrite(false)>>= v35
                    end
                end
            end
        end
        return v1,v3,v4,v5,v6,v7,v2,v8,v9,v0,v10,v11,v12
    end
end)

function kernel_e602ce10eafe40c8bba73e3b97d678d4(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v17, v18)
    glam_s_v0 = Finch.Scalar{0, Int64}(glam_scalar_value(v0))
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_results = kernel_e602ce10eafe40c8bba73e3b97d678d4_scalars(glam_s_v0, v1, v2, v3, glam_s_v4, glam_s_v5, v6, v7, v8, v9, glam_s_v10, v11, v12, glam_s_v13, v17, v18)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v13, glam_s_v13)
    return map(x -> x === glam_s_v13 ? v13 : x === glam_s_v10 ? v10 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 78
# arguments: ##H_slice#3_stored#170 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##H_slice#3_stored#171 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##upd_alt#162_size#168 :: FiberTensorFType(ElementLevelFType(fv=0)), ##upd_alt#162_size#169 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_slice#3 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #W_alt#146 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#149 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#162 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_est#172 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #upd_use_dense#167 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #H_slice#3, #W_alt#146, #W_in_dense#149, #upd_alt#162, #upd_use_dense#167, G, H, W, bc_update, d, nS0, paths, upd
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Scalar{0, Int64}(0)
        v3 = Finch.Scalar{0, Int64}(0)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v6 = Finch.Scalar{false, Bool}(false)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v12 = Finch.Scalar{0, Int64}(0)
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Scalar{0.0, Float64}(0.0)
        v17 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_0d232c3b1e8f4157adf9b76c18007ebc_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v16[] := min((v0[] * v1[]),(v2[] * v3[]))
        v17[] := (v16[] > (0.04 * (v2[] * v3[])))
        return v4,v5,v6,v7,v17,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

function kernel_0d232c3b1e8f4157adf9b76c18007ebc(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0, Int64}(glam_scalar_value(v3))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_s_v16 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v16))
    glam_s_v17 = Finch.Scalar{false, Bool}(glam_scalar_value(v17))
    glam_results = kernel_0d232c3b1e8f4157adf9b76c18007ebc_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, v4, v5, glam_s_v6, v7, v8, v9, v10, v11, glam_s_v12, glam_s_v13, v14, v15, glam_s_v16, glam_s_v17)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v16, glam_s_v16)
    glam_scalar_store!(v17, glam_s_v17)
    return map(x -> x === glam_s_v17 ? v17 : x === glam_s_v16 ? v16 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v6 ? v6 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 79
# arguments: #H_slice#3 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #W_alt#146 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#149 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_alt#162 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##upd_alt#162_nnz_count#166 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #W_alt#146, #W_in_dense#149, #upd_alt#162, G, H, W, bc_update, d, nS0, paths, upd, ##upd_alt#162_nnz_count#166
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v3 = Finch.Scalar{false, Bool}(false)
        v4 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v7 = Finch.Scalar{0, Int64}(0)
        v8 = Finch.Scalar{0, Int64}(0)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v12 = Finch.Scalar{0, Int64}(0)
        v13 = 1
        v14 = 1
        v16 = 1
    Finch.@finch_kernel function kernel_5d8d111afa5e414a80d01f942a9c0fd0_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v16)
        v11 .= 0.0
        for v32 = 1:v13
            for v33 = 1:v14
                let v34 = v0[v33,v32]
                    if !isequal(v34,false)
                        for v35 = 1:v16
                            v11[v33,v32] += ifelse(v34,(v1[v35,v33] * v2[v35,v32]),0.0)
                        end
                    end
                end
            end
        end
        v12 .= 0
        for v36 = 1:v13
            for v37 = 1:v14
                v12[] += !isequal(v11[v37,v36],0.0)
            end
        end
        return v2,v3,v11,v1,v4,v5,v6,v7,v8,v9,v10,v12
    end
end)

function kernel_5d8d111afa5e414a80d01f942a9c0fd0(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v16)
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v7 = Finch.Scalar{0, Int64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_results = kernel_5d8d111afa5e414a80d01f942a9c0fd0_scalars(v0, v1, v2, glam_s_v3, v4, v5, v6, glam_s_v7, glam_s_v8, v9, v10, v11, glam_s_v12, v13, v14, v16)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v12, glam_s_v12)
    return map(x -> x === glam_s_v12 ? v12 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 80
# arguments: ##upd_alt#162_stored#173 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##upd_alt#162_stored#174 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##upd_alt#162_size#175 :: FiberTensorFType(ElementLevelFType(fv=0)), ##upd_alt#162_size#176 :: FiberTensorFType(ElementLevelFType(fv=0)), #W_alt#146 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#149 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#162 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_use_dense#167 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_to_sparse#177 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #W_alt#146, #W_in_dense#149, #upd_alt#162, #upd_to_sparse#177, #upd_use_dense#167, G, H, W, bc_update, d, nS0, paths, upd
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Scalar{0, Int64}(0)
        v3 = Finch.Scalar{0, Int64}(0)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v5 = Finch.Scalar{false, Bool}(false)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v11 = Finch.Scalar{0, Int64}(0)
        v12 = Finch.Scalar{0, Int64}(0)
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Scalar{false, Bool}(false)
        v16 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_a89523c44097430dbb439214ec137f16_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v15[] := ((v0[] * v1[]) > (0.04 * (v2[] * v3[])))
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= !(v15[])
        return v4,v5,v6,v16,v15,v7,v8,v9,v10,v11,v12,v13,v14
    end
end)

function kernel_a89523c44097430dbb439214ec137f16(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0, Int64}(glam_scalar_value(v3))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_s_v15 = Finch.Scalar{false, Bool}(glam_scalar_value(v15))
    glam_s_v16 = Finch.Scalar{false, Bool}(glam_scalar_value(v16))
    glam_results = kernel_a89523c44097430dbb439214ec137f16_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, v4, glam_s_v5, v6, v7, v8, v9, v10, glam_s_v11, glam_s_v12, v13, v14, glam_s_v15, glam_s_v16)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v16, glam_s_v16)
    return map(x -> x === glam_s_v16 ? v16 : x === glam_s_v15 ? v15 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v5 ? v5 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 81
# arguments: #upd_alt#162 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_alt#146 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#149 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_use_dense#167 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: #W_alt#146, #W_in_dense#149, #upd_alt#162, #upd_use_dense#167, G, H, W, bc_update, d, nS0, paths, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v2 = Finch.Scalar{false, Bool}(false)
        v3 = Finch.Scalar{false, Bool}(false)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v8 = Finch.Scalar{0, Int64}(0)
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_1ff69c33646f4630a7680d3f86ec0d50_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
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

function kernel_1ff69c33646f4630a7680d3f86ec0d50(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_results = kernel_1ff69c33646f4630a7680d3f86ec0d50_scalars(v0, v1, glam_s_v2, glam_s_v3, v4, v5, v6, v7, glam_s_v8, glam_s_v9, v10, v11, v12, v13)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    return map(x -> x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 82
# arguments: #H_slice#3 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #W_alt#146 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#149 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#162 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_use_dense#167 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: #W_alt#146, #W_in_dense#149, #upd_alt#162, #upd_use_dense#167, G, H, W, bc_update, d, nS0, paths, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v3 = Finch.Scalar{false, Bool}(false)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v5 = Finch.Scalar{false, Bool}(false)
        v6 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = 1
        v14 = 1
        v16 = 1
    Finch.@finch_kernel function kernel_d9af6c03bc9d4cc2ab202c43d6ea26c5_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v16)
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

function kernel_d9af6c03bc9d4cc2ab202c43d6ea26c5(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v16)
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_results = kernel_d9af6c03bc9d4cc2ab202c43d6ea26c5_scalars(v0, v1, v2, glam_s_v3, v4, glam_s_v5, v6, v7, v8, glam_s_v9, glam_s_v10, v11, v12, v13, v14, v16)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    return map(x -> x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v5 ? v5 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 83
# arguments: #upd_use_dense#167 :: FiberTensorFType(ElementLevelFType(fv=False)), #W_alt#146 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#149 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#162 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_in_dense#165 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #W_alt#146, #W_in_dense#149, #upd_alt#162, #upd_in_dense#165, G, H, W, bc_update, d, nS0, paths, upd
eval(let
        v0 = Finch.Scalar{false, Bool}(false)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v2 = Finch.Scalar{false, Bool}(false)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v8 = Finch.Scalar{0, Int64}(0)
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_ad352e6a179e4582a3d81e295265c2bc_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v12,v4,v5,v6,v7,v8,v9,v10,v11
    end
end)

function kernel_ad352e6a179e4582a3d81e295265c2bc(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v12 = Finch.Scalar{false, Bool}(glam_scalar_value(v12))
    glam_results = kernel_ad352e6a179e4582a3d81e295265c2bc_scalars(glam_s_v0, v1, glam_s_v2, v3, v4, v5, v6, v7, glam_s_v8, glam_s_v9, v10, v11, glam_s_v12)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v12, glam_s_v12)
    return map(x -> x === glam_s_v12 ? v12 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v2 ? v2 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 84
# arguments: ##H_slice#3_stored#181 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##H_slice#3_stored#182 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##upd_alt#162_size#179 :: FiberTensorFType(ElementLevelFType(fv=0)), ##upd_alt#162_size#180 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_slice#3 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #W_alt#146 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#149 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#162 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_est#183 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #upd_use_dense#178 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #H_slice#3, #W_alt#146, #W_in_dense#149, #upd_alt#162, #upd_use_dense#178, G, H, W, bc_update, d, nS0, paths, upd
# reuses kernel_0d232c3b1e8f4157adf9b76c18007ebc

# block kernel 85
# arguments: #H_slice#3 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #W_alt#146 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#149 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_alt#162 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##upd_alt#162_nnz_count#166 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #W_alt#146, #W_in_dense#149, #upd_alt#162, G, H, W, bc_update, d, nS0, paths, upd, ##upd_alt#162_nnz_count#166
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v4 = Finch.Scalar{false, Bool}(false)
        v5 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v7 = Finch.Scalar{0, Int64}(0)
        v8 = Finch.Scalar{0, Int64}(0)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v12 = Finch.Scalar{0, Int64}(0)
        v13 = 1
        v14 = 1
        v16 = 1
    Finch.@finch_kernel function kernel_6318f55eb5a64e99a722fde08e722991_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v16)
        v11 .= 0.0
        for v32 = 1:v13
            for v33 = 1:v14
                let v34 = v0[v33,v32]
                    if !isequal(v34,false)
                        for v35 = 1:v16
                            v11[v33,v32] += ifelse(v34,(v1[v35,v33] * v2[Finch.follow(v35),v32]),0.0)
                        end
                    end
                end
            end
        end
        v12 .= 0
        for v36 = 1:v13
            for v37 = 1:v14
                v12[] += !isequal(v11[v37,v36],0.0)
            end
        end
        return v3,v4,v11,v1,v5,v2,v6,v7,v8,v9,v10,v12
    end
end)

function kernel_6318f55eb5a64e99a722fde08e722991(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v16)
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v7 = Finch.Scalar{0, Int64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_results = kernel_6318f55eb5a64e99a722fde08e722991_scalars(v0, v1, v2, v3, glam_s_v4, v5, v6, glam_s_v7, glam_s_v8, v9, v10, v11, glam_s_v12, v13, v14, v16)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v12, glam_s_v12)
    return map(x -> x === glam_s_v12 ? v12 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 86
# arguments: ##upd_alt#162_stored#184 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##upd_alt#162_stored#185 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##upd_alt#162_size#186 :: FiberTensorFType(ElementLevelFType(fv=0)), ##upd_alt#162_size#187 :: FiberTensorFType(ElementLevelFType(fv=0)), #W_alt#146 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#149 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#162 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_use_dense#178 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_to_sparse#188 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #W_alt#146, #W_in_dense#149, #upd_alt#162, #upd_to_sparse#188, #upd_use_dense#178, G, H, W, bc_update, d, nS0, paths, upd
# reuses kernel_a89523c44097430dbb439214ec137f16

# block kernel 87
# arguments: #upd_alt#162 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_alt#146 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#149 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_use_dense#178 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: #W_alt#146, #W_in_dense#149, #upd_alt#162, #upd_use_dense#178, G, H, W, bc_update, d, nS0, paths, upd
# reuses kernel_1ff69c33646f4630a7680d3f86ec0d50

# block kernel 88
# arguments: #H_slice#3 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #W_alt#146 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#149 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#162 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_use_dense#178 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: #W_alt#146, #W_in_dense#149, #upd_alt#162, #upd_use_dense#178, G, H, W, bc_update, d, nS0, paths, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v4 = Finch.Scalar{false, Bool}(false)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v6 = Finch.Scalar{false, Bool}(false)
        v7 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = 1
        v14 = 1
        v16 = 1
    Finch.@finch_kernel function kernel_c933ba4b45da41d887aa589dfc220a68_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v16)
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

function kernel_c933ba4b45da41d887aa589dfc220a68(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v16)
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_results = kernel_c933ba4b45da41d887aa589dfc220a68_scalars(v0, v1, v2, v3, glam_s_v4, v5, glam_s_v6, v7, v8, glam_s_v9, glam_s_v10, v11, v12, v13, v14, v16)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    return map(x -> x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v6 ? v6 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 89
# arguments: #upd_use_dense#178 :: FiberTensorFType(ElementLevelFType(fv=False)), #W_alt#146 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#149 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#162 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_in_dense#165 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #W_alt#146, #W_in_dense#149, #upd_alt#162, #upd_in_dense#165, G, H, W, bc_update, d, nS0, paths, upd
# reuses kernel_ad352e6a179e4582a3d81e295265c2bc

# block kernel 90
# arguments: bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_alt#162 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_alt#146 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#149 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_in_dense#165 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: #W_alt#146, #W_in_dense#149, #upd_alt#162, #upd_in_dense#165, G, H, W, bc_update, d, nS0, paths, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v4 = Finch.Scalar{false, Bool}(false)
        v5 = Finch.Scalar{false, Bool}(false)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_2bd8e08b6c034808a11957a89fa8bd3d_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        for v29 = 1:v12
            for v30 = 1:v13
                v0[v30,v29] += (v1[v30,v29] * v2[v30,v29])
            end
        end
        return v3,v4,v1,v5,v6,v7,v8,v0,v9,v10,v2,v11
    end
end)

function kernel_2bd8e08b6c034808a11957a89fa8bd3d(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13)
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_results = kernel_2bd8e08b6c034808a11957a89fa8bd3d_scalars(v0, v1, v2, v3, glam_s_v4, glam_s_v5, v6, v7, v8, glam_s_v9, glam_s_v10, v11, v12, v13)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    return map(x -> x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 91
# arguments: bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_alt#146 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#149 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#162 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_in_dense#165 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #W_alt#146, #W_in_dense#149, #upd_alt#162, #upd_in_dense#165, G, H, W, bc_update, d, nS0, paths, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v4 = Finch.Scalar{false, Bool}(false)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v6 = Finch.Scalar{false, Bool}(false)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = Finch.Scalar{0, Int64}(0)
        v12 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_2398508ec5a1437e993a6e493aad2b6b_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        for v29 = 1:v12
            for v30 = 1:v13
                v0[v30,v29] += (v1[v30,v29] * v2[v30,v29])
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v0,v10,v11,v2,v1
    end
end)

function kernel_2398508ec5a1437e993a6e493aad2b6b(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13)
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_results = kernel_2398508ec5a1437e993a6e493aad2b6b_scalars(v0, v1, v2, v3, glam_s_v4, v5, glam_s_v6, v7, v8, v9, glam_s_v10, glam_s_v11, v12, v13)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    return map(x -> x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v6 ? v6 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 92
# arguments: d :: FiberTensorFType(ElementLevelFType(fv=0)), #W_alt#146 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#149 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#162 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_in_dense#165 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #d#11 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#14 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #W_alt#146, #W_in_dense#149, #condition#14, #upd_alt#162, #upd_in_dense#165, G, H, W, bc_update, d, nS0, paths, upd
eval(let
        v0 = Finch.Scalar{0, Int64}(0)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v2 = Finch.Scalar{false, Bool}(false)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v4 = Finch.Scalar{false, Bool}(false)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Scalar{0, Int64}(0)
        v13 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_f52716dbca4a47a7977c1caaa5900a7e_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v12[] := (v0[] - 1)
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= (v12[] > 2)
        return v1,v2,v13,v3,v4,v5,v6,v7,v8,v12,v9,v10,v11
    end
end)

function kernel_f52716dbca4a47a7977c1caaa5900a7e(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13)
    glam_s_v0 = Finch.Scalar{0, Int64}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{false, Bool}(glam_scalar_value(v13))
    glam_results = kernel_f52716dbca4a47a7977c1caaa5900a7e_scalars(glam_s_v0, v1, glam_s_v2, v3, glam_s_v4, v5, v6, v7, v8, glam_s_v9, v10, v11, glam_s_v12, glam_s_v13)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    return map(x -> x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v9 ? v9 : x === glam_s_v4 ? v4 : x === glam_s_v2 ? v2 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 93
# arguments: bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), centrality :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #centrality#9 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0)))
# produces: centrality
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v1 = Finch.Scalar{0, Int64}(0)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v4 = 1
        v5 = 1
    Finch.@finch_kernel function kernel_31a755fc9d12459fa1d96bea4b734725_scalars(v0,v1,v2,v3,v4,v5)
        v2 .= 0.0
        for v8 = 1:v4
            for v9 = 1:v5
                v2[v9] += v0[v9,v8]
            end
        end
        for v10 = 1:v5
            v3[v10] := (v2[v10] - v1[])
        end
        return v3
    end
end)

function kernel_31a755fc9d12459fa1d96bea4b734725(v0, v1, v2, v3, v4, v5)
    glam_s_v1 = Finch.Scalar{0, Int64}(glam_scalar_value(v1))
    glam_results = kernel_31a755fc9d12459fa1d96bea4b734725_scalars(v0, glam_s_v1, v2, v3, v4, v5)
    glam_scalar_store!(v1, glam_s_v1)
    return map(x -> x === glam_s_v1 ? v1 : x, glam_results)
end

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
    local nS0, nG0, paths, H, unvisited, _unvisited_nnz_count_37, bc_update, W, upd, frontier, d, nonempty, _init_arg_7, _init_arg_8, _frontier_6, _init_arg_18, _init_arg_19, _frontier_alt_17, __frontier_alt_17_nnz_count_21, _frontier_in_dense_20, _init_arg_34, _init_arg_35, _unvisited_alt_33, _unvisited_in_dense_36, _init_arg_82, _init_arg_83, __frontier_6_alt_81, ___frontier_6_alt_81_nnz_count_85, __frontier_6_in_dense_84, _G_stored_93, _G_stored_108, _G_stored_123, _G_stored_138, _init_arg_13, _unvisited_size_39, _unvisited_size_40, _unvisited_stored_41, _unvisited_stored_42, _unvisited_est_43, _unvisited_use_dense_38, _unvisited_nnz_delta_744, _unvisited_stored_44, _unvisited_stored_45, _unvisited_size_46, _unvisited_size_47, _unvisited_to_sparse_48, _unvisited_size_49, _unvisited_size_50, __unvisited_alt_33_stored_51, __unvisited_alt_33_stored_52, _unvisited_est_53, _unvisited_stored_54, _unvisited_stored_55, _unvisited_size_56, _unvisited_size_57, _unvisited_to_sparse_58, ___frontier_6_alt_81_size_87, ___frontier_6_alt_81_size_88, __frontier_alt_17_size_89, _unvisited_stored_90, __frontier_alt_17_size_91, _G_size_92, _unvisited_stored_94, __frontier_6_est_95, __frontier_6_use_dense_86, ___frontier_6_alt_81_stored_96, ___frontier_6_alt_81_stored_97, ___frontier_6_alt_81_size_98, ___frontier_6_alt_81_size_99, __frontier_6_to_sparse_100, ___frontier_6_alt_81_size_102, ___frontier_6_alt_81_size_103, __frontier_alt_17_size_104, __unvisited_alt_33_size_105, __frontier_alt_17_size_106, _G_size_107, __unvisited_alt_33_stored_109, __frontier_6_est_110, __frontier_6_use_dense_101, ___frontier_6_alt_81_stored_111, ___frontier_6_alt_81_stored_112, ___frontier_6_alt_81_size_113, ___frontier_6_alt_81_size_114, __frontier_6_to_sparse_115, _unvisited_size_60, _unvisited_size_61, _unvisited_stored_62, _unvisited_stored_63, _unvisited_est_64, _unvisited_use_dense_59, _unvisited_nnz_delta_2352, _unvisited_stored_65, _unvisited_stored_66, _unvisited_size_67, _unvisited_size_68, _unvisited_to_sparse_69, _unvisited_size_70, _unvisited_size_71, __unvisited_alt_33_stored_72, __unvisited_alt_33_stored_73, _unvisited_est_74, _unvisited_stored_75, _unvisited_stored_76, _unvisited_size_77, _unvisited_size_78, _unvisited_to_sparse_79, ___frontier_6_alt_81_size_117, ___frontier_6_alt_81_size_118, _frontier_stored_119, _unvisited_stored_120, _frontier_stored_121, _G_size_122, _unvisited_stored_124, __frontier_6_est_125, __frontier_6_use_dense_116, ___frontier_6_alt_81_stored_126, ___frontier_6_alt_81_stored_127, ___frontier_6_alt_81_size_128, ___frontier_6_alt_81_size_129, __frontier_6_to_sparse_130, ___frontier_6_alt_81_size_132, ___frontier_6_alt_81_size_133, _frontier_stored_134, __unvisited_alt_33_size_135, _frontier_stored_136, _G_size_137, __unvisited_alt_33_stored_139, __frontier_6_est_140, __frontier_6_use_dense_131, ___frontier_6_alt_81_stored_141, ___frontier_6_alt_81_stored_142, ___frontier_6_alt_81_size_143, ___frontier_6_alt_81_size_144, __frontier_6_to_sparse_145, __frontier_alt_17_size_23, __frontier_alt_17_size_24, __frontier_6_stored_25, __frontier_6_stored_26, _frontier_est_27, _frontier_use_dense_22, __frontier_alt_17_stored_28, __frontier_alt_17_stored_29, __frontier_alt_17_size_30, __frontier_alt_17_size_31, _frontier_to_sparse_32, _unvisited_in_alt_80, _condition_14, _init_arg_147, _init_arg_148, _W_alt_146, __W_alt_146_nnz_count_150, _W_in_dense_149, _init_arg_163, _init_arg_164, _upd_alt_162, __upd_alt_162_nnz_count_166, _upd_in_dense_165, _H_size_1, _H_size_2, _H_slice_0, _init_arg_15, __W_alt_146_size_152, __W_alt_146_size_153, __H_slice_0_stored_154, __H_slice_0_stored_155, _W_est_156, _W_use_dense_151, __W_alt_146_stored_157, __W_alt_146_stored_158, __W_alt_146_size_159, __W_alt_146_size_160, _W_to_sparse_161, _H_slice_3, _init_arg_16, __upd_alt_162_size_168, __upd_alt_162_size_169, __H_slice_3_stored_170, __H_slice_3_stored_171, _upd_est_172, _upd_use_dense_167, __upd_alt_162_stored_173, __upd_alt_162_stored_174, __upd_alt_162_size_175, __upd_alt_162_size_176, _upd_to_sparse_177, __upd_alt_162_size_179, __upd_alt_162_size_180, __H_slice_3_stored_181, __H_slice_3_stored_182, _upd_est_183, _upd_use_dense_178, __upd_alt_162_stored_184, __upd_alt_162_stored_185, __upd_alt_162_size_186, __upd_alt_162_size_187, _upd_to_sparse_188, _d_11, centrality, _centrality_9
    glam_args = (G, S, )
    nS0 = glam_size(S, 0)
    nG0 = glam_size(G, 0)
    paths = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(nS0[]) * Int(nG0[]))), Int(nG0[])), Int(nS0[])))
    H = Finch.Tensor(Finch.SparseHashLevel{Int64}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, fill(Bool(false), 0)), Int(nG0[]), Finch.PlusOneVector(zeros(Int64, 0 * Int(nS0[]) + 1)), Finch.PlusOneVector(Int64[])), Int(nS0[])), Int(nG0[]), 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(zeros(Int64, 2)), UInt8[], Int64[], Tuple{Int64,Int64,UInt8}[], Int64[], zeros(Int, 1)))
    unvisited = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(nS0[]) * Int(nG0[]))), Int(nG0[])), Int(nS0[])))
    _unvisited_nnz_count_37 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
    _unvisited_nnz_count_37 = glam_release!(_unvisited_nnz_count_37, glam_args)
    bc_update = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(nS0[]) * Int(nG0[]))), Int(nG0[])), Int(nS0[])))
    W = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(nS0[]) * Int(nG0[]))), Int(nG0[]), Finch.PlusOneVector(zeros(Int64, Int(nS0[]) + 1)), zeros(Bool, Int(nS0[]) * Int(nG0[])), Finch.PlusOneVector(Int64[])), Int(nS0[])))
    upd = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(nS0[]) * Int(nG0[]))), Int(nG0[]), Finch.PlusOneVector(zeros(Int64, Int(nS0[]) + 1)), zeros(Bool, Int(nS0[]) * Int(nG0[])), Finch.PlusOneVector(Int64[])), Int(nS0[])))
    nG0 = glam_release!(nG0, glam_args)
    frontier = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(S, 0), finch_size(S, 1), ))
    d = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    nonempty = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    _unvisited_nnz_count_37 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    (G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, _unvisited_nnz_count_37, ) = kernel_7d18a60f39c0446398e9b3f7eaa7dc5a(S, paths, unvisited, G, H, W, bc_update, nS0, upd, frontier, d, nonempty, _unvisited_nnz_count_37, finch_size(S, 0), finch_size(S, 1), finch_size(unvisited, 0), finch_size(unvisited, 1))
    _init_arg_7 = glam_size(frontier, 0)
    _init_arg_8 = glam_size(frontier, 1)
    _frontier_6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(_init_arg_7[]) * Int(_init_arg_8[]))), Int(_init_arg_8[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_7[]) + 1)), zeros(Bool, Int(_init_arg_7[]) * Int(_init_arg_8[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_7[])))
    _init_arg_7 = glam_release!(_init_arg_7, glam_args)
    _init_arg_8 = glam_release!(_init_arg_8, glam_args)
    _init_arg_18 = glam_size(frontier, 0)
    _init_arg_19 = glam_size(frontier, 1)
    _frontier_alt_17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(_init_arg_18[]) * Int(_init_arg_19[]))), Int(_init_arg_19[])), Int(_init_arg_18[])))
    _init_arg_18 = glam_release!(_init_arg_18, glam_args)
    _init_arg_19 = glam_release!(_init_arg_19, glam_args)
    __frontier_alt_17_nnz_count_21 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
    __frontier_alt_17_nnz_count_21 = glam_release!(__frontier_alt_17_nnz_count_21, glam_args)
    _frontier_in_dense_20 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (_frontier_6, _frontier_alt_17, _frontier_in_dense_20, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, ) = kernel_707fa7ed6d194e2abae4b7fcbbff3b85(_frontier_6, _frontier_alt_17, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, _frontier_in_dense_20)
    _init_arg_34 = glam_size(unvisited, 0)
    _init_arg_35 = glam_size(unvisited, 1)
    _unvisited_alt_33 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_34[]) * Int(_init_arg_35[]))), Int(_init_arg_35[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_34[]) + 1)), zeros(Bool, Int(_init_arg_34[]) * Int(_init_arg_35[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_34[])))
    _init_arg_34 = glam_release!(_init_arg_34, glam_args)
    _init_arg_35 = glam_release!(_init_arg_35, glam_args)
    _unvisited_in_dense_36 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (_frontier_6, _frontier_alt_17, _frontier_in_dense_20, _unvisited_alt_33, _unvisited_in_dense_36, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, ) = kernel_c0d6645881dc4d7ba0ab57b1abb82566(_frontier_6, _frontier_alt_17, _frontier_in_dense_20, _unvisited_alt_33, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, _unvisited_in_dense_36)
    _init_arg_82 = glam_size(_frontier_6, 0)
    _init_arg_83 = glam_size(_frontier_6, 1)
    __frontier_6_alt_81 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(_init_arg_82[]) * Int(_init_arg_83[]))), Int(_init_arg_83[])), Int(_init_arg_82[])))
    _init_arg_82 = glam_release!(_init_arg_82, glam_args)
    _init_arg_83 = glam_release!(_init_arg_83, glam_args)
    ___frontier_6_alt_81_nnz_count_85 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
    __frontier_6_in_dense_84 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (__frontier_6_alt_81, __frontier_6_in_dense_84, _frontier_6, _frontier_alt_17, _frontier_in_dense_20, _unvisited_alt_33, _unvisited_in_dense_36, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, ) = kernel_041805705995450bb3eb594d02655024(__frontier_6_alt_81, _frontier_6, _frontier_alt_17, _frontier_in_dense_20, _unvisited_alt_33, _unvisited_in_dense_36, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, __frontier_6_in_dense_84)
    _G_stored_93 = glam_dimension_size(G, 1)
    _G_stored_108 = glam_dimension_size(G, 1)
    _G_stored_123 = glam_dimension_size(G, 1)
    _G_stored_138 = glam_dimension_size(G, 1)
    while nonempty[]
        nonempty = glam_release!(nonempty, glam_args)
        (__frontier_6_alt_81, _G_stored_108, _G_stored_123, _G_stored_138, _G_stored_93, _frontier_6, _frontier_alt_17, _frontier_in_dense_20, _unvisited_alt_33, _unvisited_in_dense_36, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_2526051f5e994edd863697fa561a8ff4(d, __frontier_6_alt_81, _G_stored_108, _G_stored_123, _G_stored_138, _G_stored_93, _frontier_6, _frontier_alt_17, _frontier_in_dense_20, _unvisited_alt_33, _unvisited_in_dense_36, G, H, W, bc_update, frontier, nS0, paths, unvisited, upd)
        __frontier_6_in_dense_84 = glam_release!(__frontier_6_in_dense_84, glam_args)
        if _frontier_in_dense_20[]
            _frontier_in_dense_20 = glam_release!(_frontier_in_dense_20, glam_args)
            _init_arg_13 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (__frontier_6_alt_81, _G_stored_108, _G_stored_123, _G_stored_138, _G_stored_93, _frontier_6, _frontier_alt_17, _unvisited_alt_33, _unvisited_in_dense_36, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_38c8bc4c64644cd790c222434016425e(paths, _frontier_alt_17, d, H, __frontier_6_alt_81, _G_stored_108, _G_stored_123, _G_stored_138, _G_stored_93, _frontier_6, _unvisited_alt_33, _unvisited_in_dense_36, G, W, bc_update, frontier, nS0, unvisited, upd, _init_arg_13, finch_size(paths, 0), finch_size(paths, 1))
            _init_arg_13 = glam_release!(_init_arg_13, glam_args)
            if _unvisited_in_dense_36[]
                _unvisited_in_dense_36 = glam_release!(_unvisited_in_dense_36, glam_args)
                _unvisited_size_39 = glam_size(unvisited, 0)
                _unvisited_size_40 = glam_size(unvisited, 1)
                _unvisited_stored_41 = glam_nnz(unvisited, _unvisited_nnz_count_37, 0)
                _unvisited_stored_42 = glam_nnz(unvisited, _unvisited_nnz_count_37, 1)
                _unvisited_est_43 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _unvisited_use_dense_38 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_6_alt_81, _G_stored_108, _G_stored_123, _G_stored_138, _G_stored_93, _frontier_6, _frontier_alt_17, _unvisited_alt_33, _unvisited_use_dense_38, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_f8a76c64c3164d99b298e82b2887d8c3(_unvisited_stored_41, _unvisited_stored_42, _unvisited_size_39, _unvisited_size_40, __frontier_6_alt_81, _G_stored_108, _G_stored_123, _G_stored_138, _G_stored_93, _frontier_6, _frontier_alt_17, _unvisited_alt_33, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_est_43, _unvisited_use_dense_38)
                _unvisited_est_43 = glam_release!(_unvisited_est_43, glam_args)
                _unvisited_size_39 = glam_release!(_unvisited_size_39, glam_args)
                _unvisited_size_40 = glam_release!(_unvisited_size_40, glam_args)
                _unvisited_stored_41 = glam_release!(_unvisited_stored_41, glam_args)
                _unvisited_stored_42 = glam_release!(_unvisited_stored_42, glam_args)
                if _unvisited_use_dense_38[]
                    _unvisited_nnz_delta_744 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__frontier_6_alt_81, _G_stored_108, _G_stored_123, _G_stored_138, _G_stored_93, _frontier_6, _frontier_alt_17, _unvisited_alt_33, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_nnz_count_37, ) = kernel_74b083563eda430b9be9ad1d2025995b(unvisited, _frontier_alt_17, __frontier_6_alt_81, _G_stored_108, _G_stored_123, _G_stored_138, _G_stored_93, _frontier_6, _unvisited_alt_33, G, H, W, bc_update, d, frontier, nS0, paths, upd, _unvisited_nnz_count_37, _unvisited_nnz_delta_744, finch_size(unvisited, 0), finch_size(unvisited, 1))
                    _unvisited_nnz_delta_744 = glam_release!(_unvisited_nnz_delta_744, glam_args)
                    _unvisited_use_dense_38 = glam_release!(_unvisited_use_dense_38, glam_args)
                    _unvisited_stored_44 = glam_nnz(unvisited, _unvisited_nnz_count_37, 0)
                    _unvisited_stored_45 = glam_nnz(unvisited, _unvisited_nnz_count_37, 1)
                    _unvisited_size_46 = glam_size(unvisited, 0)
                    _unvisited_size_47 = glam_size(unvisited, 1)
                    _unvisited_use_dense_38 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _unvisited_to_sparse_48 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__frontier_6_alt_81, _G_stored_108, _G_stored_123, _G_stored_138, _G_stored_93, _frontier_6, _frontier_alt_17, _unvisited_alt_33, _unvisited_to_sparse_48, _unvisited_use_dense_38, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_559f132c2015417e9a1806e7fb3f3f9a(_unvisited_stored_44, _unvisited_stored_45, _unvisited_size_46, _unvisited_size_47, __frontier_6_alt_81, _G_stored_108, _G_stored_123, _G_stored_138, _G_stored_93, _frontier_6, _frontier_alt_17, _unvisited_alt_33, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_use_dense_38, _unvisited_to_sparse_48)
                    _unvisited_size_46 = glam_release!(_unvisited_size_46, glam_args)
                    _unvisited_size_47 = glam_release!(_unvisited_size_47, glam_args)
                    _unvisited_stored_44 = glam_release!(_unvisited_stored_44, glam_args)
                    _unvisited_stored_45 = glam_release!(_unvisited_stored_45, glam_args)
                    if _unvisited_to_sparse_48[]
                        _unvisited_to_sparse_48 = glam_release!(_unvisited_to_sparse_48, glam_args)
                        _unvisited_alt_33 = glam_release!(_unvisited_alt_33, glam_args)
                        _unvisited_alt_33 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(unvisited, 0), finch_size(unvisited, 1), ))
                        (__frontier_6_alt_81, _G_stored_108, _G_stored_123, _G_stored_138, _G_stored_93, _frontier_6, _frontier_alt_17, _unvisited_alt_33, _unvisited_use_dense_38, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_ddcfb84b8ea84706899dd9c1bc93885d(unvisited, __frontier_6_alt_81, _G_stored_108, _G_stored_123, _G_stored_138, _G_stored_93, _frontier_6, _frontier_alt_17, _unvisited_use_dense_38, G, H, W, bc_update, d, frontier, nS0, paths, upd, _unvisited_alt_33, finch_size(unvisited, 0), finch_size(unvisited, 1))
                    else
                        _unvisited_to_sparse_48 = glam_release!(_unvisited_to_sparse_48, glam_args)
                    end
                else
                    _unvisited_alt_33 = glam_release!(_unvisited_alt_33, glam_args)
                    _unvisited_alt_33 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(unvisited, 0), finch_size(unvisited, 1), ))
                    (__frontier_6_alt_81, _G_stored_108, _G_stored_123, _G_stored_138, _G_stored_93, _frontier_6, _frontier_alt_17, _unvisited_alt_33, _unvisited_use_dense_38, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_e474d51df7e44ebdb3d68b30d43f6762(unvisited, _frontier_alt_17, __frontier_6_alt_81, _G_stored_108, _G_stored_123, _G_stored_138, _G_stored_93, _frontier_6, _unvisited_use_dense_38, G, H, W, bc_update, d, frontier, nS0, paths, upd, _unvisited_alt_33, finch_size(unvisited, 0), finch_size(unvisited, 1))
                end
            else
                _unvisited_in_dense_36 = glam_release!(_unvisited_in_dense_36, glam_args)
                _unvisited_size_49 = glam_size(unvisited, 0)
                _unvisited_size_50 = glam_size(unvisited, 1)
                __unvisited_alt_33_stored_51 = glam_dimension_size(_unvisited_alt_33, 0)
                __unvisited_alt_33_stored_52 = glam_dimension_size(_unvisited_alt_33, 1)
                _unvisited_est_53 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _unvisited_use_dense_38 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_6_alt_81, _G_stored_108, _G_stored_123, _G_stored_138, _G_stored_93, _frontier_6, _frontier_alt_17, _unvisited_alt_33, _unvisited_use_dense_38, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_f8a76c64c3164d99b298e82b2887d8c3(__unvisited_alt_33_stored_51, __unvisited_alt_33_stored_52, _unvisited_size_49, _unvisited_size_50, __frontier_6_alt_81, _G_stored_108, _G_stored_123, _G_stored_138, _G_stored_93, _frontier_6, _frontier_alt_17, _unvisited_alt_33, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_est_53, _unvisited_use_dense_38)
                __unvisited_alt_33_stored_51 = glam_release!(__unvisited_alt_33_stored_51, glam_args)
                __unvisited_alt_33_stored_52 = glam_release!(__unvisited_alt_33_stored_52, glam_args)
                _unvisited_est_53 = glam_release!(_unvisited_est_53, glam_args)
                _unvisited_size_49 = glam_release!(_unvisited_size_49, glam_args)
                _unvisited_size_50 = glam_release!(_unvisited_size_50, glam_args)
                if _unvisited_use_dense_38[]
                    _unvisited_nnz_count_37 = glam_release!(_unvisited_nnz_count_37, glam_args)
                    unvisited = glam_release!(unvisited, glam_args)
                    unvisited = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_unvisited_alt_33, 0), finch_size(_unvisited_alt_33, 1), ))
                    _unvisited_nnz_count_37 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__frontier_6_alt_81, _G_stored_108, _G_stored_123, _G_stored_138, _G_stored_93, _frontier_6, _frontier_alt_17, _unvisited_alt_33, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_nnz_count_37, ) = kernel_cb404c954a104a88967f46d921321137(_unvisited_alt_33, _frontier_alt_17, __frontier_6_alt_81, _G_stored_108, _G_stored_123, _G_stored_138, _G_stored_93, _frontier_6, G, H, W, bc_update, d, frontier, nS0, paths, upd, unvisited, _unvisited_nnz_count_37, finch_size(_unvisited_alt_33, 0), finch_size(_unvisited_alt_33, 1))
                    _unvisited_use_dense_38 = glam_release!(_unvisited_use_dense_38, glam_args)
                    _unvisited_stored_54 = glam_nnz(unvisited, _unvisited_nnz_count_37, 0)
                    _unvisited_stored_55 = glam_nnz(unvisited, _unvisited_nnz_count_37, 1)
                    _unvisited_size_56 = glam_size(unvisited, 0)
                    _unvisited_size_57 = glam_size(unvisited, 1)
                    _unvisited_use_dense_38 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _unvisited_to_sparse_58 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__frontier_6_alt_81, _G_stored_108, _G_stored_123, _G_stored_138, _G_stored_93, _frontier_6, _frontier_alt_17, _unvisited_alt_33, _unvisited_to_sparse_58, _unvisited_use_dense_38, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_559f132c2015417e9a1806e7fb3f3f9a(_unvisited_stored_54, _unvisited_stored_55, _unvisited_size_56, _unvisited_size_57, __frontier_6_alt_81, _G_stored_108, _G_stored_123, _G_stored_138, _G_stored_93, _frontier_6, _frontier_alt_17, _unvisited_alt_33, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_use_dense_38, _unvisited_to_sparse_58)
                    _unvisited_size_56 = glam_release!(_unvisited_size_56, glam_args)
                    _unvisited_size_57 = glam_release!(_unvisited_size_57, glam_args)
                    _unvisited_stored_54 = glam_release!(_unvisited_stored_54, glam_args)
                    _unvisited_stored_55 = glam_release!(_unvisited_stored_55, glam_args)
                    if _unvisited_to_sparse_58[]
                        _unvisited_to_sparse_58 = glam_release!(_unvisited_to_sparse_58, glam_args)
                        _unvisited_alt_33 = glam_release!(_unvisited_alt_33, glam_args)
                        _unvisited_alt_33 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(unvisited, 0), finch_size(unvisited, 1), ))
                        (__frontier_6_alt_81, _G_stored_108, _G_stored_123, _G_stored_138, _G_stored_93, _frontier_6, _frontier_alt_17, _unvisited_alt_33, _unvisited_use_dense_38, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_ddcfb84b8ea84706899dd9c1bc93885d(unvisited, __frontier_6_alt_81, _G_stored_108, _G_stored_123, _G_stored_138, _G_stored_93, _frontier_6, _frontier_alt_17, _unvisited_use_dense_38, G, H, W, bc_update, d, frontier, nS0, paths, upd, _unvisited_alt_33, finch_size(unvisited, 0), finch_size(unvisited, 1))
                    else
                        _unvisited_to_sparse_58 = glam_release!(_unvisited_to_sparse_58, glam_args)
                    end
                else
                    (__frontier_6_alt_81, _G_stored_108, _G_stored_123, _G_stored_138, _G_stored_93, _frontier_6, _frontier_alt_17, _unvisited_alt_33, _unvisited_use_dense_38, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_5ccd8ca05c8e452283a81ccb42f5b410(_unvisited_alt_33, _frontier_alt_17, __frontier_6_alt_81, _G_stored_108, _G_stored_123, _G_stored_138, _G_stored_93, _frontier_6, _unvisited_use_dense_38, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, finch_size(_unvisited_alt_33, 0), finch_size(_unvisited_alt_33, 1))
                end
            end
            _unvisited_in_dense_36 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__frontier_6_alt_81, _G_stored_108, _G_stored_123, _G_stored_138, _G_stored_93, _frontier_6, _frontier_alt_17, _unvisited_alt_33, _unvisited_in_dense_36, _unvisited_use_dense_38, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_d8506a4adaca45468cbb00da9cc40bac(_unvisited_use_dense_38, __frontier_6_alt_81, _G_stored_108, _G_stored_123, _G_stored_138, _G_stored_93, _frontier_6, _frontier_alt_17, _unvisited_alt_33, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_in_dense_36)
            if _unvisited_use_dense_38[]
                _unvisited_use_dense_38 = glam_release!(_unvisited_use_dense_38, glam_args)
                ___frontier_6_alt_81_size_87 = glam_size(__frontier_6_alt_81, 0)
                ___frontier_6_alt_81_size_88 = glam_size(__frontier_6_alt_81, 1)
                __frontier_alt_17_size_89 = glam_size(_frontier_alt_17, 0)
                _unvisited_stored_90 = glam_nnz(unvisited, _unvisited_nnz_count_37, 0)
                __frontier_alt_17_size_91 = glam_size(_frontier_alt_17, 1)
                _G_size_92 = glam_size(G, 0)
                _unvisited_stored_94 = glam_nnz(unvisited, _unvisited_nnz_count_37, 1)
                __frontier_6_est_95 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                __frontier_6_use_dense_86 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_6_alt_81, __frontier_6_use_dense_86, _G_stored_108, _G_stored_123, _G_stored_138, _G_stored_93, _frontier_6, _frontier_alt_17, _unvisited_alt_33, _unvisited_in_dense_36, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_6a57f21c670c4f7795ff240675e4cc74(__frontier_alt_17_size_89, _unvisited_stored_90, __frontier_alt_17_size_91, _G_size_92, _G_stored_93, _unvisited_stored_94, ___frontier_6_alt_81_size_87, ___frontier_6_alt_81_size_88, __frontier_6_alt_81, _G_stored_108, _G_stored_123, _G_stored_138, _frontier_6, _frontier_alt_17, _unvisited_alt_33, _unvisited_in_dense_36, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_6_est_95, __frontier_6_use_dense_86)
                ___frontier_6_alt_81_size_87 = glam_release!(___frontier_6_alt_81_size_87, glam_args)
                ___frontier_6_alt_81_size_88 = glam_release!(___frontier_6_alt_81_size_88, glam_args)
                __frontier_6_est_95 = glam_release!(__frontier_6_est_95, glam_args)
                __frontier_alt_17_size_89 = glam_release!(__frontier_alt_17_size_89, glam_args)
                __frontier_alt_17_size_91 = glam_release!(__frontier_alt_17_size_91, glam_args)
                _G_size_92 = glam_release!(_G_size_92, glam_args)
                _unvisited_stored_90 = glam_release!(_unvisited_stored_90, glam_args)
                _unvisited_stored_94 = glam_release!(_unvisited_stored_94, glam_args)
                if __frontier_6_use_dense_86[]
                    ___frontier_6_alt_81_nnz_count_85 = glam_release!(___frontier_6_alt_81_nnz_count_85, glam_args)
                    __frontier_6_alt_81 = glam_release!(__frontier_6_alt_81, glam_args)
                    __frontier_6_alt_81 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_frontier_alt_17, 0), finch_size(G, 1), ))
                    ___frontier_6_alt_81_nnz_count_85 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__frontier_6_alt_81, _G_stored_108, _G_stored_123, _G_stored_138, _G_stored_93, _frontier_6, _frontier_alt_17, _unvisited_alt_33, _unvisited_in_dense_36, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ___frontier_6_alt_81_nnz_count_85, ) = kernel_e5b954b7b3d44bafa161e2897709bdbc(_frontier_alt_17, G, unvisited, _G_stored_108, _G_stored_123, _G_stored_138, _G_stored_93, _frontier_6, _unvisited_alt_33, _unvisited_in_dense_36, H, W, bc_update, d, frontier, nS0, paths, upd, __frontier_6_alt_81, ___frontier_6_alt_81_nnz_count_85, finch_size(_frontier_alt_17, 0), finch_size(_frontier_alt_17, 1), finch_size(G, 1))
                    __frontier_6_use_dense_86 = glam_release!(__frontier_6_use_dense_86, glam_args)
                    ___frontier_6_alt_81_stored_96 = glam_nnz(__frontier_6_alt_81, ___frontier_6_alt_81_nnz_count_85, 0)
                    ___frontier_6_alt_81_stored_97 = glam_nnz(__frontier_6_alt_81, ___frontier_6_alt_81_nnz_count_85, 1)
                    ___frontier_6_alt_81_size_98 = glam_size(__frontier_6_alt_81, 0)
                    ___frontier_6_alt_81_size_99 = glam_size(__frontier_6_alt_81, 1)
                    __frontier_6_use_dense_86 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __frontier_6_to_sparse_100 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__frontier_6_alt_81, __frontier_6_to_sparse_100, __frontier_6_use_dense_86, _G_stored_108, _G_stored_123, _G_stored_138, _G_stored_93, _frontier_6, _frontier_alt_17, _unvisited_alt_33, _unvisited_in_dense_36, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_972b5c1242ed4730b4cb9dc2bea279b9(___frontier_6_alt_81_stored_96, ___frontier_6_alt_81_stored_97, ___frontier_6_alt_81_size_98, ___frontier_6_alt_81_size_99, __frontier_6_alt_81, _G_stored_108, _G_stored_123, _G_stored_138, _G_stored_93, _frontier_6, _frontier_alt_17, _unvisited_alt_33, _unvisited_in_dense_36, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_6_use_dense_86, __frontier_6_to_sparse_100)
                    ___frontier_6_alt_81_size_98 = glam_release!(___frontier_6_alt_81_size_98, glam_args)
                    ___frontier_6_alt_81_size_99 = glam_release!(___frontier_6_alt_81_size_99, glam_args)
                    ___frontier_6_alt_81_stored_96 = glam_release!(___frontier_6_alt_81_stored_96, glam_args)
                    ___frontier_6_alt_81_stored_97 = glam_release!(___frontier_6_alt_81_stored_97, glam_args)
                    if __frontier_6_to_sparse_100[]
                        __frontier_6_to_sparse_100 = glam_release!(__frontier_6_to_sparse_100, glam_args)
                        _frontier_6 = glam_release!(_frontier_6, glam_args)
                        _frontier_6 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_6_alt_81, 0), finch_size(__frontier_6_alt_81, 1), ))
                        (__frontier_6_alt_81, __frontier_6_use_dense_86, _G_stored_108, _G_stored_123, _G_stored_138, _G_stored_93, _frontier_6, _frontier_alt_17, _unvisited_alt_33, _unvisited_in_dense_36, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_1b8d5dded0d44c24b3168b73354e4581(__frontier_6_alt_81, __frontier_6_use_dense_86, _G_stored_108, _G_stored_123, _G_stored_138, _G_stored_93, _frontier_alt_17, _unvisited_alt_33, _unvisited_in_dense_36, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_6, finch_size(__frontier_6_alt_81, 0), finch_size(__frontier_6_alt_81, 1))
                    else
                        __frontier_6_to_sparse_100 = glam_release!(__frontier_6_to_sparse_100, glam_args)
                    end
                else
                    _frontier_6 = glam_release!(_frontier_6, glam_args)
                    _frontier_6 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_frontier_alt_17, 0), finch_size(G, 1), ))
                    (__frontier_6_alt_81, __frontier_6_use_dense_86, _G_stored_108, _G_stored_123, _G_stored_138, _G_stored_93, _frontier_6, _frontier_alt_17, _unvisited_alt_33, _unvisited_in_dense_36, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_37c781cf601b4b2bb4f04f50c61c7d42(_frontier_alt_17, G, unvisited, __frontier_6_alt_81, __frontier_6_use_dense_86, _G_stored_108, _G_stored_123, _G_stored_138, _G_stored_93, _unvisited_alt_33, _unvisited_in_dense_36, H, W, bc_update, d, frontier, nS0, paths, upd, _frontier_6, finch_size(_frontier_alt_17, 0), finch_size(_frontier_alt_17, 1), finch_size(G, 1))
                end
                __frontier_6_in_dense_84 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_6_alt_81, __frontier_6_in_dense_84, _G_stored_108, _G_stored_123, _G_stored_138, _G_stored_93, _frontier_6, _frontier_alt_17, _unvisited_alt_33, _unvisited_in_dense_36, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_dd1a821496ea4bb69772b183deca9a0b(__frontier_6_use_dense_86, __frontier_6_alt_81, _G_stored_108, _G_stored_123, _G_stored_138, _G_stored_93, _frontier_6, _frontier_alt_17, _unvisited_alt_33, _unvisited_in_dense_36, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_6_in_dense_84)
                __frontier_6_use_dense_86 = glam_release!(__frontier_6_use_dense_86, glam_args)
            else
                _unvisited_use_dense_38 = glam_release!(_unvisited_use_dense_38, glam_args)
                ___frontier_6_alt_81_size_102 = glam_size(__frontier_6_alt_81, 0)
                ___frontier_6_alt_81_size_103 = glam_size(__frontier_6_alt_81, 1)
                __frontier_alt_17_size_104 = glam_size(_frontier_alt_17, 0)
                __unvisited_alt_33_size_105 = glam_size(_unvisited_alt_33, 0)
                __frontier_alt_17_size_106 = glam_size(_frontier_alt_17, 1)
                _G_size_107 = glam_size(G, 0)
                __unvisited_alt_33_stored_109 = glam_dimension_size(_unvisited_alt_33, 1)
                __frontier_6_est_110 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                __frontier_6_use_dense_101 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_6_alt_81, __frontier_6_use_dense_101, _G_stored_108, _G_stored_123, _G_stored_138, _G_stored_93, _frontier_6, _frontier_alt_17, _unvisited_alt_33, _unvisited_in_dense_36, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_aabaa978929b4ab4a2f32d717449316a(__frontier_alt_17_size_104, __unvisited_alt_33_size_105, __frontier_alt_17_size_106, _G_size_107, _G_stored_108, __unvisited_alt_33_stored_109, ___frontier_6_alt_81_size_102, ___frontier_6_alt_81_size_103, __frontier_6_alt_81, _G_stored_123, _G_stored_138, _G_stored_93, _frontier_6, _frontier_alt_17, _unvisited_alt_33, _unvisited_in_dense_36, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_6_est_110, __frontier_6_use_dense_101)
                ___frontier_6_alt_81_size_102 = glam_release!(___frontier_6_alt_81_size_102, glam_args)
                ___frontier_6_alt_81_size_103 = glam_release!(___frontier_6_alt_81_size_103, glam_args)
                __frontier_6_est_110 = glam_release!(__frontier_6_est_110, glam_args)
                __frontier_alt_17_size_104 = glam_release!(__frontier_alt_17_size_104, glam_args)
                __frontier_alt_17_size_106 = glam_release!(__frontier_alt_17_size_106, glam_args)
                __unvisited_alt_33_size_105 = glam_release!(__unvisited_alt_33_size_105, glam_args)
                __unvisited_alt_33_stored_109 = glam_release!(__unvisited_alt_33_stored_109, glam_args)
                _G_size_107 = glam_release!(_G_size_107, glam_args)
                if __frontier_6_use_dense_101[]
                    ___frontier_6_alt_81_nnz_count_85 = glam_release!(___frontier_6_alt_81_nnz_count_85, glam_args)
                    __frontier_6_alt_81 = glam_release!(__frontier_6_alt_81, glam_args)
                    __frontier_6_alt_81 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_frontier_alt_17, 0), finch_size(G, 1), ))
                    ___frontier_6_alt_81_nnz_count_85 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__frontier_6_alt_81, _G_stored_108, _G_stored_123, _G_stored_138, _G_stored_93, _frontier_6, _frontier_alt_17, _unvisited_alt_33, _unvisited_in_dense_36, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ___frontier_6_alt_81_nnz_count_85, ) = kernel_7350a8a2fe4c4f30aef7f020ace55fd5(_frontier_alt_17, G, _unvisited_alt_33, _G_stored_108, _G_stored_123, _G_stored_138, _G_stored_93, _frontier_6, _unvisited_in_dense_36, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_6_alt_81, ___frontier_6_alt_81_nnz_count_85, finch_size(_frontier_alt_17, 0), finch_size(_frontier_alt_17, 1), finch_size(G, 1))
                    __frontier_6_use_dense_101 = glam_release!(__frontier_6_use_dense_101, glam_args)
                    ___frontier_6_alt_81_stored_111 = glam_nnz(__frontier_6_alt_81, ___frontier_6_alt_81_nnz_count_85, 0)
                    ___frontier_6_alt_81_stored_112 = glam_nnz(__frontier_6_alt_81, ___frontier_6_alt_81_nnz_count_85, 1)
                    ___frontier_6_alt_81_size_113 = glam_size(__frontier_6_alt_81, 0)
                    ___frontier_6_alt_81_size_114 = glam_size(__frontier_6_alt_81, 1)
                    __frontier_6_use_dense_101 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __frontier_6_to_sparse_115 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__frontier_6_alt_81, __frontier_6_to_sparse_115, __frontier_6_use_dense_101, _G_stored_108, _G_stored_123, _G_stored_138, _G_stored_93, _frontier_6, _frontier_alt_17, _unvisited_alt_33, _unvisited_in_dense_36, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_972b5c1242ed4730b4cb9dc2bea279b9(___frontier_6_alt_81_stored_111, ___frontier_6_alt_81_stored_112, ___frontier_6_alt_81_size_113, ___frontier_6_alt_81_size_114, __frontier_6_alt_81, _G_stored_108, _G_stored_123, _G_stored_138, _G_stored_93, _frontier_6, _frontier_alt_17, _unvisited_alt_33, _unvisited_in_dense_36, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_6_use_dense_101, __frontier_6_to_sparse_115)
                    ___frontier_6_alt_81_size_113 = glam_release!(___frontier_6_alt_81_size_113, glam_args)
                    ___frontier_6_alt_81_size_114 = glam_release!(___frontier_6_alt_81_size_114, glam_args)
                    ___frontier_6_alt_81_stored_111 = glam_release!(___frontier_6_alt_81_stored_111, glam_args)
                    ___frontier_6_alt_81_stored_112 = glam_release!(___frontier_6_alt_81_stored_112, glam_args)
                    if __frontier_6_to_sparse_115[]
                        __frontier_6_to_sparse_115 = glam_release!(__frontier_6_to_sparse_115, glam_args)
                        _frontier_6 = glam_release!(_frontier_6, glam_args)
                        _frontier_6 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_6_alt_81, 0), finch_size(__frontier_6_alt_81, 1), ))
                        (__frontier_6_alt_81, __frontier_6_use_dense_101, _G_stored_108, _G_stored_123, _G_stored_138, _G_stored_93, _frontier_6, _frontier_alt_17, _unvisited_alt_33, _unvisited_in_dense_36, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_1b8d5dded0d44c24b3168b73354e4581(__frontier_6_alt_81, __frontier_6_use_dense_101, _G_stored_108, _G_stored_123, _G_stored_138, _G_stored_93, _frontier_alt_17, _unvisited_alt_33, _unvisited_in_dense_36, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_6, finch_size(__frontier_6_alt_81, 0), finch_size(__frontier_6_alt_81, 1))
                    else
                        __frontier_6_to_sparse_115 = glam_release!(__frontier_6_to_sparse_115, glam_args)
                    end
                else
                    _frontier_6 = glam_release!(_frontier_6, glam_args)
                    _frontier_6 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_frontier_alt_17, 0), finch_size(G, 1), ))
                    (__frontier_6_alt_81, __frontier_6_use_dense_101, _G_stored_108, _G_stored_123, _G_stored_138, _G_stored_93, _frontier_6, _frontier_alt_17, _unvisited_alt_33, _unvisited_in_dense_36, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_c20d599870514d119cb36552f3e614c6(_frontier_alt_17, G, _unvisited_alt_33, __frontier_6_alt_81, __frontier_6_use_dense_101, _G_stored_108, _G_stored_123, _G_stored_138, _G_stored_93, _unvisited_in_dense_36, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_6, finch_size(_frontier_alt_17, 0), finch_size(_frontier_alt_17, 1), finch_size(G, 1))
                end
                __frontier_6_in_dense_84 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_6_alt_81, __frontier_6_in_dense_84, _G_stored_108, _G_stored_123, _G_stored_138, _G_stored_93, _frontier_6, _frontier_alt_17, _unvisited_alt_33, _unvisited_in_dense_36, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_dd1a821496ea4bb69772b183deca9a0b(__frontier_6_use_dense_101, __frontier_6_alt_81, _G_stored_108, _G_stored_123, _G_stored_138, _G_stored_93, _frontier_6, _frontier_alt_17, _unvisited_alt_33, _unvisited_in_dense_36, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_6_in_dense_84)
                __frontier_6_use_dense_101 = glam_release!(__frontier_6_use_dense_101, glam_args)
            end
        else
            _frontier_in_dense_20 = glam_release!(_frontier_in_dense_20, glam_args)
            _init_arg_13 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (__frontier_6_alt_81, _G_stored_108, _G_stored_123, _G_stored_138, _G_stored_93, _frontier_6, _frontier_alt_17, _unvisited_alt_33, _unvisited_in_dense_36, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_d17811f86e71423fb107e4157d9d978a(paths, frontier, d, H, __frontier_6_alt_81, _G_stored_108, _G_stored_123, _G_stored_138, _G_stored_93, _frontier_6, _frontier_alt_17, _unvisited_alt_33, _unvisited_in_dense_36, G, W, bc_update, nS0, unvisited, upd, _init_arg_13, finch_size(paths, 0), finch_size(paths, 1))
            _init_arg_13 = glam_release!(_init_arg_13, glam_args)
            if _unvisited_in_dense_36[]
                _unvisited_in_dense_36 = glam_release!(_unvisited_in_dense_36, glam_args)
                _unvisited_size_60 = glam_size(unvisited, 0)
                _unvisited_size_61 = glam_size(unvisited, 1)
                _unvisited_stored_62 = glam_nnz(unvisited, _unvisited_nnz_count_37, 0)
                _unvisited_stored_63 = glam_nnz(unvisited, _unvisited_nnz_count_37, 1)
                _unvisited_est_64 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _unvisited_use_dense_59 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_6_alt_81, _G_stored_108, _G_stored_123, _G_stored_138, _G_stored_93, _frontier_6, _frontier_alt_17, _unvisited_alt_33, _unvisited_use_dense_59, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_f8a76c64c3164d99b298e82b2887d8c3(_unvisited_stored_62, _unvisited_stored_63, _unvisited_size_60, _unvisited_size_61, __frontier_6_alt_81, _G_stored_108, _G_stored_123, _G_stored_138, _G_stored_93, _frontier_6, _frontier_alt_17, _unvisited_alt_33, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_est_64, _unvisited_use_dense_59)
                _unvisited_est_64 = glam_release!(_unvisited_est_64, glam_args)
                _unvisited_size_60 = glam_release!(_unvisited_size_60, glam_args)
                _unvisited_size_61 = glam_release!(_unvisited_size_61, glam_args)
                _unvisited_stored_62 = glam_release!(_unvisited_stored_62, glam_args)
                _unvisited_stored_63 = glam_release!(_unvisited_stored_63, glam_args)
                if _unvisited_use_dense_59[]
                    _unvisited_nnz_delta_2352 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__frontier_6_alt_81, _G_stored_108, _G_stored_123, _G_stored_138, _G_stored_93, _frontier_6, _frontier_alt_17, _unvisited_alt_33, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_nnz_count_37, ) = kernel_e337b90f69f3492d94ea003e7449f198(unvisited, frontier, __frontier_6_alt_81, _G_stored_108, _G_stored_123, _G_stored_138, _G_stored_93, _frontier_6, _frontier_alt_17, _unvisited_alt_33, G, H, W, bc_update, d, nS0, paths, upd, _unvisited_nnz_count_37, _unvisited_nnz_delta_2352, finch_size(unvisited, 0), finch_size(unvisited, 1))
                    _unvisited_nnz_delta_2352 = glam_release!(_unvisited_nnz_delta_2352, glam_args)
                    _unvisited_use_dense_59 = glam_release!(_unvisited_use_dense_59, glam_args)
                    _unvisited_stored_65 = glam_nnz(unvisited, _unvisited_nnz_count_37, 0)
                    _unvisited_stored_66 = glam_nnz(unvisited, _unvisited_nnz_count_37, 1)
                    _unvisited_size_67 = glam_size(unvisited, 0)
                    _unvisited_size_68 = glam_size(unvisited, 1)
                    _unvisited_use_dense_59 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _unvisited_to_sparse_69 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__frontier_6_alt_81, _G_stored_108, _G_stored_123, _G_stored_138, _G_stored_93, _frontier_6, _frontier_alt_17, _unvisited_alt_33, _unvisited_to_sparse_69, _unvisited_use_dense_59, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_559f132c2015417e9a1806e7fb3f3f9a(_unvisited_stored_65, _unvisited_stored_66, _unvisited_size_67, _unvisited_size_68, __frontier_6_alt_81, _G_stored_108, _G_stored_123, _G_stored_138, _G_stored_93, _frontier_6, _frontier_alt_17, _unvisited_alt_33, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_use_dense_59, _unvisited_to_sparse_69)
                    _unvisited_size_67 = glam_release!(_unvisited_size_67, glam_args)
                    _unvisited_size_68 = glam_release!(_unvisited_size_68, glam_args)
                    _unvisited_stored_65 = glam_release!(_unvisited_stored_65, glam_args)
                    _unvisited_stored_66 = glam_release!(_unvisited_stored_66, glam_args)
                    if _unvisited_to_sparse_69[]
                        _unvisited_to_sparse_69 = glam_release!(_unvisited_to_sparse_69, glam_args)
                        _unvisited_alt_33 = glam_release!(_unvisited_alt_33, glam_args)
                        _unvisited_alt_33 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(unvisited, 0), finch_size(unvisited, 1), ))
                        (__frontier_6_alt_81, _G_stored_108, _G_stored_123, _G_stored_138, _G_stored_93, _frontier_6, _frontier_alt_17, _unvisited_alt_33, _unvisited_use_dense_59, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_ddcfb84b8ea84706899dd9c1bc93885d(unvisited, __frontier_6_alt_81, _G_stored_108, _G_stored_123, _G_stored_138, _G_stored_93, _frontier_6, _frontier_alt_17, _unvisited_use_dense_59, G, H, W, bc_update, d, frontier, nS0, paths, upd, _unvisited_alt_33, finch_size(unvisited, 0), finch_size(unvisited, 1))
                    else
                        _unvisited_to_sparse_69 = glam_release!(_unvisited_to_sparse_69, glam_args)
                    end
                else
                    _unvisited_alt_33 = glam_release!(_unvisited_alt_33, glam_args)
                    _unvisited_alt_33 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(unvisited, 0), finch_size(unvisited, 1), ))
                    (__frontier_6_alt_81, _G_stored_108, _G_stored_123, _G_stored_138, _G_stored_93, _frontier_6, _frontier_alt_17, _unvisited_alt_33, _unvisited_use_dense_59, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_cb76f57dca954788b44f9e2035a032b1(unvisited, frontier, __frontier_6_alt_81, _G_stored_108, _G_stored_123, _G_stored_138, _G_stored_93, _frontier_6, _frontier_alt_17, _unvisited_use_dense_59, G, H, W, bc_update, d, nS0, paths, upd, _unvisited_alt_33, finch_size(unvisited, 0), finch_size(unvisited, 1))
                end
            else
                _unvisited_in_dense_36 = glam_release!(_unvisited_in_dense_36, glam_args)
                _unvisited_size_70 = glam_size(unvisited, 0)
                _unvisited_size_71 = glam_size(unvisited, 1)
                __unvisited_alt_33_stored_72 = glam_dimension_size(_unvisited_alt_33, 0)
                __unvisited_alt_33_stored_73 = glam_dimension_size(_unvisited_alt_33, 1)
                _unvisited_est_74 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _unvisited_use_dense_59 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_6_alt_81, _G_stored_108, _G_stored_123, _G_stored_138, _G_stored_93, _frontier_6, _frontier_alt_17, _unvisited_alt_33, _unvisited_use_dense_59, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_f8a76c64c3164d99b298e82b2887d8c3(__unvisited_alt_33_stored_72, __unvisited_alt_33_stored_73, _unvisited_size_70, _unvisited_size_71, __frontier_6_alt_81, _G_stored_108, _G_stored_123, _G_stored_138, _G_stored_93, _frontier_6, _frontier_alt_17, _unvisited_alt_33, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_est_74, _unvisited_use_dense_59)
                __unvisited_alt_33_stored_72 = glam_release!(__unvisited_alt_33_stored_72, glam_args)
                __unvisited_alt_33_stored_73 = glam_release!(__unvisited_alt_33_stored_73, glam_args)
                _unvisited_est_74 = glam_release!(_unvisited_est_74, glam_args)
                _unvisited_size_70 = glam_release!(_unvisited_size_70, glam_args)
                _unvisited_size_71 = glam_release!(_unvisited_size_71, glam_args)
                if _unvisited_use_dense_59[]
                    _unvisited_nnz_count_37 = glam_release!(_unvisited_nnz_count_37, glam_args)
                    unvisited = glam_release!(unvisited, glam_args)
                    unvisited = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_unvisited_alt_33, 0), finch_size(_unvisited_alt_33, 1), ))
                    _unvisited_nnz_count_37 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__frontier_6_alt_81, _G_stored_108, _G_stored_123, _G_stored_138, _G_stored_93, _frontier_6, _frontier_alt_17, _unvisited_alt_33, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_nnz_count_37, ) = kernel_5ff057ee30824e5bac100467904ea9ec(_unvisited_alt_33, frontier, __frontier_6_alt_81, _G_stored_108, _G_stored_123, _G_stored_138, _G_stored_93, _frontier_6, _frontier_alt_17, G, H, W, bc_update, d, nS0, paths, upd, unvisited, _unvisited_nnz_count_37, finch_size(_unvisited_alt_33, 0), finch_size(_unvisited_alt_33, 1))
                    _unvisited_use_dense_59 = glam_release!(_unvisited_use_dense_59, glam_args)
                    _unvisited_stored_75 = glam_nnz(unvisited, _unvisited_nnz_count_37, 0)
                    _unvisited_stored_76 = glam_nnz(unvisited, _unvisited_nnz_count_37, 1)
                    _unvisited_size_77 = glam_size(unvisited, 0)
                    _unvisited_size_78 = glam_size(unvisited, 1)
                    _unvisited_use_dense_59 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _unvisited_to_sparse_79 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__frontier_6_alt_81, _G_stored_108, _G_stored_123, _G_stored_138, _G_stored_93, _frontier_6, _frontier_alt_17, _unvisited_alt_33, _unvisited_to_sparse_79, _unvisited_use_dense_59, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_559f132c2015417e9a1806e7fb3f3f9a(_unvisited_stored_75, _unvisited_stored_76, _unvisited_size_77, _unvisited_size_78, __frontier_6_alt_81, _G_stored_108, _G_stored_123, _G_stored_138, _G_stored_93, _frontier_6, _frontier_alt_17, _unvisited_alt_33, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_use_dense_59, _unvisited_to_sparse_79)
                    _unvisited_size_77 = glam_release!(_unvisited_size_77, glam_args)
                    _unvisited_size_78 = glam_release!(_unvisited_size_78, glam_args)
                    _unvisited_stored_75 = glam_release!(_unvisited_stored_75, glam_args)
                    _unvisited_stored_76 = glam_release!(_unvisited_stored_76, glam_args)
                    if _unvisited_to_sparse_79[]
                        _unvisited_to_sparse_79 = glam_release!(_unvisited_to_sparse_79, glam_args)
                        _unvisited_alt_33 = glam_release!(_unvisited_alt_33, glam_args)
                        _unvisited_alt_33 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(unvisited, 0), finch_size(unvisited, 1), ))
                        (__frontier_6_alt_81, _G_stored_108, _G_stored_123, _G_stored_138, _G_stored_93, _frontier_6, _frontier_alt_17, _unvisited_alt_33, _unvisited_use_dense_59, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_ddcfb84b8ea84706899dd9c1bc93885d(unvisited, __frontier_6_alt_81, _G_stored_108, _G_stored_123, _G_stored_138, _G_stored_93, _frontier_6, _frontier_alt_17, _unvisited_use_dense_59, G, H, W, bc_update, d, frontier, nS0, paths, upd, _unvisited_alt_33, finch_size(unvisited, 0), finch_size(unvisited, 1))
                    else
                        _unvisited_to_sparse_79 = glam_release!(_unvisited_to_sparse_79, glam_args)
                    end
                else
                    (__frontier_6_alt_81, _G_stored_108, _G_stored_123, _G_stored_138, _G_stored_93, _frontier_6, _frontier_alt_17, _unvisited_alt_33, _unvisited_use_dense_59, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_f51aaa38b40a4c3e89964d0aff649cc1(_unvisited_alt_33, frontier, __frontier_6_alt_81, _G_stored_108, _G_stored_123, _G_stored_138, _G_stored_93, _frontier_6, _frontier_alt_17, _unvisited_use_dense_59, G, H, W, bc_update, d, nS0, paths, unvisited, upd, finch_size(_unvisited_alt_33, 0), finch_size(_unvisited_alt_33, 1))
                end
            end
            _unvisited_in_dense_36 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__frontier_6_alt_81, _G_stored_108, _G_stored_123, _G_stored_138, _G_stored_93, _frontier_6, _frontier_alt_17, _unvisited_alt_33, _unvisited_in_dense_36, _unvisited_use_dense_59, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_d8506a4adaca45468cbb00da9cc40bac(_unvisited_use_dense_59, __frontier_6_alt_81, _G_stored_108, _G_stored_123, _G_stored_138, _G_stored_93, _frontier_6, _frontier_alt_17, _unvisited_alt_33, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_in_dense_36)
            if _unvisited_use_dense_59[]
                _unvisited_use_dense_59 = glam_release!(_unvisited_use_dense_59, glam_args)
                ___frontier_6_alt_81_size_117 = glam_size(__frontier_6_alt_81, 0)
                ___frontier_6_alt_81_size_118 = glam_size(__frontier_6_alt_81, 1)
                _frontier_stored_119 = glam_dimension_size(frontier, 0)
                _unvisited_stored_120 = glam_nnz(unvisited, _unvisited_nnz_count_37, 0)
                _frontier_stored_121 = glam_dimension_size(frontier, 1)
                _G_size_122 = glam_size(G, 0)
                _unvisited_stored_124 = glam_nnz(unvisited, _unvisited_nnz_count_37, 1)
                __frontier_6_est_125 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                __frontier_6_use_dense_116 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_6_alt_81, __frontier_6_use_dense_116, _G_stored_108, _G_stored_123, _G_stored_138, _G_stored_93, _frontier_6, _frontier_alt_17, _unvisited_alt_33, _unvisited_in_dense_36, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_d9abb72fae284f149021757b9f550b2e(_frontier_stored_119, _unvisited_stored_120, _frontier_stored_121, _G_size_122, _G_stored_123, _unvisited_stored_124, ___frontier_6_alt_81_size_117, ___frontier_6_alt_81_size_118, __frontier_6_alt_81, _G_stored_108, _G_stored_138, _G_stored_93, _frontier_6, _frontier_alt_17, _unvisited_alt_33, _unvisited_in_dense_36, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_6_est_125, __frontier_6_use_dense_116)
                ___frontier_6_alt_81_size_117 = glam_release!(___frontier_6_alt_81_size_117, glam_args)
                ___frontier_6_alt_81_size_118 = glam_release!(___frontier_6_alt_81_size_118, glam_args)
                __frontier_6_est_125 = glam_release!(__frontier_6_est_125, glam_args)
                _G_size_122 = glam_release!(_G_size_122, glam_args)
                _frontier_stored_119 = glam_release!(_frontier_stored_119, glam_args)
                _frontier_stored_121 = glam_release!(_frontier_stored_121, glam_args)
                _unvisited_stored_120 = glam_release!(_unvisited_stored_120, glam_args)
                _unvisited_stored_124 = glam_release!(_unvisited_stored_124, glam_args)
                if __frontier_6_use_dense_116[]
                    ___frontier_6_alt_81_nnz_count_85 = glam_release!(___frontier_6_alt_81_nnz_count_85, glam_args)
                    __frontier_6_alt_81 = glam_release!(__frontier_6_alt_81, glam_args)
                    __frontier_6_alt_81 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(frontier, 0), finch_size(G, 1), ))
                    ___frontier_6_alt_81_nnz_count_85 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__frontier_6_alt_81, _G_stored_108, _G_stored_123, _G_stored_138, _G_stored_93, _frontier_6, _frontier_alt_17, _unvisited_alt_33, _unvisited_in_dense_36, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ___frontier_6_alt_81_nnz_count_85, ) = kernel_f9614bccb466491bb08a5b4934b3ce0d(frontier, G, unvisited, _G_stored_108, _G_stored_123, _G_stored_138, _G_stored_93, _frontier_6, _frontier_alt_17, _unvisited_alt_33, _unvisited_in_dense_36, H, W, bc_update, d, nS0, paths, upd, __frontier_6_alt_81, ___frontier_6_alt_81_nnz_count_85, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(G, 1))
                    __frontier_6_use_dense_116 = glam_release!(__frontier_6_use_dense_116, glam_args)
                    ___frontier_6_alt_81_stored_126 = glam_nnz(__frontier_6_alt_81, ___frontier_6_alt_81_nnz_count_85, 0)
                    ___frontier_6_alt_81_stored_127 = glam_nnz(__frontier_6_alt_81, ___frontier_6_alt_81_nnz_count_85, 1)
                    ___frontier_6_alt_81_size_128 = glam_size(__frontier_6_alt_81, 0)
                    ___frontier_6_alt_81_size_129 = glam_size(__frontier_6_alt_81, 1)
                    __frontier_6_use_dense_116 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __frontier_6_to_sparse_130 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__frontier_6_alt_81, __frontier_6_to_sparse_130, __frontier_6_use_dense_116, _G_stored_108, _G_stored_123, _G_stored_138, _G_stored_93, _frontier_6, _frontier_alt_17, _unvisited_alt_33, _unvisited_in_dense_36, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_972b5c1242ed4730b4cb9dc2bea279b9(___frontier_6_alt_81_stored_126, ___frontier_6_alt_81_stored_127, ___frontier_6_alt_81_size_128, ___frontier_6_alt_81_size_129, __frontier_6_alt_81, _G_stored_108, _G_stored_123, _G_stored_138, _G_stored_93, _frontier_6, _frontier_alt_17, _unvisited_alt_33, _unvisited_in_dense_36, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_6_use_dense_116, __frontier_6_to_sparse_130)
                    ___frontier_6_alt_81_size_128 = glam_release!(___frontier_6_alt_81_size_128, glam_args)
                    ___frontier_6_alt_81_size_129 = glam_release!(___frontier_6_alt_81_size_129, glam_args)
                    ___frontier_6_alt_81_stored_126 = glam_release!(___frontier_6_alt_81_stored_126, glam_args)
                    ___frontier_6_alt_81_stored_127 = glam_release!(___frontier_6_alt_81_stored_127, glam_args)
                    if __frontier_6_to_sparse_130[]
                        __frontier_6_to_sparse_130 = glam_release!(__frontier_6_to_sparse_130, glam_args)
                        _frontier_6 = glam_release!(_frontier_6, glam_args)
                        _frontier_6 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_6_alt_81, 0), finch_size(__frontier_6_alt_81, 1), ))
                        (__frontier_6_alt_81, __frontier_6_use_dense_116, _G_stored_108, _G_stored_123, _G_stored_138, _G_stored_93, _frontier_6, _frontier_alt_17, _unvisited_alt_33, _unvisited_in_dense_36, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_1b8d5dded0d44c24b3168b73354e4581(__frontier_6_alt_81, __frontier_6_use_dense_116, _G_stored_108, _G_stored_123, _G_stored_138, _G_stored_93, _frontier_alt_17, _unvisited_alt_33, _unvisited_in_dense_36, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_6, finch_size(__frontier_6_alt_81, 0), finch_size(__frontier_6_alt_81, 1))
                    else
                        __frontier_6_to_sparse_130 = glam_release!(__frontier_6_to_sparse_130, glam_args)
                    end
                else
                    _frontier_6 = glam_release!(_frontier_6, glam_args)
                    _frontier_6 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(frontier, 0), finch_size(G, 1), ))
                    (__frontier_6_alt_81, __frontier_6_use_dense_116, _G_stored_108, _G_stored_123, _G_stored_138, _G_stored_93, _frontier_6, _frontier_alt_17, _unvisited_alt_33, _unvisited_in_dense_36, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_d4772eb2bbbd412c91d5d87dd23a2878(frontier, G, unvisited, __frontier_6_alt_81, __frontier_6_use_dense_116, _G_stored_108, _G_stored_123, _G_stored_138, _G_stored_93, _frontier_alt_17, _unvisited_alt_33, _unvisited_in_dense_36, H, W, bc_update, d, nS0, paths, upd, _frontier_6, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(G, 1))
                end
                __frontier_6_in_dense_84 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_6_alt_81, __frontier_6_in_dense_84, _G_stored_108, _G_stored_123, _G_stored_138, _G_stored_93, _frontier_6, _frontier_alt_17, _unvisited_alt_33, _unvisited_in_dense_36, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_dd1a821496ea4bb69772b183deca9a0b(__frontier_6_use_dense_116, __frontier_6_alt_81, _G_stored_108, _G_stored_123, _G_stored_138, _G_stored_93, _frontier_6, _frontier_alt_17, _unvisited_alt_33, _unvisited_in_dense_36, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_6_in_dense_84)
                __frontier_6_use_dense_116 = glam_release!(__frontier_6_use_dense_116, glam_args)
            else
                _unvisited_use_dense_59 = glam_release!(_unvisited_use_dense_59, glam_args)
                ___frontier_6_alt_81_size_132 = glam_size(__frontier_6_alt_81, 0)
                ___frontier_6_alt_81_size_133 = glam_size(__frontier_6_alt_81, 1)
                _frontier_stored_134 = glam_dimension_size(frontier, 0)
                __unvisited_alt_33_size_135 = glam_size(_unvisited_alt_33, 0)
                _frontier_stored_136 = glam_dimension_size(frontier, 1)
                _G_size_137 = glam_size(G, 0)
                __unvisited_alt_33_stored_139 = glam_dimension_size(_unvisited_alt_33, 1)
                __frontier_6_est_140 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                __frontier_6_use_dense_131 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_6_alt_81, __frontier_6_use_dense_131, _G_stored_108, _G_stored_123, _G_stored_138, _G_stored_93, _frontier_6, _frontier_alt_17, _unvisited_alt_33, _unvisited_in_dense_36, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_9d4f0f3d2dca479090fc867cf9561c6d(_frontier_stored_134, __unvisited_alt_33_size_135, _frontier_stored_136, _G_size_137, _G_stored_138, __unvisited_alt_33_stored_139, ___frontier_6_alt_81_size_132, ___frontier_6_alt_81_size_133, __frontier_6_alt_81, _G_stored_108, _G_stored_123, _G_stored_93, _frontier_6, _frontier_alt_17, _unvisited_alt_33, _unvisited_in_dense_36, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_6_est_140, __frontier_6_use_dense_131)
                ___frontier_6_alt_81_size_132 = glam_release!(___frontier_6_alt_81_size_132, glam_args)
                ___frontier_6_alt_81_size_133 = glam_release!(___frontier_6_alt_81_size_133, glam_args)
                __frontier_6_est_140 = glam_release!(__frontier_6_est_140, glam_args)
                __unvisited_alt_33_size_135 = glam_release!(__unvisited_alt_33_size_135, glam_args)
                __unvisited_alt_33_stored_139 = glam_release!(__unvisited_alt_33_stored_139, glam_args)
                _G_size_137 = glam_release!(_G_size_137, glam_args)
                _frontier_stored_134 = glam_release!(_frontier_stored_134, glam_args)
                _frontier_stored_136 = glam_release!(_frontier_stored_136, glam_args)
                if __frontier_6_use_dense_131[]
                    ___frontier_6_alt_81_nnz_count_85 = glam_release!(___frontier_6_alt_81_nnz_count_85, glam_args)
                    __frontier_6_alt_81 = glam_release!(__frontier_6_alt_81, glam_args)
                    __frontier_6_alt_81 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(frontier, 0), finch_size(G, 1), ))
                    ___frontier_6_alt_81_nnz_count_85 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__frontier_6_alt_81, _G_stored_108, _G_stored_123, _G_stored_138, _G_stored_93, _frontier_6, _frontier_alt_17, _unvisited_alt_33, _unvisited_in_dense_36, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ___frontier_6_alt_81_nnz_count_85, ) = kernel_f8b68dbf64d34be4ae3b5c99072e4f27(frontier, G, _unvisited_alt_33, _G_stored_108, _G_stored_123, _G_stored_138, _G_stored_93, _frontier_6, _frontier_alt_17, _unvisited_in_dense_36, H, W, bc_update, d, nS0, paths, unvisited, upd, __frontier_6_alt_81, ___frontier_6_alt_81_nnz_count_85, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(G, 1))
                    __frontier_6_use_dense_131 = glam_release!(__frontier_6_use_dense_131, glam_args)
                    ___frontier_6_alt_81_stored_141 = glam_nnz(__frontier_6_alt_81, ___frontier_6_alt_81_nnz_count_85, 0)
                    ___frontier_6_alt_81_stored_142 = glam_nnz(__frontier_6_alt_81, ___frontier_6_alt_81_nnz_count_85, 1)
                    ___frontier_6_alt_81_size_143 = glam_size(__frontier_6_alt_81, 0)
                    ___frontier_6_alt_81_size_144 = glam_size(__frontier_6_alt_81, 1)
                    __frontier_6_use_dense_131 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __frontier_6_to_sparse_145 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__frontier_6_alt_81, __frontier_6_to_sparse_145, __frontier_6_use_dense_131, _G_stored_108, _G_stored_123, _G_stored_138, _G_stored_93, _frontier_6, _frontier_alt_17, _unvisited_alt_33, _unvisited_in_dense_36, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_972b5c1242ed4730b4cb9dc2bea279b9(___frontier_6_alt_81_stored_141, ___frontier_6_alt_81_stored_142, ___frontier_6_alt_81_size_143, ___frontier_6_alt_81_size_144, __frontier_6_alt_81, _G_stored_108, _G_stored_123, _G_stored_138, _G_stored_93, _frontier_6, _frontier_alt_17, _unvisited_alt_33, _unvisited_in_dense_36, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_6_use_dense_131, __frontier_6_to_sparse_145)
                    ___frontier_6_alt_81_size_143 = glam_release!(___frontier_6_alt_81_size_143, glam_args)
                    ___frontier_6_alt_81_size_144 = glam_release!(___frontier_6_alt_81_size_144, glam_args)
                    ___frontier_6_alt_81_stored_141 = glam_release!(___frontier_6_alt_81_stored_141, glam_args)
                    ___frontier_6_alt_81_stored_142 = glam_release!(___frontier_6_alt_81_stored_142, glam_args)
                    if __frontier_6_to_sparse_145[]
                        __frontier_6_to_sparse_145 = glam_release!(__frontier_6_to_sparse_145, glam_args)
                        _frontier_6 = glam_release!(_frontier_6, glam_args)
                        _frontier_6 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_6_alt_81, 0), finch_size(__frontier_6_alt_81, 1), ))
                        (__frontier_6_alt_81, __frontier_6_use_dense_131, _G_stored_108, _G_stored_123, _G_stored_138, _G_stored_93, _frontier_6, _frontier_alt_17, _unvisited_alt_33, _unvisited_in_dense_36, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_1b8d5dded0d44c24b3168b73354e4581(__frontier_6_alt_81, __frontier_6_use_dense_131, _G_stored_108, _G_stored_123, _G_stored_138, _G_stored_93, _frontier_alt_17, _unvisited_alt_33, _unvisited_in_dense_36, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_6, finch_size(__frontier_6_alt_81, 0), finch_size(__frontier_6_alt_81, 1))
                    else
                        __frontier_6_to_sparse_145 = glam_release!(__frontier_6_to_sparse_145, glam_args)
                    end
                else
                    _frontier_6 = glam_release!(_frontier_6, glam_args)
                    _frontier_6 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(frontier, 0), finch_size(G, 1), ))
                    (__frontier_6_alt_81, __frontier_6_use_dense_131, _G_stored_108, _G_stored_123, _G_stored_138, _G_stored_93, _frontier_6, _frontier_alt_17, _unvisited_alt_33, _unvisited_in_dense_36, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_7004899534514a79bea998c0d42d3bd6(frontier, G, _unvisited_alt_33, __frontier_6_alt_81, __frontier_6_use_dense_131, _G_stored_108, _G_stored_123, _G_stored_138, _G_stored_93, _frontier_alt_17, _unvisited_in_dense_36, H, W, bc_update, d, nS0, paths, unvisited, upd, _frontier_6, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(G, 1))
                end
                __frontier_6_in_dense_84 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_6_alt_81, __frontier_6_in_dense_84, _G_stored_108, _G_stored_123, _G_stored_138, _G_stored_93, _frontier_6, _frontier_alt_17, _unvisited_alt_33, _unvisited_in_dense_36, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_dd1a821496ea4bb69772b183deca9a0b(__frontier_6_use_dense_131, __frontier_6_alt_81, _G_stored_108, _G_stored_123, _G_stored_138, _G_stored_93, _frontier_6, _frontier_alt_17, _unvisited_alt_33, _unvisited_in_dense_36, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_6_in_dense_84)
                __frontier_6_use_dense_131 = glam_release!(__frontier_6_use_dense_131, glam_args)
            end
        end
        __frontier_alt_17_size_23 = glam_size(_frontier_alt_17, 0)
        __frontier_alt_17_size_24 = glam_size(_frontier_alt_17, 1)
        if __frontier_6_in_dense_84[]
            __frontier_6_stored_25 = glam_nnz(__frontier_6_alt_81, ___frontier_6_alt_81_nnz_count_85, 0)
            __frontier_6_stored_26 = glam_nnz(__frontier_6_alt_81, ___frontier_6_alt_81_nnz_count_85, 1)
            _frontier_est_27 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _frontier_use_dense_22 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__frontier_6_alt_81, __frontier_6_in_dense_84, _G_stored_108, _G_stored_123, _G_stored_138, _G_stored_93, _frontier_6, _frontier_alt_17, _frontier_use_dense_22, _unvisited_alt_33, _unvisited_in_dense_36, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_3e95eaad3d284b1a8496d23dca8163ec(__frontier_6_stored_25, __frontier_6_stored_26, __frontier_alt_17_size_23, __frontier_alt_17_size_24, __frontier_6_alt_81, __frontier_6_in_dense_84, _G_stored_108, _G_stored_123, _G_stored_138, _G_stored_93, _frontier_6, _frontier_alt_17, _unvisited_alt_33, _unvisited_in_dense_36, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_est_27, _frontier_use_dense_22)
            __frontier_6_stored_25 = glam_release!(__frontier_6_stored_25, glam_args)
            __frontier_6_stored_26 = glam_release!(__frontier_6_stored_26, glam_args)
            __frontier_alt_17_size_23 = glam_release!(__frontier_alt_17_size_23, glam_args)
            __frontier_alt_17_size_24 = glam_release!(__frontier_alt_17_size_24, glam_args)
            _frontier_est_27 = glam_release!(_frontier_est_27, glam_args)
            if _frontier_use_dense_22[]
                _frontier_alt_17 = glam_release!(_frontier_alt_17, glam_args)
                _frontier_alt_17 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__frontier_6_alt_81, 0), finch_size(__frontier_6_alt_81, 1), ))
                __frontier_alt_17_nnz_count_21 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__frontier_6_alt_81, __frontier_6_in_dense_84, _G_stored_108, _G_stored_123, _G_stored_138, _G_stored_93, _frontier_6, _frontier_alt_17, _unvisited_alt_33, _unvisited_in_dense_36, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_alt_17_nnz_count_21, ) = kernel_277b90e88ac14d1cb7dd7069cc89885d(__frontier_6_alt_81, __frontier_6_in_dense_84, _G_stored_108, _G_stored_123, _G_stored_138, _G_stored_93, _frontier_6, _unvisited_alt_33, _unvisited_in_dense_36, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_alt_17, __frontier_alt_17_nnz_count_21, finch_size(__frontier_6_alt_81, 0), finch_size(__frontier_6_alt_81, 1))
                _frontier_use_dense_22 = glam_release!(_frontier_use_dense_22, glam_args)
                __frontier_alt_17_stored_28 = glam_nnz(_frontier_alt_17, __frontier_alt_17_nnz_count_21, 0)
                __frontier_alt_17_stored_29 = glam_nnz(_frontier_alt_17, __frontier_alt_17_nnz_count_21, 1)
                __frontier_alt_17_nnz_count_21 = glam_release!(__frontier_alt_17_nnz_count_21, glam_args)
                __frontier_alt_17_size_30 = glam_size(_frontier_alt_17, 0)
                __frontier_alt_17_size_31 = glam_size(_frontier_alt_17, 1)
                _frontier_use_dense_22 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _frontier_to_sparse_32 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_6_alt_81, __frontier_6_in_dense_84, _G_stored_108, _G_stored_123, _G_stored_138, _G_stored_93, _frontier_6, _frontier_alt_17, _frontier_to_sparse_32, _frontier_use_dense_22, _unvisited_alt_33, _unvisited_in_dense_36, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_4acd532de7d146e291e0d755dd0b8ab1(__frontier_alt_17_stored_28, __frontier_alt_17_stored_29, __frontier_alt_17_size_30, __frontier_alt_17_size_31, __frontier_6_alt_81, __frontier_6_in_dense_84, _G_stored_108, _G_stored_123, _G_stored_138, _G_stored_93, _frontier_6, _frontier_alt_17, _unvisited_alt_33, _unvisited_in_dense_36, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_use_dense_22, _frontier_to_sparse_32)
                __frontier_alt_17_size_30 = glam_release!(__frontier_alt_17_size_30, glam_args)
                __frontier_alt_17_size_31 = glam_release!(__frontier_alt_17_size_31, glam_args)
                __frontier_alt_17_stored_28 = glam_release!(__frontier_alt_17_stored_28, glam_args)
                __frontier_alt_17_stored_29 = glam_release!(__frontier_alt_17_stored_29, glam_args)
                if _frontier_to_sparse_32[]
                    _frontier_to_sparse_32 = glam_release!(_frontier_to_sparse_32, glam_args)
                    frontier = glam_release!(frontier, glam_args)
                    frontier = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_6_alt_81, 0), finch_size(__frontier_6_alt_81, 1), ))
                    (__frontier_6_alt_81, __frontier_6_in_dense_84, _G_stored_108, _G_stored_123, _G_stored_138, _G_stored_93, _frontier_6, _frontier_alt_17, _frontier_use_dense_22, _unvisited_alt_33, _unvisited_in_dense_36, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_ad37394eab9c42c8ba75a90da1c51a54(__frontier_6_alt_81, __frontier_6_in_dense_84, _G_stored_108, _G_stored_123, _G_stored_138, _G_stored_93, _frontier_6, _frontier_alt_17, _frontier_use_dense_22, _unvisited_alt_33, _unvisited_in_dense_36, G, H, W, bc_update, d, nS0, paths, unvisited, upd, frontier, finch_size(__frontier_6_alt_81, 0), finch_size(__frontier_6_alt_81, 1))
                else
                    _frontier_to_sparse_32 = glam_release!(_frontier_to_sparse_32, glam_args)
                end
            else
                frontier = glam_release!(frontier, glam_args)
                frontier = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_6_alt_81, 0), finch_size(__frontier_6_alt_81, 1), ))
                (__frontier_6_alt_81, __frontier_6_in_dense_84, _G_stored_108, _G_stored_123, _G_stored_138, _G_stored_93, _frontier_6, _frontier_alt_17, _frontier_use_dense_22, _unvisited_alt_33, _unvisited_in_dense_36, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_ad37394eab9c42c8ba75a90da1c51a54(__frontier_6_alt_81, __frontier_6_in_dense_84, _G_stored_108, _G_stored_123, _G_stored_138, _G_stored_93, _frontier_6, _frontier_alt_17, _frontier_use_dense_22, _unvisited_alt_33, _unvisited_in_dense_36, G, H, W, bc_update, d, nS0, paths, unvisited, upd, frontier, finch_size(__frontier_6_alt_81, 0), finch_size(__frontier_6_alt_81, 1))
            end
        else
            __frontier_6_stored_25 = glam_dimension_size(_frontier_6, 0)
            __frontier_6_stored_26 = glam_dimension_size(_frontier_6, 1)
            _frontier_est_27 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _frontier_use_dense_22 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__frontier_6_alt_81, __frontier_6_in_dense_84, _G_stored_108, _G_stored_123, _G_stored_138, _G_stored_93, _frontier_6, _frontier_alt_17, _frontier_use_dense_22, _unvisited_alt_33, _unvisited_in_dense_36, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_3e95eaad3d284b1a8496d23dca8163ec(__frontier_6_stored_25, __frontier_6_stored_26, __frontier_alt_17_size_23, __frontier_alt_17_size_24, __frontier_6_alt_81, __frontier_6_in_dense_84, _G_stored_108, _G_stored_123, _G_stored_138, _G_stored_93, _frontier_6, _frontier_alt_17, _unvisited_alt_33, _unvisited_in_dense_36, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_est_27, _frontier_use_dense_22)
            __frontier_6_stored_25 = glam_release!(__frontier_6_stored_25, glam_args)
            __frontier_6_stored_26 = glam_release!(__frontier_6_stored_26, glam_args)
            __frontier_alt_17_size_23 = glam_release!(__frontier_alt_17_size_23, glam_args)
            __frontier_alt_17_size_24 = glam_release!(__frontier_alt_17_size_24, glam_args)
            _frontier_est_27 = glam_release!(_frontier_est_27, glam_args)
            if _frontier_use_dense_22[]
                _frontier_alt_17 = glam_release!(_frontier_alt_17, glam_args)
                _frontier_alt_17 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_frontier_6, 0), finch_size(_frontier_6, 1), ))
                __frontier_alt_17_nnz_count_21 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__frontier_6_alt_81, __frontier_6_in_dense_84, _G_stored_108, _G_stored_123, _G_stored_138, _G_stored_93, _frontier_6, _frontier_alt_17, _unvisited_alt_33, _unvisited_in_dense_36, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_alt_17_nnz_count_21, ) = kernel_a9bd4628bd5b432598a8f76eb6834361(_frontier_6, __frontier_6_alt_81, __frontier_6_in_dense_84, _G_stored_108, _G_stored_123, _G_stored_138, _G_stored_93, _unvisited_alt_33, _unvisited_in_dense_36, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_alt_17, __frontier_alt_17_nnz_count_21, finch_size(_frontier_6, 0), finch_size(_frontier_6, 1))
                _frontier_use_dense_22 = glam_release!(_frontier_use_dense_22, glam_args)
                __frontier_alt_17_stored_28 = glam_nnz(_frontier_alt_17, __frontier_alt_17_nnz_count_21, 0)
                __frontier_alt_17_stored_29 = glam_nnz(_frontier_alt_17, __frontier_alt_17_nnz_count_21, 1)
                __frontier_alt_17_nnz_count_21 = glam_release!(__frontier_alt_17_nnz_count_21, glam_args)
                __frontier_alt_17_size_30 = glam_size(_frontier_alt_17, 0)
                __frontier_alt_17_size_31 = glam_size(_frontier_alt_17, 1)
                _frontier_use_dense_22 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _frontier_to_sparse_32 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_6_alt_81, __frontier_6_in_dense_84, _G_stored_108, _G_stored_123, _G_stored_138, _G_stored_93, _frontier_6, _frontier_alt_17, _frontier_to_sparse_32, _frontier_use_dense_22, _unvisited_alt_33, _unvisited_in_dense_36, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_4acd532de7d146e291e0d755dd0b8ab1(__frontier_alt_17_stored_28, __frontier_alt_17_stored_29, __frontier_alt_17_size_30, __frontier_alt_17_size_31, __frontier_6_alt_81, __frontier_6_in_dense_84, _G_stored_108, _G_stored_123, _G_stored_138, _G_stored_93, _frontier_6, _frontier_alt_17, _unvisited_alt_33, _unvisited_in_dense_36, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_use_dense_22, _frontier_to_sparse_32)
                __frontier_alt_17_size_30 = glam_release!(__frontier_alt_17_size_30, glam_args)
                __frontier_alt_17_size_31 = glam_release!(__frontier_alt_17_size_31, glam_args)
                __frontier_alt_17_stored_28 = glam_release!(__frontier_alt_17_stored_28, glam_args)
                __frontier_alt_17_stored_29 = glam_release!(__frontier_alt_17_stored_29, glam_args)
                if _frontier_to_sparse_32[]
                    _frontier_to_sparse_32 = glam_release!(_frontier_to_sparse_32, glam_args)
                    frontier = glam_release!(frontier, glam_args)
                    frontier = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_frontier_alt_17, 0), finch_size(_frontier_alt_17, 1), ))
                    (__frontier_6_alt_81, __frontier_6_in_dense_84, _G_stored_108, _G_stored_123, _G_stored_138, _G_stored_93, _frontier_6, _frontier_alt_17, _frontier_use_dense_22, _unvisited_alt_33, _unvisited_in_dense_36, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_28f0f2d077ba42db94a30cb48f700e7b(_frontier_alt_17, __frontier_6_alt_81, __frontier_6_in_dense_84, _G_stored_108, _G_stored_123, _G_stored_138, _G_stored_93, _frontier_6, _frontier_use_dense_22, _unvisited_alt_33, _unvisited_in_dense_36, G, H, W, bc_update, d, nS0, paths, unvisited, upd, frontier, finch_size(_frontier_alt_17, 0), finch_size(_frontier_alt_17, 1))
                else
                    _frontier_to_sparse_32 = glam_release!(_frontier_to_sparse_32, glam_args)
                end
            else
                frontier = glam_release!(frontier, glam_args)
                frontier = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_frontier_6, 0), finch_size(_frontier_6, 1), ))
                (__frontier_6_alt_81, __frontier_6_in_dense_84, _G_stored_108, _G_stored_123, _G_stored_138, _G_stored_93, _frontier_6, _frontier_alt_17, _frontier_use_dense_22, _unvisited_alt_33, _unvisited_in_dense_36, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_09cb69903b6a4c14b6d3372df2d4e90e(_frontier_6, __frontier_6_alt_81, __frontier_6_in_dense_84, _G_stored_108, _G_stored_123, _G_stored_138, _G_stored_93, _frontier_alt_17, _frontier_use_dense_22, _unvisited_alt_33, _unvisited_in_dense_36, G, H, W, bc_update, d, nS0, paths, unvisited, upd, frontier, finch_size(_frontier_6, 0), finch_size(_frontier_6, 1))
            end
        end
        _frontier_in_dense_20 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (__frontier_6_alt_81, __frontier_6_in_dense_84, _G_stored_108, _G_stored_123, _G_stored_138, _G_stored_93, _frontier_6, _frontier_alt_17, _frontier_in_dense_20, _frontier_use_dense_22, _unvisited_alt_33, _unvisited_in_dense_36, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_5208e60c384840b086fb5f9f88265d35(_frontier_use_dense_22, __frontier_6_alt_81, __frontier_6_in_dense_84, _G_stored_108, _G_stored_123, _G_stored_138, _G_stored_93, _frontier_6, _frontier_alt_17, _unvisited_alt_33, _unvisited_in_dense_36, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_in_dense_20)
        if _frontier_use_dense_22[]
            _frontier_use_dense_22 = glam_release!(_frontier_use_dense_22, glam_args)
            nonempty = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__frontier_6_alt_81, __frontier_6_in_dense_84, _G_stored_108, _G_stored_123, _G_stored_138, _G_stored_93, _frontier_6, _frontier_alt_17, _frontier_in_dense_20, _unvisited_alt_33, _unvisited_in_dense_36, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, ) = kernel_74702585293745d4aace021f3f86c57f(_frontier_alt_17, __frontier_6_alt_81, __frontier_6_in_dense_84, _G_stored_108, _G_stored_123, _G_stored_138, _G_stored_93, _frontier_6, _frontier_in_dense_20, _unvisited_alt_33, _unvisited_in_dense_36, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, nonempty, finch_size(_frontier_alt_17, 0), finch_size(_frontier_alt_17, 1))
        else
            _frontier_use_dense_22 = glam_release!(_frontier_use_dense_22, glam_args)
            nonempty = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__frontier_6_alt_81, __frontier_6_in_dense_84, _G_stored_108, _G_stored_123, _G_stored_138, _G_stored_93, _frontier_6, _frontier_alt_17, _frontier_in_dense_20, _unvisited_alt_33, _unvisited_in_dense_36, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, ) = kernel_be47e619edde4b2cb88cb4db4246e6f7(frontier, __frontier_6_alt_81, __frontier_6_in_dense_84, _G_stored_108, _G_stored_123, _G_stored_138, _G_stored_93, _frontier_6, _frontier_alt_17, _frontier_in_dense_20, _unvisited_alt_33, _unvisited_in_dense_36, G, H, W, bc_update, d, nS0, paths, unvisited, upd, nonempty, finch_size(frontier, 0), finch_size(frontier, 1))
        end
    end
    nonempty = glam_release!(nonempty, glam_args)
    ___frontier_6_alt_81_nnz_count_85 = glam_release!(___frontier_6_alt_81_nnz_count_85, glam_args)
    __frontier_6_alt_81 = glam_release!(__frontier_6_alt_81, glam_args)
    _G_stored_108 = glam_release!(_G_stored_108, glam_args)
    _G_stored_123 = glam_release!(_G_stored_123, glam_args)
    _G_stored_138 = glam_release!(_G_stored_138, glam_args)
    _G_stored_93 = glam_release!(_G_stored_93, glam_args)
    _frontier_6 = glam_release!(_frontier_6, glam_args)
    _frontier_alt_17 = glam_release!(_frontier_alt_17, glam_args)
    _unvisited_alt_33 = glam_release!(_unvisited_alt_33, glam_args)
    _unvisited_nnz_count_37 = glam_release!(_unvisited_nnz_count_37, glam_args)
    frontier = glam_release!(frontier, glam_args)
    unvisited = glam_release!(unvisited, glam_args)
    if _frontier_in_dense_20[]
        _frontier_in_dense_20 = glam_release!(_frontier_in_dense_20, glam_args)
    else
        _frontier_in_dense_20 = glam_release!(_frontier_in_dense_20, glam_args)
    end
    _unvisited_in_alt_80 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (__frontier_6_in_dense_84, _unvisited_in_alt_80, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_f201f68183974becab9dcc8225b244e3(_unvisited_in_dense_36, __frontier_6_in_dense_84, G, H, W, bc_update, d, nS0, paths, upd, _unvisited_in_alt_80)
    _unvisited_in_dense_36 = glam_release!(_unvisited_in_dense_36, glam_args)
    if _unvisited_in_alt_80[]
        _unvisited_in_alt_80 = glam_release!(_unvisited_in_alt_80, glam_args)
    else
        _unvisited_in_alt_80 = glam_release!(_unvisited_in_alt_80, glam_args)
    end
    if __frontier_6_in_dense_84[]
        __frontier_6_in_dense_84 = glam_release!(__frontier_6_in_dense_84, glam_args)
    else
        __frontier_6_in_dense_84 = glam_release!(__frontier_6_in_dense_84, glam_args)
    end
    _condition_14 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (_condition_14, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_13c29860ac8e4d8e9cd84222ffe8a08d(bc_update, d, G, H, W, nS0, paths, upd, _condition_14, finch_size(bc_update, 0), finch_size(bc_update, 1))
    _init_arg_147 = glam_size(W, 0)
    _init_arg_148 = glam_size(W, 1)
    _W_alt_146 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(_init_arg_147[]) * Int(_init_arg_148[]))), Int(_init_arg_148[])), Int(_init_arg_147[])))
    _init_arg_147 = glam_release!(_init_arg_147, glam_args)
    _init_arg_148 = glam_release!(_init_arg_148, glam_args)
    __W_alt_146_nnz_count_150 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
    __W_alt_146_nnz_count_150 = glam_release!(__W_alt_146_nnz_count_150, glam_args)
    _W_in_dense_149 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (_W_alt_146, _W_in_dense_149, _condition_14, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_0a328cdc72f345389717575316881997(_W_alt_146, _condition_14, G, H, W, bc_update, d, nS0, paths, upd, _W_in_dense_149)
    _init_arg_163 = glam_size(upd, 0)
    _init_arg_164 = glam_size(upd, 1)
    _upd_alt_162 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(_init_arg_163[]) * Int(_init_arg_164[]))), Int(_init_arg_164[])), Int(_init_arg_163[])))
    _init_arg_163 = glam_release!(_init_arg_163, glam_args)
    _init_arg_164 = glam_release!(_init_arg_164, glam_args)
    __upd_alt_162_nnz_count_166 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
    __upd_alt_162_nnz_count_166 = glam_release!(__upd_alt_162_nnz_count_166, glam_args)
    _upd_in_dense_165 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (_W_alt_146, _W_in_dense_149, _condition_14, _upd_alt_162, _upd_in_dense_165, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_100e9eb1044d4f8fa69538bd1842625b(_W_alt_146, _W_in_dense_149, _condition_14, _upd_alt_162, G, H, W, bc_update, d, nS0, paths, upd, _upd_in_dense_165)
    while _condition_14[]
        _condition_14 = glam_release!(_condition_14, glam_args)
        _H_size_1 = glam_size(H, 1)
        _W_in_dense_149 = glam_release!(_W_in_dense_149, glam_args)
        _upd_in_dense_165 = glam_release!(_upd_in_dense_165, glam_args)
        _H_size_2 = glam_size(H, 2)
        _H_slice_0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, fill(Bool(false), 0)), Int(_H_size_2[]), Finch.PlusOneVector(zeros(Int64, Int(_H_size_1[]) + 1)), Finch.PlusOneVector(Int64[])), Int(_H_size_1[])))
        _init_arg_15 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        (_H_size_1, _H_size_2, _H_slice_0, _W_alt_146, _upd_alt_162, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_531abc131bd64126a8697a229bd64a42(d, _H_slice_0, H, _H_size_1, _H_size_2, _W_alt_146, _upd_alt_162, G, W, bc_update, nS0, paths, upd, _init_arg_15, finch_size(H, 1), finch_size(H, 2))
        _init_arg_15 = glam_release!(_init_arg_15, glam_args)
        __W_alt_146_size_152 = glam_size(_W_alt_146, 0)
        __W_alt_146_size_153 = glam_size(_W_alt_146, 1)
        __H_slice_0_stored_154 = glam_dimension_size(_H_slice_0, 0)
        __H_slice_0_stored_155 = glam_dimension_size(_H_slice_0, 1)
        _W_est_156 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        _W_use_dense_151 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (_H_size_1, _H_size_2, _H_slice_0, _W_alt_146, _W_use_dense_151, _upd_alt_162, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_6d2b7809a8d34efab4d67854a0c47b8b(__H_slice_0_stored_154, __H_slice_0_stored_155, __W_alt_146_size_152, __W_alt_146_size_153, _H_size_1, _H_size_2, _H_slice_0, _W_alt_146, _upd_alt_162, G, H, W, bc_update, d, nS0, paths, upd, _W_est_156, _W_use_dense_151)
        __H_slice_0_stored_154 = glam_release!(__H_slice_0_stored_154, glam_args)
        __H_slice_0_stored_155 = glam_release!(__H_slice_0_stored_155, glam_args)
        __W_alt_146_size_152 = glam_release!(__W_alt_146_size_152, glam_args)
        __W_alt_146_size_153 = glam_release!(__W_alt_146_size_153, glam_args)
        _W_est_156 = glam_release!(_W_est_156, glam_args)
        if _W_use_dense_151[]
            _W_alt_146 = glam_release!(_W_alt_146, glam_args)
            _W_alt_146 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_H_slice_0, 0), finch_size(_H_slice_0, 1), ))
            __W_alt_146_nnz_count_150 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (_H_size_1, _H_size_2, _W_alt_146, _upd_alt_162, G, H, W, bc_update, d, nS0, paths, upd, __W_alt_146_nnz_count_150, ) = kernel_852390d1a6e44752b2920ee82ffb56c7(_H_slice_0, bc_update, paths, _H_size_1, _H_size_2, _upd_alt_162, G, H, W, d, nS0, upd, _W_alt_146, __W_alt_146_nnz_count_150, finch_size(_H_slice_0, 0), finch_size(_H_slice_0, 1))
            _H_slice_0 = glam_release!(_H_slice_0, glam_args)
            _W_use_dense_151 = glam_release!(_W_use_dense_151, glam_args)
            __W_alt_146_stored_157 = glam_nnz(_W_alt_146, __W_alt_146_nnz_count_150, 0)
            __W_alt_146_stored_158 = glam_nnz(_W_alt_146, __W_alt_146_nnz_count_150, 1)
            __W_alt_146_nnz_count_150 = glam_release!(__W_alt_146_nnz_count_150, glam_args)
            __W_alt_146_size_159 = glam_size(_W_alt_146, 0)
            __W_alt_146_size_160 = glam_size(_W_alt_146, 1)
            _W_use_dense_151 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            _W_to_sparse_161 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_H_size_1, _H_size_2, _W_alt_146, _W_to_sparse_161, _W_use_dense_151, _upd_alt_162, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_27c4264ef2364290bbdad9d1cc38f540(__W_alt_146_stored_157, __W_alt_146_stored_158, __W_alt_146_size_159, __W_alt_146_size_160, _H_size_1, _H_size_2, _W_alt_146, _upd_alt_162, G, H, W, bc_update, d, nS0, paths, upd, _W_use_dense_151, _W_to_sparse_161)
            __W_alt_146_size_159 = glam_release!(__W_alt_146_size_159, glam_args)
            __W_alt_146_size_160 = glam_release!(__W_alt_146_size_160, glam_args)
            __W_alt_146_stored_157 = glam_release!(__W_alt_146_stored_157, glam_args)
            __W_alt_146_stored_158 = glam_release!(__W_alt_146_stored_158, glam_args)
            if _W_to_sparse_161[]
                _W_to_sparse_161 = glam_release!(_W_to_sparse_161, glam_args)
                W = glam_release!(W, glam_args)
                W = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_W_alt_146, 0), finch_size(_W_alt_146, 1), ))
                (_H_size_1, _H_size_2, _W_alt_146, _W_use_dense_151, _upd_alt_162, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_e233e930d44c4054982f928d69642185(_W_alt_146, _H_size_1, _H_size_2, _W_use_dense_151, _upd_alt_162, G, H, bc_update, d, nS0, paths, upd, W, finch_size(_W_alt_146, 0), finch_size(_W_alt_146, 1))
            else
                _W_to_sparse_161 = glam_release!(_W_to_sparse_161, glam_args)
            end
        else
            W = glam_release!(W, glam_args)
            W = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_H_slice_0, 0), finch_size(_H_slice_0, 1), ))
            (_H_size_1, _H_size_2, _W_alt_146, _W_use_dense_151, _upd_alt_162, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_7ce655d53f0545f0bfea4cbf539d3e06(_H_slice_0, bc_update, paths, _H_size_1, _H_size_2, _W_alt_146, _W_use_dense_151, _upd_alt_162, G, H, d, nS0, upd, W, finch_size(_H_slice_0, 0), finch_size(_H_slice_0, 1))
            _H_slice_0 = glam_release!(_H_slice_0, glam_args)
        end
        _W_in_dense_149 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (_H_size_1, _H_size_2, _W_alt_146, _W_in_dense_149, _W_use_dense_151, _upd_alt_162, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_7e1082a206f148db87fbc25d496f8de9(_W_use_dense_151, _H_size_1, _H_size_2, _W_alt_146, _upd_alt_162, G, H, W, bc_update, d, nS0, paths, upd, _W_in_dense_149)
        _H_slice_3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, fill(Bool(false), 0)), Int(_H_size_2[]), Finch.PlusOneVector(zeros(Int64, Int(_H_size_1[]) + 1)), Finch.PlusOneVector(Int64[])), Int(_H_size_1[])))
        _H_size_1 = glam_release!(_H_size_1, glam_args)
        _H_size_2 = glam_release!(_H_size_2, glam_args)
        _init_arg_16 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        (_H_slice_3, _W_alt_146, _W_in_dense_149, _W_use_dense_151, _upd_alt_162, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_e602ce10eafe40c8bba73e3b97d678d4(d, _H_slice_3, H, _W_alt_146, _W_in_dense_149, _W_use_dense_151, _upd_alt_162, G, W, bc_update, nS0, paths, upd, _init_arg_16, finch_size(H, 1), finch_size(H, 2))
        _init_arg_16 = glam_release!(_init_arg_16, glam_args)
        if _W_use_dense_151[]
            _W_use_dense_151 = glam_release!(_W_use_dense_151, glam_args)
            __upd_alt_162_size_168 = glam_size(_upd_alt_162, 0)
            __upd_alt_162_size_169 = glam_size(_upd_alt_162, 1)
            __H_slice_3_stored_170 = glam_dimension_size(_H_slice_3, 0)
            __H_slice_3_stored_171 = glam_dimension_size(_H_slice_3, 1)
            _upd_est_172 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _upd_use_dense_167 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_H_slice_3, _W_alt_146, _W_in_dense_149, _upd_alt_162, _upd_use_dense_167, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_0d232c3b1e8f4157adf9b76c18007ebc(__H_slice_3_stored_170, __H_slice_3_stored_171, __upd_alt_162_size_168, __upd_alt_162_size_169, _H_slice_3, _W_alt_146, _W_in_dense_149, _upd_alt_162, G, H, W, bc_update, d, nS0, paths, upd, _upd_est_172, _upd_use_dense_167)
            __H_slice_3_stored_170 = glam_release!(__H_slice_3_stored_170, glam_args)
            __H_slice_3_stored_171 = glam_release!(__H_slice_3_stored_171, glam_args)
            __upd_alt_162_size_168 = glam_release!(__upd_alt_162_size_168, glam_args)
            __upd_alt_162_size_169 = glam_release!(__upd_alt_162_size_169, glam_args)
            _upd_est_172 = glam_release!(_upd_est_172, glam_args)
            if _upd_use_dense_167[]
                _upd_alt_162 = glam_release!(_upd_alt_162, glam_args)
                _upd_alt_162 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_H_slice_3, 0), finch_size(_H_slice_3, 1), ))
                __upd_alt_162_nnz_count_166 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (_W_alt_146, _W_in_dense_149, _upd_alt_162, G, H, W, bc_update, d, nS0, paths, upd, __upd_alt_162_nnz_count_166, ) = kernel_5d8d111afa5e414a80d01f942a9c0fd0(_H_slice_3, G, _W_alt_146, _W_in_dense_149, H, W, bc_update, d, nS0, paths, upd, _upd_alt_162, __upd_alt_162_nnz_count_166, finch_size(_H_slice_3, 0), finch_size(_H_slice_3, 1), finch_size(G, 1))
                _H_slice_3 = glam_release!(_H_slice_3, glam_args)
                _upd_use_dense_167 = glam_release!(_upd_use_dense_167, glam_args)
                __upd_alt_162_stored_173 = glam_nnz(_upd_alt_162, __upd_alt_162_nnz_count_166, 0)
                __upd_alt_162_stored_174 = glam_nnz(_upd_alt_162, __upd_alt_162_nnz_count_166, 1)
                __upd_alt_162_nnz_count_166 = glam_release!(__upd_alt_162_nnz_count_166, glam_args)
                __upd_alt_162_size_175 = glam_size(_upd_alt_162, 0)
                __upd_alt_162_size_176 = glam_size(_upd_alt_162, 1)
                _upd_use_dense_167 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _upd_to_sparse_177 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_W_alt_146, _W_in_dense_149, _upd_alt_162, _upd_to_sparse_177, _upd_use_dense_167, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_a89523c44097430dbb439214ec137f16(__upd_alt_162_stored_173, __upd_alt_162_stored_174, __upd_alt_162_size_175, __upd_alt_162_size_176, _W_alt_146, _W_in_dense_149, _upd_alt_162, G, H, W, bc_update, d, nS0, paths, upd, _upd_use_dense_167, _upd_to_sparse_177)
                __upd_alt_162_size_175 = glam_release!(__upd_alt_162_size_175, glam_args)
                __upd_alt_162_size_176 = glam_release!(__upd_alt_162_size_176, glam_args)
                __upd_alt_162_stored_173 = glam_release!(__upd_alt_162_stored_173, glam_args)
                __upd_alt_162_stored_174 = glam_release!(__upd_alt_162_stored_174, glam_args)
                if _upd_to_sparse_177[]
                    _upd_to_sparse_177 = glam_release!(_upd_to_sparse_177, glam_args)
                    upd = glam_release!(upd, glam_args)
                    upd = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_upd_alt_162, 0), finch_size(_upd_alt_162, 1), ))
                    (_W_alt_146, _W_in_dense_149, _upd_alt_162, _upd_use_dense_167, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_1ff69c33646f4630a7680d3f86ec0d50(_upd_alt_162, _W_alt_146, _W_in_dense_149, _upd_use_dense_167, G, H, W, bc_update, d, nS0, paths, upd, finch_size(_upd_alt_162, 0), finch_size(_upd_alt_162, 1))
                else
                    _upd_to_sparse_177 = glam_release!(_upd_to_sparse_177, glam_args)
                end
            else
                upd = glam_release!(upd, glam_args)
                upd = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_H_slice_3, 0), finch_size(_H_slice_3, 1), ))
                (_W_alt_146, _W_in_dense_149, _upd_alt_162, _upd_use_dense_167, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_d9af6c03bc9d4cc2ab202c43d6ea26c5(_H_slice_3, G, _W_alt_146, _W_in_dense_149, _upd_alt_162, _upd_use_dense_167, H, W, bc_update, d, nS0, paths, upd, finch_size(_H_slice_3, 0), finch_size(_H_slice_3, 1), finch_size(G, 1))
                _H_slice_3 = glam_release!(_H_slice_3, glam_args)
            end
            _upd_in_dense_165 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_W_alt_146, _W_in_dense_149, _upd_alt_162, _upd_in_dense_165, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_ad352e6a179e4582a3d81e295265c2bc(_upd_use_dense_167, _W_alt_146, _W_in_dense_149, _upd_alt_162, G, H, W, bc_update, d, nS0, paths, upd, _upd_in_dense_165)
            _upd_use_dense_167 = glam_release!(_upd_use_dense_167, glam_args)
        else
            _W_use_dense_151 = glam_release!(_W_use_dense_151, glam_args)
            __upd_alt_162_size_179 = glam_size(_upd_alt_162, 0)
            __upd_alt_162_size_180 = glam_size(_upd_alt_162, 1)
            __H_slice_3_stored_181 = glam_dimension_size(_H_slice_3, 0)
            __H_slice_3_stored_182 = glam_dimension_size(_H_slice_3, 1)
            _upd_est_183 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _upd_use_dense_178 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_H_slice_3, _W_alt_146, _W_in_dense_149, _upd_alt_162, _upd_use_dense_178, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_0d232c3b1e8f4157adf9b76c18007ebc(__H_slice_3_stored_181, __H_slice_3_stored_182, __upd_alt_162_size_179, __upd_alt_162_size_180, _H_slice_3, _W_alt_146, _W_in_dense_149, _upd_alt_162, G, H, W, bc_update, d, nS0, paths, upd, _upd_est_183, _upd_use_dense_178)
            __H_slice_3_stored_181 = glam_release!(__H_slice_3_stored_181, glam_args)
            __H_slice_3_stored_182 = glam_release!(__H_slice_3_stored_182, glam_args)
            __upd_alt_162_size_179 = glam_release!(__upd_alt_162_size_179, glam_args)
            __upd_alt_162_size_180 = glam_release!(__upd_alt_162_size_180, glam_args)
            _upd_est_183 = glam_release!(_upd_est_183, glam_args)
            if _upd_use_dense_178[]
                _upd_alt_162 = glam_release!(_upd_alt_162, glam_args)
                _upd_alt_162 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_H_slice_3, 0), finch_size(_H_slice_3, 1), ))
                __upd_alt_162_nnz_count_166 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (_W_alt_146, _W_in_dense_149, _upd_alt_162, G, H, W, bc_update, d, nS0, paths, upd, __upd_alt_162_nnz_count_166, ) = kernel_6318f55eb5a64e99a722fde08e722991(_H_slice_3, G, W, _W_alt_146, _W_in_dense_149, H, bc_update, d, nS0, paths, upd, _upd_alt_162, __upd_alt_162_nnz_count_166, finch_size(_H_slice_3, 0), finch_size(_H_slice_3, 1), finch_size(G, 1))
                _H_slice_3 = glam_release!(_H_slice_3, glam_args)
                _upd_use_dense_178 = glam_release!(_upd_use_dense_178, glam_args)
                __upd_alt_162_stored_184 = glam_nnz(_upd_alt_162, __upd_alt_162_nnz_count_166, 0)
                __upd_alt_162_stored_185 = glam_nnz(_upd_alt_162, __upd_alt_162_nnz_count_166, 1)
                __upd_alt_162_nnz_count_166 = glam_release!(__upd_alt_162_nnz_count_166, glam_args)
                __upd_alt_162_size_186 = glam_size(_upd_alt_162, 0)
                __upd_alt_162_size_187 = glam_size(_upd_alt_162, 1)
                _upd_use_dense_178 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _upd_to_sparse_188 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_W_alt_146, _W_in_dense_149, _upd_alt_162, _upd_to_sparse_188, _upd_use_dense_178, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_a89523c44097430dbb439214ec137f16(__upd_alt_162_stored_184, __upd_alt_162_stored_185, __upd_alt_162_size_186, __upd_alt_162_size_187, _W_alt_146, _W_in_dense_149, _upd_alt_162, G, H, W, bc_update, d, nS0, paths, upd, _upd_use_dense_178, _upd_to_sparse_188)
                __upd_alt_162_size_186 = glam_release!(__upd_alt_162_size_186, glam_args)
                __upd_alt_162_size_187 = glam_release!(__upd_alt_162_size_187, glam_args)
                __upd_alt_162_stored_184 = glam_release!(__upd_alt_162_stored_184, glam_args)
                __upd_alt_162_stored_185 = glam_release!(__upd_alt_162_stored_185, glam_args)
                if _upd_to_sparse_188[]
                    _upd_to_sparse_188 = glam_release!(_upd_to_sparse_188, glam_args)
                    upd = glam_release!(upd, glam_args)
                    upd = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_upd_alt_162, 0), finch_size(_upd_alt_162, 1), ))
                    (_W_alt_146, _W_in_dense_149, _upd_alt_162, _upd_use_dense_178, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_1ff69c33646f4630a7680d3f86ec0d50(_upd_alt_162, _W_alt_146, _W_in_dense_149, _upd_use_dense_178, G, H, W, bc_update, d, nS0, paths, upd, finch_size(_upd_alt_162, 0), finch_size(_upd_alt_162, 1))
                else
                    _upd_to_sparse_188 = glam_release!(_upd_to_sparse_188, glam_args)
                end
            else
                upd = glam_release!(upd, glam_args)
                upd = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_H_slice_3, 0), finch_size(_H_slice_3, 1), ))
                (_W_alt_146, _W_in_dense_149, _upd_alt_162, _upd_use_dense_178, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_c933ba4b45da41d887aa589dfc220a68(_H_slice_3, G, W, _W_alt_146, _W_in_dense_149, _upd_alt_162, _upd_use_dense_178, H, bc_update, d, nS0, paths, upd, finch_size(_H_slice_3, 0), finch_size(_H_slice_3, 1), finch_size(G, 1))
                _H_slice_3 = glam_release!(_H_slice_3, glam_args)
            end
            _upd_in_dense_165 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_W_alt_146, _W_in_dense_149, _upd_alt_162, _upd_in_dense_165, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_ad352e6a179e4582a3d81e295265c2bc(_upd_use_dense_178, _W_alt_146, _W_in_dense_149, _upd_alt_162, G, H, W, bc_update, d, nS0, paths, upd, _upd_in_dense_165)
            _upd_use_dense_178 = glam_release!(_upd_use_dense_178, glam_args)
        end
        if _upd_in_dense_165[]
            (_W_alt_146, _W_in_dense_149, _upd_alt_162, _upd_in_dense_165, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_2bd8e08b6c034808a11957a89fa8bd3d(bc_update, _upd_alt_162, paths, _W_alt_146, _W_in_dense_149, _upd_in_dense_165, G, H, W, d, nS0, upd, finch_size(bc_update, 0), finch_size(bc_update, 1))
        else
            (_W_alt_146, _W_in_dense_149, _upd_alt_162, _upd_in_dense_165, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_2398508ec5a1437e993a6e493aad2b6b(bc_update, upd, paths, _W_alt_146, _W_in_dense_149, _upd_alt_162, _upd_in_dense_165, G, H, W, d, nS0, finch_size(bc_update, 0), finch_size(bc_update, 1))
        end
        _d_11 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        _condition_14 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        glam_release!(d, glam_args)
        (_W_alt_146, _W_in_dense_149, _condition_14, _upd_alt_162, _upd_in_dense_165, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_f52716dbca4a47a7977c1caaa5900a7e(d, _W_alt_146, _W_in_dense_149, _upd_alt_162, _upd_in_dense_165, G, H, W, bc_update, nS0, paths, upd, _d_11, _condition_14)
    end
    _condition_14 = glam_release!(_condition_14, glam_args)
    _W_alt_146 = glam_release!(_W_alt_146, glam_args)
    _upd_alt_162 = glam_release!(_upd_alt_162, glam_args)
    H = glam_release!(H, glam_args)
    W = glam_release!(W, glam_args)
    d = glam_release!(d, glam_args)
    paths = glam_release!(paths, glam_args)
    upd = glam_release!(upd, glam_args)
    if _W_in_dense_149[]
        _W_in_dense_149 = glam_release!(_W_in_dense_149, glam_args)
    else
        _W_in_dense_149 = glam_release!(_W_in_dense_149, glam_args)
    end
    if _upd_in_dense_165[]
        _upd_in_dense_165 = glam_release!(_upd_in_dense_165, glam_args)
    else
        _upd_in_dense_165 = glam_release!(_upd_in_dense_165, glam_args)
    end
    centrality = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(bc_update, 1), ))
    _centrality_9 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(bc_update, 1), ))
    glam_release!(centrality, glam_args)
    (centrality, ) = kernel_31a755fc9d12459fa1d96bea4b734725(bc_update, nS0, centrality, _centrality_9, finch_size(bc_update, 0), finch_size(bc_update, 1))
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
