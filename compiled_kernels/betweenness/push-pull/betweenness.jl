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
# arguments: S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_nnz_count#30681 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, #unvisited_nnz_count#30681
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
    Finch.@finch_kernel function kernel_14f43334745147a28c76e2696bed1144_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v17,v18)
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

function kernel_14f43334745147a28c76e2696bed1144(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v17, v18)
    glam_s_v7 = Finch.Scalar{0, Int64}(glam_scalar_value(v7))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_results = kernel_14f43334745147a28c76e2696bed1144_scalars(v0, v1, v2, v3, v4, v5, v6, glam_s_v7, v8, v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, v17, v18)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    return map(x -> x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v7 ? v7 : x, glam_results)
end

# block kernel 1
# arguments: ##G_T#30648_stored#30656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#30648 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30653 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30637 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30661 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_in_dense#30664 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30648_stored#30656, #G_T#30648, #G_stored#30653, #frontier#30637, #frontier_alt#30661, #frontier_in_dense#30664, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Scalar{0, Int64}(0)
        v12 = Finch.Scalar{false, Bool}(false)
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_8390ad473f20473d836cef3c13288b9f_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v16[] := false
        return v0,v1,v2,v3,v4,v16,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

function kernel_8390ad473f20473d836cef3c13288b9f(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{false, Bool}(glam_scalar_value(v12))
    glam_s_v16 = Finch.Scalar{false, Bool}(glam_scalar_value(v16))
    glam_results = kernel_8390ad473f20473d836cef3c13288b9f_scalars(glam_s_v0, v1, glam_s_v2, v3, v4, v5, v6, v7, v8, glam_s_v9, v10, glam_s_v11, glam_s_v12, v13, v14, v15, glam_s_v16)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v16, glam_s_v16)
    return map(x -> x === glam_s_v16 ? v16 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v9 ? v9 : x === glam_s_v2 ? v2 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 2
# arguments: ##G_T#30648_stored#30656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#30648 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30653 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30637 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30661 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_in_dense#30664 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#30677 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_dense#30680 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30648_stored#30656, #G_T#30648, #G_stored#30653, #frontier#30637, #frontier_alt#30661, #frontier_in_dense#30664, #unvisited_alt#30677, #unvisited_in_dense#30680, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v5 = Finch.Scalar{false, Bool}(false)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v11 = Finch.Scalar{0, Int64}(0)
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = Finch.Scalar{false, Bool}(false)
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_a76064f376914b3da4d75191e15a6739_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v18[] := true
        return v0,v1,v2,v3,v4,v5,v6,v18,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17
    end
end)

function kernel_a76064f376914b3da4d75191e15a6739(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{false, Bool}(glam_scalar_value(v14))
    glam_s_v18 = Finch.Scalar{false, Bool}(glam_scalar_value(v18))
    glam_results = kernel_a76064f376914b3da4d75191e15a6739_scalars(glam_s_v0, v1, glam_s_v2, v3, v4, glam_s_v5, v6, v7, v8, v9, v10, glam_s_v11, v12, glam_s_v13, glam_s_v14, v15, v16, v17, glam_s_v18)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v18, glam_s_v18)
    return map(x -> x === glam_s_v18 ? v18 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v11 ? v11 : x === glam_s_v5 ? v5 : x === glam_s_v2 ? v2 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 3
# arguments: ##G_T#30648_stored#30656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30637_alt#30725 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30648 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30653 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30637 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30661 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_in_dense#30664 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#30677 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30680 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30637_in_dense#30728 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30648_stored#30656, ##frontier#30637_alt#30725, ##frontier#30637_in_dense#30728, #G_T#30648, #G_stored#30653, #frontier#30637, #frontier_alt#30661, #frontier_in_dense#30664, #unvisited_alt#30677, #unvisited_in_dense#30680, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v6 = Finch.Scalar{false, Bool}(false)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Scalar{false, Bool}(false)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Scalar{0, Int64}(0)
        v16 = Finch.Scalar{false, Bool}(false)
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v20 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_ef3d76fc2a7f407eab6216c5dbff54fb_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v20[] := false
        return v0,v1,v20,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19
    end
end)

function kernel_ef3d76fc2a7f407eab6216c5dbff54fb(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v8 = Finch.Scalar{false, Bool}(glam_scalar_value(v8))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_s_v15 = Finch.Scalar{0, Int64}(glam_scalar_value(v15))
    glam_s_v16 = Finch.Scalar{false, Bool}(glam_scalar_value(v16))
    glam_s_v20 = Finch.Scalar{false, Bool}(glam_scalar_value(v20))
    glam_results = kernel_ef3d76fc2a7f407eab6216c5dbff54fb_scalars(glam_s_v0, v1, v2, glam_s_v3, v4, v5, glam_s_v6, v7, glam_s_v8, v9, v10, v11, v12, glam_s_v13, v14, glam_s_v15, glam_s_v16, v17, v18, v19, glam_s_v20)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v16, glam_s_v16)
    glam_scalar_store!(v20, glam_s_v20)
    return map(x -> x === glam_s_v20 ? v20 : x === glam_s_v16 ? v16 : x === glam_s_v15 ? v15 : x === glam_s_v13 ? v13 : x === glam_s_v8 ? v8 : x === glam_s_v6 ? v6 : x === glam_s_v3 ? v3 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 4
# arguments: d :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#30648_stored#30656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30753 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30783 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30844 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30637_alt#30725 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30648 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30653 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30737 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30767 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30828 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30637 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30661 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_in_dense#30664 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#30677 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30680 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#30648_stored#30656, ##G_T#30648_stored#30753, ##G_T#30648_stored#30783, ##G_T#30648_stored#30813, ##G_T#30648_stored#30844, ##frontier#30637_alt#30725, #G_T#30648, #G_stored#30653, #G_stored#30737, #G_stored#30767, #G_stored#30797, #G_stored#30828, #frontier#30637, #frontier_alt#30661, #frontier_in_dense#30664, #unvisited_alt#30677, #unvisited_in_dense#30680, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Scalar{0, Int64}(0)
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v15 = Finch.Scalar{false, Bool}(false)
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Scalar{false, Bool}(false)
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v23 = Finch.Scalar{0, Int64}(0)
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
    Finch.@finch_kernel function kernel_2c6aa71e3a30436eaf274ed749b3ecb8_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26)
        v0[] += 1
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v0,v22,v23,v24,v25,v26
    end
end)

function kernel_2c6aa71e3a30436eaf274ed749b3ecb8(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26)
    glam_s_v0 = Finch.Scalar{0, Int64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v15 = Finch.Scalar{false, Bool}(glam_scalar_value(v15))
    glam_s_v17 = Finch.Scalar{false, Bool}(glam_scalar_value(v17))
    glam_s_v23 = Finch.Scalar{0, Int64}(glam_scalar_value(v23))
    glam_results = kernel_2c6aa71e3a30436eaf274ed749b3ecb8_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, glam_s_v15, v16, glam_s_v17, v18, v19, v20, v21, v22, glam_s_v23, v24, v25, v26)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v17, glam_s_v17)
    glam_scalar_store!(v23, glam_s_v23)
    return map(x -> x === glam_s_v23 ? v23 : x === glam_s_v17 ? v17 : x === glam_s_v15 ? v15 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 5
# arguments: d :: FiberTensorFType(ElementLevelFType(fv=0)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), #frontier_alt#30661 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#30648_stored#30656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30753 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30783 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30844 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30637_alt#30725 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30648 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30653 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30737 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30767 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30828 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30637 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30677 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30680 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #init_arg#30644 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#30648_stored#30656, ##G_T#30648_stored#30753, ##G_T#30648_stored#30783, ##G_T#30648_stored#30813, ##G_T#30648_stored#30844, ##frontier#30637_alt#30725, #G_T#30648, #G_stored#30653, #G_stored#30737, #G_stored#30767, #G_stored#30797, #G_stored#30828, #frontier#30637, #frontier_alt#30661, #unvisited_alt#30677, #unvisited_in_dense#30680, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Scalar{0, Int64}(0)
        v1 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Scalar{false, Bool}(false)
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v22 = Finch.Scalar{0, Int64}(0)
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v26 = Finch.Scalar{0, Int64}(0)
        v30 = 1
        v31 = 1
    Finch.@finch_kernel function kernel_7c6057b8e944469284445ce1750253ef_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v30,v31)
        v26[] := (v0[] - 1)
        for v54 = 1:v30
            for v55 = 1:v31
                let v56 = v2[v55,v54]
                    if !isequal((v56 > 0.0),false)
                        v1[v55,v54,identity(v26[] + 1)] <<Finch.initwrite(false)>>= (v56 > 0.0)
                    end
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v2,v16,v17,v18,v1,v19,v20,v0,v21,v22,v23,v24,v25
    end
end)

function kernel_7c6057b8e944469284445ce1750253ef(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v30, v31)
    glam_s_v0 = Finch.Scalar{0, Int64}(glam_scalar_value(v0))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v17 = Finch.Scalar{false, Bool}(glam_scalar_value(v17))
    glam_s_v22 = Finch.Scalar{0, Int64}(glam_scalar_value(v22))
    glam_s_v26 = Finch.Scalar{0, Int64}(glam_scalar_value(v26))
    glam_results = kernel_7c6057b8e944469284445ce1750253ef_scalars(glam_s_v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, v16, glam_s_v17, v18, v19, v20, v21, glam_s_v22, v23, v24, v25, glam_s_v26, v30, v31)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v17, glam_s_v17)
    glam_scalar_store!(v22, glam_s_v22)
    glam_scalar_store!(v26, glam_s_v26)
    return map(x -> x === glam_s_v26 ? v26 : x === glam_s_v22 ? v22 : x === glam_s_v17 ? v17 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 6
# arguments: #unvisited_stored#30685 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#30686 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#30683 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#30684 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#30648_stored#30656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30753 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30783 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30844 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30637_alt#30725 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30648 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30653 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30737 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30767 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30828 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30637 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30661 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30677 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_est#30687 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_use_dense#30682 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30648_stored#30656, ##G_T#30648_stored#30753, ##G_T#30648_stored#30783, ##G_T#30648_stored#30813, ##G_T#30648_stored#30844, ##frontier#30637_alt#30725, #G_T#30648, #G_stored#30653, #G_stored#30737, #G_stored#30767, #G_stored#30797, #G_stored#30828, #frontier#30637, #frontier_alt#30661, #unvisited_alt#30677, #unvisited_use_dense#30682, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Scalar{0, Int64}(0)
        v3 = Finch.Scalar{0, Int64}(0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Scalar{0.0, Float64}(0.0)
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v20 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v23 = Finch.Scalar{0, Int64}(0)
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v25 = Finch.Scalar{0, Int64}(0)
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v27 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v28 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v29 = Finch.Scalar{0.0, Float64}(0.0)
        v30 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_4c884e50ae804959a654aa1a6632baad_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30)
        v29[] := min((v0[] * v1[]),(v2[] * v3[]))
        v30[] := (v29[] > (0.04 * (v2[] * v3[])))
        return v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v30,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28
    end
end)

function kernel_4c884e50ae804959a654aa1a6632baad(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v29, v30)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0, Int64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v15))
    glam_s_v23 = Finch.Scalar{0, Int64}(glam_scalar_value(v23))
    glam_s_v25 = Finch.Scalar{0, Int64}(glam_scalar_value(v25))
    glam_s_v29 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v29))
    glam_s_v30 = Finch.Scalar{false, Bool}(glam_scalar_value(v30))
    glam_results = kernel_4c884e50ae804959a654aa1a6632baad_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, v9, v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, v16, v17, v18, v19, v20, v21, v22, glam_s_v23, v24, glam_s_v25, v26, v27, v28, glam_s_v29, glam_s_v30)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v23, glam_s_v23)
    glam_scalar_store!(v25, glam_s_v25)
    glam_scalar_store!(v29, glam_s_v29)
    glam_scalar_store!(v30, glam_s_v30)
    return map(x -> x === glam_s_v30 ? v30 : x === glam_s_v29 ? v29 : x === glam_s_v25 ? v25 : x === glam_s_v23 ? v23 : x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 7
# arguments: paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30661 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#30648_stored#30656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30753 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30783 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30844 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30637_alt#30725 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30648 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30653 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30737 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30767 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30828 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30637 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30677 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_nnz_count#30681 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_nnz_delta#31550 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#30648_stored#30656, ##G_T#30648_stored#30753, ##G_T#30648_stored#30783, ##G_T#30648_stored#30813, ##G_T#30648_stored#30844, ##frontier#30637_alt#30725, #G_T#30648, #G_stored#30653, #G_stored#30737, #G_stored#30767, #G_stored#30797, #G_stored#30828, #frontier#30637, #frontier_alt#30661, #unvisited_alt#30677, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, #unvisited_nnz_count#30681
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v21 = Finch.Scalar{0, Int64}(0)
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v23 = Finch.Scalar{0, Int64}(0)
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v25 = Finch.Scalar{0, Int64}(0)
        v26 = Finch.Scalar{0, Int64}(0)
        v27 = 1
        v28 = 1
    Finch.@finch_kernel function kernel_83dd58177d344b50a602046665915b3a_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28)
        v26 .= 0
        for v54 = 1:v27
            for v55 = 1:v28
                let v56 = v1[v55,v54]
                    v0[v55,v54] += v56
                    v26[] += Finch.and(v2[v55,v54],!(isequal(v56,0.0)))
                end
            end
        end
        v25[] += -(v26[])
        for v57 = 1:v27
            for v58 = 1:v28
                v2[v58,v57] &= isequal(v1[v58,v57],0.0)
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v1,v16,v17,v18,v19,v20,v21,v22,v23,v0,v2,v24,v25
    end
end)

function kernel_83dd58177d344b50a602046665915b3a(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v21 = Finch.Scalar{0, Int64}(glam_scalar_value(v21))
    glam_s_v23 = Finch.Scalar{0, Int64}(glam_scalar_value(v23))
    glam_s_v25 = Finch.Scalar{0, Int64}(glam_scalar_value(v25))
    glam_s_v26 = Finch.Scalar{0, Int64}(glam_scalar_value(v26))
    glam_results = kernel_83dd58177d344b50a602046665915b3a_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, v16, v17, v18, v19, v20, glam_s_v21, v22, glam_s_v23, v24, glam_s_v25, glam_s_v26, v27, v28)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v21, glam_s_v21)
    glam_scalar_store!(v23, glam_s_v23)
    glam_scalar_store!(v25, glam_s_v25)
    glam_scalar_store!(v26, glam_s_v26)
    return map(x -> x === glam_s_v26 ? v26 : x === glam_s_v25 ? v25 : x === glam_s_v23 ? v23 : x === glam_s_v21 ? v21 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 8
# arguments: #unvisited_stored#30688 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#30689 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#30690 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#30691 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#30648_stored#30656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30753 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30783 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30844 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30637_alt#30725 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30648 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30653 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30737 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30767 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30828 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30637 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30661 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30677 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#30682 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_to_sparse#30692 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30648_stored#30656, ##G_T#30648_stored#30753, ##G_T#30648_stored#30783, ##G_T#30648_stored#30813, ##G_T#30648_stored#30844, ##frontier#30637_alt#30725, #G_T#30648, #G_stored#30653, #G_stored#30737, #G_stored#30767, #G_stored#30797, #G_stored#30828, #frontier#30637, #frontier_alt#30661, #unvisited_alt#30677, #unvisited_to_sparse#30692, #unvisited_use_dense#30682, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Scalar{0, Int64}(0)
        v3 = Finch.Scalar{0, Int64}(0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Scalar{0.0, Float64}(0.0)
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v20 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v23 = Finch.Scalar{0, Int64}(0)
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v25 = Finch.Scalar{0, Int64}(0)
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v27 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v28 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v29 = Finch.Scalar{false, Bool}(false)
        v30 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_ac316c8f73f54f12963d3a4063407a16_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30)
        v29[] := ((v0[] * v1[]) > (0.04 * (v2[] * v3[])))
        v30 .= false
        v30[] <<Finch.initwrite(false)>>= !(v29[])
        return v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v30,v29,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28
    end
end)

function kernel_ac316c8f73f54f12963d3a4063407a16(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v29, v30)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0, Int64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v15))
    glam_s_v23 = Finch.Scalar{0, Int64}(glam_scalar_value(v23))
    glam_s_v25 = Finch.Scalar{0, Int64}(glam_scalar_value(v25))
    glam_s_v29 = Finch.Scalar{false, Bool}(glam_scalar_value(v29))
    glam_s_v30 = Finch.Scalar{false, Bool}(glam_scalar_value(v30))
    glam_results = kernel_ac316c8f73f54f12963d3a4063407a16_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, v9, v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, v16, v17, v18, v19, v20, v21, v22, glam_s_v23, v24, glam_s_v25, v26, v27, v28, glam_s_v29, glam_s_v30)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v23, glam_s_v23)
    glam_scalar_store!(v25, glam_s_v25)
    glam_scalar_store!(v29, glam_s_v29)
    glam_scalar_store!(v30, glam_s_v30)
    return map(x -> x === glam_s_v30 ? v30 : x === glam_s_v29 ? v29 : x === glam_s_v25 ? v25 : x === glam_s_v23 ? v23 : x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 9
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#30648_stored#30656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30753 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30783 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30844 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30637_alt#30725 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30648 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30653 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30737 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30767 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30828 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30637 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30661 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#30682 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30677 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#30648_stored#30656, ##G_T#30648_stored#30753, ##G_T#30648_stored#30783, ##G_T#30648_stored#30813, ##G_T#30648_stored#30844, ##frontier#30637_alt#30725, #G_T#30648, #G_stored#30653, #G_stored#30737, #G_stored#30767, #G_stored#30797, #G_stored#30828, #frontier#30637, #frontier_alt#30661, #unvisited_alt#30677, #unvisited_use_dense#30682, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v15 = Finch.Scalar{false, Bool}(false)
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v20 = Finch.Scalar{0, Int64}(0)
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v22 = Finch.Scalar{0, Int64}(0)
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v26 = 1
        v27 = 1
    Finch.@finch_kernel function kernel_2bb8316023394d038333745d08caa9a9_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27)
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

function kernel_2bb8316023394d038333745d08caa9a9(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27)
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v15 = Finch.Scalar{false, Bool}(glam_scalar_value(v15))
    glam_s_v20 = Finch.Scalar{0, Int64}(glam_scalar_value(v20))
    glam_s_v22 = Finch.Scalar{0, Int64}(glam_scalar_value(v22))
    glam_results = kernel_2bb8316023394d038333745d08caa9a9_scalars(v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, glam_s_v15, v16, v17, v18, v19, glam_s_v20, v21, glam_s_v22, v23, v24, v25, v26, v27)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v20, glam_s_v20)
    glam_scalar_store!(v22, glam_s_v22)
    return map(x -> x === glam_s_v22 ? v22 : x === glam_s_v20 ? v20 : x === glam_s_v15 ? v15 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 10
# arguments: paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30661 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#30648_stored#30656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30753 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30783 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30844 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30637_alt#30725 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30648 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30653 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30737 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30767 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30828 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30637 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#30682 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30677 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#30648_stored#30656, ##G_T#30648_stored#30753, ##G_T#30648_stored#30783, ##G_T#30648_stored#30813, ##G_T#30648_stored#30844, ##frontier#30637_alt#30725, #G_T#30648, #G_stored#30653, #G_stored#30737, #G_stored#30767, #G_stored#30797, #G_stored#30828, #frontier#30637, #frontier_alt#30661, #unvisited_alt#30677, #unvisited_use_dense#30682, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Scalar{false, Bool}(false)
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v21 = Finch.Scalar{0, Int64}(0)
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v23 = Finch.Scalar{0, Int64}(0)
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v26 = 1
        v27 = 1
    Finch.@finch_kernel function kernel_ce044b82664b44c4938692aa6670d99b_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27)
        v25 .= false
        for v53 = 1:v26
            for v54 = 1:v27
                let v55 = v2[v54,v53]
                    let v56 = v1[v54,v53]
                        v0[v54,v53] += v56
                        if !isequal(Finch.and(v55,isequal(v56,0.0)),false)
                            v25[v54,v53] <<Finch.initwrite(false)>>= Finch.and(v55,isequal(v56,0.0))
                        end
                    end
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v1,v25,v16,v17,v18,v19,v20,v21,v22,v23,v0,v2,v24
    end
end)

function kernel_ce044b82664b44c4938692aa6670d99b(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v16 = Finch.Scalar{false, Bool}(glam_scalar_value(v16))
    glam_s_v21 = Finch.Scalar{0, Int64}(glam_scalar_value(v21))
    glam_s_v23 = Finch.Scalar{0, Int64}(glam_scalar_value(v23))
    glam_results = kernel_ce044b82664b44c4938692aa6670d99b_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, glam_s_v16, v17, v18, v19, v20, glam_s_v21, v22, glam_s_v23, v24, v25, v26, v27)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v16, glam_s_v16)
    glam_scalar_store!(v21, glam_s_v21)
    glam_scalar_store!(v23, glam_s_v23)
    return map(x -> x === glam_s_v23 ? v23 : x === glam_s_v21 ? v21 : x === glam_s_v16 ? v16 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 11
# arguments: ##unvisited_alt#30677_stored#30695 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##unvisited_alt#30677_stored#30696 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#30693 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#30694 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#30648_stored#30656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30753 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30783 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30844 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30637_alt#30725 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30648 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30653 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30737 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30767 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30828 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30637 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30661 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30677 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_est#30697 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_use_dense#30682 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30648_stored#30656, ##G_T#30648_stored#30753, ##G_T#30648_stored#30783, ##G_T#30648_stored#30813, ##G_T#30648_stored#30844, ##frontier#30637_alt#30725, #G_T#30648, #G_stored#30653, #G_stored#30737, #G_stored#30767, #G_stored#30797, #G_stored#30828, #frontier#30637, #frontier_alt#30661, #unvisited_alt#30677, #unvisited_use_dense#30682, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_4c884e50ae804959a654aa1a6632baad

# block kernel 12
# arguments: paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30661 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30677 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#30648_stored#30656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30753 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30783 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30844 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30637_alt#30725 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30648 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30653 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30737 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30767 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30828 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30637 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #unvisited_nnz_count#30681 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#30648_stored#30656, ##G_T#30648_stored#30753, ##G_T#30648_stored#30783, ##G_T#30648_stored#30813, ##G_T#30648_stored#30844, ##frontier#30637_alt#30725, #G_T#30648, #G_stored#30653, #G_stored#30737, #G_stored#30767, #G_stored#30797, #G_stored#30828, #frontier#30637, #frontier_alt#30661, #unvisited_alt#30677, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, #unvisited_nnz_count#30681
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v20 = Finch.Scalar{0, Int64}(0)
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v22 = Finch.Scalar{0, Int64}(0)
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v25 = Finch.Scalar{0, Int64}(0)
        v26 = 1
        v27 = 1
    Finch.@finch_kernel function kernel_473763f80ecf40589b31a71f6a1379bb_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27)
        v24 .= false
        v25 .= 0
        for v53 = 1:v26
            for v54 = 1:v27
                let v55 = v2[v54,v53]
                    let v56 = v1[v54,v53]
                        v0[v54,v53] += v56
                        v24[v54,v53] <<Finch.initwrite(false)>>= Finch.and(v55,isequal(v56,0.0))
                        v25[] += !isequal(Finch.and(v55,isequal(v56,0.0)),false)
                    end
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v1,v2,v16,v17,v18,v19,v20,v21,v22,v0,v24,v23,v25
    end
end)

function kernel_473763f80ecf40589b31a71f6a1379bb(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v20 = Finch.Scalar{0, Int64}(glam_scalar_value(v20))
    glam_s_v22 = Finch.Scalar{0, Int64}(glam_scalar_value(v22))
    glam_s_v25 = Finch.Scalar{0, Int64}(glam_scalar_value(v25))
    glam_results = kernel_473763f80ecf40589b31a71f6a1379bb_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, v16, v17, v18, v19, glam_s_v20, v21, glam_s_v22, v23, v24, glam_s_v25, v26, v27)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v20, glam_s_v20)
    glam_scalar_store!(v22, glam_s_v22)
    glam_scalar_store!(v25, glam_s_v25)
    return map(x -> x === glam_s_v25 ? v25 : x === glam_s_v22 ? v22 : x === glam_s_v20 ? v20 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 13
# arguments: #unvisited_stored#30698 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#30699 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#30700 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#30701 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#30648_stored#30656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30753 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30783 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30844 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30637_alt#30725 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30648 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30653 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30737 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30767 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30828 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30637 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30661 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30677 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#30682 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_to_sparse#30702 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30648_stored#30656, ##G_T#30648_stored#30753, ##G_T#30648_stored#30783, ##G_T#30648_stored#30813, ##G_T#30648_stored#30844, ##frontier#30637_alt#30725, #G_T#30648, #G_stored#30653, #G_stored#30737, #G_stored#30767, #G_stored#30797, #G_stored#30828, #frontier#30637, #frontier_alt#30661, #unvisited_alt#30677, #unvisited_to_sparse#30702, #unvisited_use_dense#30682, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_ac316c8f73f54f12963d3a4063407a16

# block kernel 14
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#30648_stored#30656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30753 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30783 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30844 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30637_alt#30725 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30648 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30653 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30737 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30767 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30828 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30637 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30661 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#30682 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30677 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#30648_stored#30656, ##G_T#30648_stored#30753, ##G_T#30648_stored#30783, ##G_T#30648_stored#30813, ##G_T#30648_stored#30844, ##frontier#30637_alt#30725, #G_T#30648, #G_stored#30653, #G_stored#30737, #G_stored#30767, #G_stored#30797, #G_stored#30828, #frontier#30637, #frontier_alt#30661, #unvisited_alt#30677, #unvisited_use_dense#30682, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_2bb8316023394d038333745d08caa9a9

# block kernel 15
# arguments: paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30661 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30677 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#30648_stored#30656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30753 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30783 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30844 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30637_alt#30725 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30648 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30653 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30737 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30767 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30828 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30637 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#30682 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#30648_stored#30656, ##G_T#30648_stored#30753, ##G_T#30648_stored#30783, ##G_T#30648_stored#30813, ##G_T#30648_stored#30844, ##frontier#30637_alt#30725, #G_T#30648, #G_stored#30653, #G_stored#30737, #G_stored#30767, #G_stored#30797, #G_stored#30828, #frontier#30637, #frontier_alt#30661, #unvisited_alt#30677, #unvisited_use_dense#30682, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Scalar{false, Bool}(false)
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v21 = Finch.Scalar{0, Int64}(0)
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v23 = Finch.Scalar{0, Int64}(0)
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v26 = 1
        v27 = 1
    Finch.@finch_kernel function kernel_49dbddde988045bf8c2393dbb281c738_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27)
        for v53 = 1:v26
            for v54 = 1:v27
                let v55 = v1[v54,v53]
                    v0[v54,v53] += v55
                    v2[v54,v53] &= isequal(v55,0.0)
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v1,v2,v16,v17,v18,v19,v20,v21,v22,v23,v0,v24,v25
    end
end)

function kernel_49dbddde988045bf8c2393dbb281c738(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v16 = Finch.Scalar{false, Bool}(glam_scalar_value(v16))
    glam_s_v21 = Finch.Scalar{0, Int64}(glam_scalar_value(v21))
    glam_s_v23 = Finch.Scalar{0, Int64}(glam_scalar_value(v23))
    glam_results = kernel_49dbddde988045bf8c2393dbb281c738_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, glam_s_v16, v17, v18, v19, v20, glam_s_v21, v22, glam_s_v23, v24, v25, v26, v27)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v16, glam_s_v16)
    glam_scalar_store!(v21, glam_s_v21)
    glam_scalar_store!(v23, glam_s_v23)
    return map(x -> x === glam_s_v23 ? v23 : x === glam_s_v21 ? v21 : x === glam_s_v16 ? v16 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 16
# arguments: #unvisited_use_dense#30682 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#30648_stored#30656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30753 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30783 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30844 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30637_alt#30725 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30648 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30653 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30737 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30767 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30828 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30637 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30661 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30677 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_dense#30680 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30648_stored#30656, ##G_T#30648_stored#30753, ##G_T#30648_stored#30783, ##G_T#30648_stored#30813, ##G_T#30648_stored#30844, ##frontier#30637_alt#30725, #G_T#30648, #G_stored#30653, #G_stored#30737, #G_stored#30767, #G_stored#30797, #G_stored#30828, #frontier#30637, #frontier_alt#30661, #unvisited_alt#30677, #unvisited_in_dense#30680, #unvisited_use_dense#30682, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Scalar{false, Bool}(false)
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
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
        v26 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_0ae65714dfa34309ad2e4320e14deba1_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26)
        v26 .= false
        v26[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v26,v0,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25
    end
end)

function kernel_0ae65714dfa34309ad2e4320e14deba1(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v20 = Finch.Scalar{0, Int64}(glam_scalar_value(v20))
    glam_s_v22 = Finch.Scalar{0, Int64}(glam_scalar_value(v22))
    glam_s_v26 = Finch.Scalar{false, Bool}(glam_scalar_value(v26))
    glam_results = kernel_0ae65714dfa34309ad2e4320e14deba1_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, v15, v16, v17, v18, v19, glam_s_v20, v21, glam_s_v22, v23, v24, v25, glam_s_v26)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v20, glam_s_v20)
    glam_scalar_store!(v22, glam_s_v22)
    glam_scalar_store!(v26, glam_s_v26)
    return map(x -> x === glam_s_v26 ? v26 : x === glam_s_v22 ? v22 : x === glam_s_v20 ? v20 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 17
# arguments: #frontier_stored#30649 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#30650 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_stored#30651 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_size#30652 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#30653 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#30654 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_size#30655 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#30648_stored#30656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_size#30657 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#30648_stored#30753 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30783 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30844 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30637_alt#30725 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30648 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30737 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30767 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30828 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30637 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30661 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30677 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30680 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #push_pull_cost#30658 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#30659 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#30660 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30648_stored#30656, ##G_T#30648_stored#30753, ##G_T#30648_stored#30783, ##G_T#30648_stored#30813, ##G_T#30648_stored#30844, ##frontier#30637_alt#30725, #G_T#30648, #G_stored#30653, #G_stored#30737, #G_stored#30767, #G_stored#30797, #G_stored#30828, #frontier#30637, #frontier_alt#30661, #push_pull_condition#30660, #unvisited_alt#30677, #unvisited_in_dense#30680, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0, Int64}(0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0, Int64}(0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0, Int64}(0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Scalar{0.0, Float64}(0.0)
        v16 = Finch.Scalar{0.0, Float64}(0.0)
        v17 = Finch.Scalar{0.0, Float64}(0.0)
        v18 = Finch.Scalar{0.0, Float64}(0.0)
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v22 = Finch.Scalar{false, Bool}(false)
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v24 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v27 = Finch.Scalar{0, Int64}(0)
        v28 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v29 = Finch.Scalar{0, Int64}(0)
        v30 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v31 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v32 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v33 = Finch.Scalar{0.0, Float64}(0.0)
        v34 = Finch.Scalar{0.0, Float64}(0.0)
        v35 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_01b5544f7e4344ab8b3d4cfc740444eb_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35)
        v33[] := ((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)) * max(min(v4[],v5[]),1))
        v34[] := ((max(min(v0[],v1[]),1) * max(min(v6[],v5[]),1)) * max(min(min(v2[],v7[]),(v8[] / max(max(v2[],v7[]),1))),1))
        v35[] := (v33[] <= v34[])
        return v7,v9,v10,v11,v12,v13,v14,v4,v15,v16,v17,v18,v19,v20,v35,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32
    end
end)

function kernel_01b5544f7e4344ab8b3d4cfc740444eb(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v29, v30, v31, v32, v33, v34, v35)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0, Int64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0, Int64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v15 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v15))
    glam_s_v16 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v16))
    glam_s_v17 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v17))
    glam_s_v18 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v18))
    glam_s_v22 = Finch.Scalar{false, Bool}(glam_scalar_value(v22))
    glam_s_v27 = Finch.Scalar{0, Int64}(glam_scalar_value(v27))
    glam_s_v29 = Finch.Scalar{0, Int64}(glam_scalar_value(v29))
    glam_s_v33 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v33))
    glam_s_v34 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v34))
    glam_s_v35 = Finch.Scalar{false, Bool}(glam_scalar_value(v35))
    glam_results = kernel_01b5544f7e4344ab8b3d4cfc740444eb_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, glam_s_v15, glam_s_v16, glam_s_v17, glam_s_v18, v19, v20, v21, glam_s_v22, v23, v24, v25, v26, glam_s_v27, v28, glam_s_v29, v30, v31, v32, glam_s_v33, glam_s_v34, glam_s_v35)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v16, glam_s_v16)
    glam_scalar_store!(v17, glam_s_v17)
    glam_scalar_store!(v18, glam_s_v18)
    glam_scalar_store!(v22, glam_s_v22)
    glam_scalar_store!(v27, glam_s_v27)
    glam_scalar_store!(v29, glam_s_v29)
    glam_scalar_store!(v33, glam_s_v33)
    glam_scalar_store!(v34, glam_s_v34)
    glam_scalar_store!(v35, glam_s_v35)
    return map(x -> x === glam_s_v35 ? v35 : x === glam_s_v34 ? v34 : x === glam_s_v33 ? v33 : x === glam_s_v29 ? v29 : x === glam_s_v27 ? v27 : x === glam_s_v22 ? v22 : x === glam_s_v18 ? v18 : x === glam_s_v17 ? v17 : x === glam_s_v16 ? v16 : x === glam_s_v15 ? v15 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 18
# arguments: ##frontier_alt#30661_size#30733 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_stored#30734 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#30661_size#30735 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_size#30736 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#30737 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#30738 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#30637_alt#30725_size#30731 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#30637_alt#30725_size#30732 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#30648_stored#30656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30753 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30783 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30844 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30637_alt#30725 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30648 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30653 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30767 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30828 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30637 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30661 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30677 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30680 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30637_est#30739 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30637_use_dense#30730 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30648_stored#30656, ##G_T#30648_stored#30753, ##G_T#30648_stored#30783, ##G_T#30648_stored#30813, ##G_T#30648_stored#30844, ##frontier#30637_alt#30725, ##frontier#30637_use_dense#30730, #G_T#30648, #G_stored#30653, #G_stored#30737, #G_stored#30767, #G_stored#30797, #G_stored#30828, #frontier#30637, #frontier_alt#30661, #unvisited_alt#30677, #unvisited_in_dense#30680, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Scalar{0, Int64}(0)
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Scalar{0, Int64}(0)
        v3 = Finch.Scalar{0, Int64}(0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0, Int64}(0)
        v7 = Finch.Scalar{0, Int64}(0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Scalar{0.0, Float64}(0.0)
        v16 = Finch.Scalar{0.0, Float64}(0.0)
        v17 = Finch.Scalar{0.0, Float64}(0.0)
        v18 = Finch.Scalar{0.0, Float64}(0.0)
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v22 = Finch.Scalar{false, Bool}(false)
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v24 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v27 = Finch.Scalar{0, Int64}(0)
        v28 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v29 = Finch.Scalar{0, Int64}(0)
        v30 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v31 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v32 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v33 = Finch.Scalar{0.0, Float64}(0.0)
        v34 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_791d26e6c9334687b124a6cc7bec6edf_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34)
        v33[] := min(((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)) * max(min(v4[],v5[]),1)),(v6[] * v7[]))
        v34[] := (v33[] > (0.04 * (v6[] * v7[])))
        return v8,v9,v10,v11,v12,v13,v34,v14,v15,v4,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32
    end
end)

function kernel_791d26e6c9334687b124a6cc7bec6edf(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v29, v30, v31, v32, v33, v34)
    glam_s_v0 = Finch.Scalar{0, Int64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0, Int64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0, Int64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0, Int64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v15 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v15))
    glam_s_v16 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v16))
    glam_s_v17 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v17))
    glam_s_v18 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v18))
    glam_s_v22 = Finch.Scalar{false, Bool}(glam_scalar_value(v22))
    glam_s_v27 = Finch.Scalar{0, Int64}(glam_scalar_value(v27))
    glam_s_v29 = Finch.Scalar{0, Int64}(glam_scalar_value(v29))
    glam_s_v33 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v33))
    glam_s_v34 = Finch.Scalar{false, Bool}(glam_scalar_value(v34))
    glam_results = kernel_791d26e6c9334687b124a6cc7bec6edf_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, glam_s_v15, glam_s_v16, glam_s_v17, glam_s_v18, v19, v20, v21, glam_s_v22, v23, v24, v25, v26, glam_s_v27, v28, glam_s_v29, v30, v31, v32, glam_s_v33, glam_s_v34)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v16, glam_s_v16)
    glam_scalar_store!(v17, glam_s_v17)
    glam_scalar_store!(v18, glam_s_v18)
    glam_scalar_store!(v22, glam_s_v22)
    glam_scalar_store!(v27, glam_s_v27)
    glam_scalar_store!(v29, glam_s_v29)
    glam_scalar_store!(v33, glam_s_v33)
    glam_scalar_store!(v34, glam_s_v34)
    return map(x -> x === glam_s_v34 ? v34 : x === glam_s_v33 ? v33 : x === glam_s_v29 ? v29 : x === glam_s_v27 ? v27 : x === glam_s_v22 ? v22 : x === glam_s_v18 ? v18 : x === glam_s_v17 ? v17 : x === glam_s_v16 ? v16 : x === glam_s_v15 ? v15 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 19
# arguments: #frontier_alt#30661 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#30648_stored#30656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30753 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30783 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30844 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#30648 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30653 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30737 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30767 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30828 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30637 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30677 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30680 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30637_alt#30725 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ###frontier#30637_alt#30725_nnz_count#30729 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#30648_stored#30656, ##G_T#30648_stored#30753, ##G_T#30648_stored#30783, ##G_T#30648_stored#30813, ##G_T#30648_stored#30844, ##frontier#30637_alt#30725, #G_T#30648, #G_stored#30653, #G_stored#30737, #G_stored#30767, #G_stored#30797, #G_stored#30828, #frontier#30637, #frontier_alt#30661, #unvisited_alt#30677, #unvisited_in_dense#30680, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ###frontier#30637_alt#30725_nnz_count#30729
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Scalar{false, Bool}(false)
        v17 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v20 = Finch.Scalar{0, Int64}(0)
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v22 = Finch.Scalar{0, Int64}(0)
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v26 = Finch.Scalar{0, Int64}(0)
        v27 = 1
        v28 = 1
        v30 = 1
    Finch.@finch_kernel function kernel_4f458bad1cc04278a6a873000bcbcdba_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v30)
        v25 .= 0.0
        for v54 = 1:v27
            for v55 = 1:v28
                let v56 = v0[v55,v54]
                    if !isequal(v56,0.0)
                        for v57 = 1:v30
                            v25[v57,v54] += ((v56 * v1[v57,v55]) * v2[v57,v54])
                        end
                    end
                end
            end
        end
        v26 .= 0
        for v58 = 1:v27
            for v59 = 1:v30
                v26[] += !isequal(v25[v59,v58],0.0)
            end
        end
        return v3,v4,v5,v6,v7,v25,v8,v9,v10,v11,v12,v13,v14,v0,v15,v16,v1,v17,v18,v19,v20,v21,v22,v23,v2,v24,v26
    end
end)

function kernel_4f458bad1cc04278a6a873000bcbcdba(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v30)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v16 = Finch.Scalar{false, Bool}(glam_scalar_value(v16))
    glam_s_v20 = Finch.Scalar{0, Int64}(glam_scalar_value(v20))
    glam_s_v22 = Finch.Scalar{0, Int64}(glam_scalar_value(v22))
    glam_s_v26 = Finch.Scalar{0, Int64}(glam_scalar_value(v26))
    glam_results = kernel_4f458bad1cc04278a6a873000bcbcdba_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, v15, glam_s_v16, v17, v18, v19, glam_s_v20, v21, glam_s_v22, v23, v24, v25, glam_s_v26, v27, v28, v30)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v16, glam_s_v16)
    glam_scalar_store!(v20, glam_s_v20)
    glam_scalar_store!(v22, glam_s_v22)
    glam_scalar_store!(v26, glam_s_v26)
    return map(x -> x === glam_s_v26 ? v26 : x === glam_s_v22 ? v22 : x === glam_s_v20 ? v20 : x === glam_s_v16 ? v16 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 20
# arguments: ###frontier#30637_alt#30725_stored#30740 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#30637_alt#30725_stored#30741 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#30637_alt#30725_size#30742 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#30637_alt#30725_size#30743 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#30648_stored#30656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30753 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30783 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30844 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30637_alt#30725 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30648 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30653 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30737 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30767 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30828 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30637 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30661 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30677 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30680 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30637_use_dense#30730 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#30637_to_sparse#30744 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30648_stored#30656, ##G_T#30648_stored#30753, ##G_T#30648_stored#30783, ##G_T#30648_stored#30813, ##G_T#30648_stored#30844, ##frontier#30637_alt#30725, ##frontier#30637_to_sparse#30744, ##frontier#30637_use_dense#30730, #G_T#30648, #G_stored#30653, #G_stored#30737, #G_stored#30767, #G_stored#30797, #G_stored#30828, #frontier#30637, #frontier_alt#30661, #unvisited_alt#30677, #unvisited_in_dense#30680, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Scalar{0, Int64}(0)
        v3 = Finch.Scalar{0, Int64}(0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Scalar{0.0, Float64}(0.0)
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Scalar{false, Bool}(false)
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v21 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v24 = Finch.Scalar{0, Int64}(0)
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v26 = Finch.Scalar{0, Int64}(0)
        v27 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v28 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v29 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v30 = Finch.Scalar{false, Bool}(false)
        v31 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_a4032713d5d746f0bd77336af8827188_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31)
        v30[] := ((v0[] * v1[]) > (0.04 * (v2[] * v3[])))
        v31 .= false
        v31[] <<Finch.initwrite(false)>>= !(v30[])
        return v4,v5,v6,v7,v8,v9,v31,v30,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29
    end
end)

function kernel_a4032713d5d746f0bd77336af8827188(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v29, v30, v31)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0, Int64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v15))
    glam_s_v19 = Finch.Scalar{false, Bool}(glam_scalar_value(v19))
    glam_s_v24 = Finch.Scalar{0, Int64}(glam_scalar_value(v24))
    glam_s_v26 = Finch.Scalar{0, Int64}(glam_scalar_value(v26))
    glam_s_v30 = Finch.Scalar{false, Bool}(glam_scalar_value(v30))
    glam_s_v31 = Finch.Scalar{false, Bool}(glam_scalar_value(v31))
    glam_results = kernel_a4032713d5d746f0bd77336af8827188_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, v9, v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, v16, v17, v18, glam_s_v19, v20, v21, v22, v23, glam_s_v24, v25, glam_s_v26, v27, v28, v29, glam_s_v30, glam_s_v31)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v19, glam_s_v19)
    glam_scalar_store!(v24, glam_s_v24)
    glam_scalar_store!(v26, glam_s_v26)
    glam_scalar_store!(v30, glam_s_v30)
    glam_scalar_store!(v31, glam_s_v31)
    return map(x -> x === glam_s_v31 ? v31 : x === glam_s_v30 ? v30 : x === glam_s_v26 ? v26 : x === glam_s_v24 ? v24 : x === glam_s_v19 ? v19 : x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 21
# arguments: ##frontier#30637_alt#30725 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#30648_stored#30656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30753 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30783 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30844 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30637_use_dense#30730 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#30648 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30653 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30737 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30767 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30828 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#30661 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30677 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30680 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#30637 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#30648_stored#30656, ##G_T#30648_stored#30753, ##G_T#30648_stored#30783, ##G_T#30648_stored#30813, ##G_T#30648_stored#30844, ##frontier#30637_alt#30725, ##frontier#30637_use_dense#30730, #G_T#30648, #G_stored#30653, #G_stored#30737, #G_stored#30767, #G_stored#30797, #G_stored#30828, #frontier#30637, #frontier_alt#30661, #unvisited_alt#30677, #unvisited_in_dense#30680, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{false, Bool}(false)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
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
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v27 = 1
        v28 = 1
    Finch.@finch_kernel function kernel_6bed718f9f994368b4315db028886e26_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28)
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

function kernel_6bed718f9f994368b4315db028886e26(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28)
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v15 = Finch.Scalar{false, Bool}(glam_scalar_value(v15))
    glam_s_v20 = Finch.Scalar{0, Int64}(glam_scalar_value(v20))
    glam_s_v22 = Finch.Scalar{0, Int64}(glam_scalar_value(v22))
    glam_results = kernel_6bed718f9f994368b4315db028886e26_scalars(v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, glam_s_v15, v16, v17, v18, v19, glam_s_v20, v21, glam_s_v22, v23, v24, v25, v26, v27, v28)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v20, glam_s_v20)
    glam_scalar_store!(v22, glam_s_v22)
    return map(x -> x === glam_s_v22 ? v22 : x === glam_s_v20 ? v20 : x === glam_s_v15 ? v15 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 22
# arguments: #frontier_alt#30661 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#30648_stored#30656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30753 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30783 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30844 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30637_alt#30725 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30637_use_dense#30730 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#30648 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30653 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30737 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30767 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30828 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_alt#30677 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30680 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#30637 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#30648_stored#30656, ##G_T#30648_stored#30753, ##G_T#30648_stored#30783, ##G_T#30648_stored#30813, ##G_T#30648_stored#30844, ##frontier#30637_alt#30725, ##frontier#30637_use_dense#30730, #G_T#30648, #G_stored#30653, #G_stored#30737, #G_stored#30767, #G_stored#30797, #G_stored#30828, #frontier#30637, #frontier_alt#30661, #unvisited_alt#30677, #unvisited_in_dense#30680, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v9 = Finch.Scalar{false, Bool}(false)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Scalar{0.0, Float64}(0.0)
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Scalar{false, Bool}(false)
        v18 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v21 = Finch.Scalar{0, Int64}(0)
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v23 = Finch.Scalar{0, Int64}(0)
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v27 = 1
        v28 = 1
        v30 = 1
    Finch.@finch_kernel function kernel_55d27b7b6eaf4a8d856cd47b540d8f19_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v30)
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

function kernel_55d27b7b6eaf4a8d856cd47b540d8f19(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v30)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v9 = Finch.Scalar{false, Bool}(glam_scalar_value(v9))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v15))
    glam_s_v17 = Finch.Scalar{false, Bool}(glam_scalar_value(v17))
    glam_s_v21 = Finch.Scalar{0, Int64}(glam_scalar_value(v21))
    glam_s_v23 = Finch.Scalar{0, Int64}(glam_scalar_value(v23))
    glam_results = kernel_55d27b7b6eaf4a8d856cd47b540d8f19_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, v16, glam_s_v17, v18, v19, v20, glam_s_v21, v22, glam_s_v23, v24, v25, v26, v27, v28, v30)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v17, glam_s_v17)
    glam_scalar_store!(v21, glam_s_v21)
    glam_scalar_store!(v23, glam_s_v23)
    return map(x -> x === glam_s_v23 ? v23 : x === glam_s_v21 ? v21 : x === glam_s_v17 ? v17 : x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v9 ? v9 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 23
# arguments: ##frontier#30637_use_dense#30730 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#30648_stored#30656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30753 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30783 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30844 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30637_alt#30725 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30648 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30653 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30737 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30767 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30828 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30637 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30661 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30677 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30680 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30637_in_dense#30728 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30648_stored#30656, ##G_T#30648_stored#30753, ##G_T#30648_stored#30783, ##G_T#30648_stored#30813, ##G_T#30648_stored#30844, ##frontier#30637_alt#30725, ##frontier#30637_in_dense#30728, #G_T#30648, #G_stored#30653, #G_stored#30737, #G_stored#30767, #G_stored#30797, #G_stored#30828, #frontier#30637, #frontier_alt#30661, #unvisited_alt#30677, #unvisited_in_dense#30680, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Scalar{false, Bool}(false)
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Scalar{false, Bool}(false)
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v21 = Finch.Scalar{0, Int64}(0)
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v23 = Finch.Scalar{0, Int64}(0)
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v27 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_9a4d84268eaf4034ad0664b56fc70833_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27)
        v27 .= false
        v27[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v5,v6,v27,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26
    end
end)

function kernel_9a4d84268eaf4034ad0664b56fc70833(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v16 = Finch.Scalar{false, Bool}(glam_scalar_value(v16))
    glam_s_v21 = Finch.Scalar{0, Int64}(glam_scalar_value(v21))
    glam_s_v23 = Finch.Scalar{0, Int64}(glam_scalar_value(v23))
    glam_s_v27 = Finch.Scalar{false, Bool}(glam_scalar_value(v27))
    glam_results = kernel_9a4d84268eaf4034ad0664b56fc70833_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, v15, glam_s_v16, v17, v18, v19, v20, glam_s_v21, v22, glam_s_v23, v24, v25, v26, glam_s_v27)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v16, glam_s_v16)
    glam_scalar_store!(v21, glam_s_v21)
    glam_scalar_store!(v23, glam_s_v23)
    glam_scalar_store!(v27, glam_s_v27)
    return map(x -> x === glam_s_v27 ? v27 : x === glam_s_v23 ? v23 : x === glam_s_v21 ? v21 : x === glam_s_v16 ? v16 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 24
# arguments: ##frontier_alt#30661_size#30748 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_stored#30749 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_size#30750 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_stored#30751 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#30661_size#30752 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#30648_stored#30753 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#30637_alt#30725_size#30746 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#30637_alt#30725_size#30747 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#30648_stored#30656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30783 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30844 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30637_alt#30725 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30648 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30653 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30737 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30767 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30828 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30637 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30661 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30677 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30680 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30637_est#30754 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30637_use_dense#30745 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30648_stored#30656, ##G_T#30648_stored#30753, ##G_T#30648_stored#30783, ##G_T#30648_stored#30813, ##G_T#30648_stored#30844, ##frontier#30637_alt#30725, ##frontier#30637_use_dense#30745, #G_T#30648, #G_stored#30653, #G_stored#30737, #G_stored#30767, #G_stored#30797, #G_stored#30828, #frontier#30637, #frontier_alt#30661, #unvisited_alt#30677, #unvisited_in_dense#30680, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Scalar{0, Int64}(0)
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Scalar{0, Int64}(0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0, Int64}(0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0, Int64}(0)
        v7 = Finch.Scalar{0, Int64}(0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Scalar{0.0, Float64}(0.0)
        v16 = Finch.Scalar{0.0, Float64}(0.0)
        v17 = Finch.Scalar{0.0, Float64}(0.0)
        v18 = Finch.Scalar{0.0, Float64}(0.0)
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v22 = Finch.Scalar{false, Bool}(false)
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v24 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v27 = Finch.Scalar{0, Int64}(0)
        v28 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v29 = Finch.Scalar{0, Int64}(0)
        v30 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v31 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v32 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v33 = Finch.Scalar{0.0, Float64}(0.0)
        v34 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_9deebd48c0cb428c95352e9a42e31045_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34)
        v33[] := min(((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)) * max(min(min(v4[],v5[]),(v4[] / max(max(v4[],v5[]),1))),1)),(v6[] * v7[]))
        v34[] := (v33[] > (0.04 * (v6[] * v7[])))
        return v8,v5,v9,v10,v11,v12,v34,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32
    end
end)

function kernel_9deebd48c0cb428c95352e9a42e31045(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v29, v30, v31, v32, v33, v34)
    glam_s_v0 = Finch.Scalar{0, Int64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0, Int64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0, Int64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0, Int64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v15))
    glam_s_v16 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v16))
    glam_s_v17 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v17))
    glam_s_v18 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v18))
    glam_s_v22 = Finch.Scalar{false, Bool}(glam_scalar_value(v22))
    glam_s_v27 = Finch.Scalar{0, Int64}(glam_scalar_value(v27))
    glam_s_v29 = Finch.Scalar{0, Int64}(glam_scalar_value(v29))
    glam_s_v33 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v33))
    glam_s_v34 = Finch.Scalar{false, Bool}(glam_scalar_value(v34))
    glam_results = kernel_9deebd48c0cb428c95352e9a42e31045_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, v12, v13, glam_s_v14, glam_s_v15, glam_s_v16, glam_s_v17, glam_s_v18, v19, v20, v21, glam_s_v22, v23, v24, v25, v26, glam_s_v27, v28, glam_s_v29, v30, v31, v32, glam_s_v33, glam_s_v34)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v16, glam_s_v16)
    glam_scalar_store!(v17, glam_s_v17)
    glam_scalar_store!(v18, glam_s_v18)
    glam_scalar_store!(v22, glam_s_v22)
    glam_scalar_store!(v27, glam_s_v27)
    glam_scalar_store!(v29, glam_s_v29)
    glam_scalar_store!(v33, glam_s_v33)
    glam_scalar_store!(v34, glam_s_v34)
    return map(x -> x === glam_s_v34 ? v34 : x === glam_s_v33 ? v33 : x === glam_s_v29 ? v29 : x === glam_s_v27 ? v27 : x === glam_s_v22 ? v22 : x === glam_s_v18 ? v18 : x === glam_s_v17 ? v17 : x === glam_s_v16 ? v16 : x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 25
# arguments: #frontier_alt#30661 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30648 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#30648_stored#30656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30753 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30783 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30844 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30653 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30737 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30767 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30828 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30637 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30677 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30680 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30637_alt#30725 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ###frontier#30637_alt#30725_nnz_count#30729 :: FiberTensorFType(ElementLevelFType(fv=0)), #short_circuit#33036 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64)
# produces: ##G_T#30648_stored#30656, ##G_T#30648_stored#30753, ##G_T#30648_stored#30783, ##G_T#30648_stored#30813, ##G_T#30648_stored#30844, ##frontier#30637_alt#30725, #G_T#30648, #G_stored#30653, #G_stored#30737, #G_stored#30767, #G_stored#30797, #G_stored#30828, #frontier#30637, #frontier_alt#30661, #unvisited_alt#30677, #unvisited_in_dense#30680, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ###frontier#30637_alt#30725_nnz_count#30729
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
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
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v26 = Finch.Scalar{0, Int64}(0)
        v27 = Finch.ShortCircuitScalar{0.0, Float64}()
        v28 = 1
        v29 = 1
        v30 = 1
    Finch.@finch_kernel function kernel_abf9c54e80484c428ff61544b3abbe46_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30)
        v25 .= 0.0
        v26 .= 0
        for v55 = 1:v28
            for v56 = 1:v30
                let v57 = v2[v56,v55]
                    if !isequal(v57,false)
                        v27 .= 0.0
                        for v58 = 1:v29
                            v27[] += ((v0[v58,v55] * v1[v58,v56]) * v57)
                        end
                        v25[v56,v55] += v27[]
                        v26[] += !isequal(v27[],0.0)
                    end
                end
            end
        end
        return v3,v4,v5,v6,v7,v25,v1,v8,v9,v10,v11,v12,v13,v0,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v2,v24,v26
    end
end)

function kernel_abf9c54e80484c428ff61544b3abbe46(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v29, v30)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v15 = Finch.Scalar{false, Bool}(glam_scalar_value(v15))
    glam_s_v20 = Finch.Scalar{0, Int64}(glam_scalar_value(v20))
    glam_s_v22 = Finch.Scalar{0, Int64}(glam_scalar_value(v22))
    glam_s_v26 = Finch.Scalar{0, Int64}(glam_scalar_value(v26))
    glam_results = kernel_abf9c54e80484c428ff61544b3abbe46_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, glam_s_v15, v16, v17, v18, v19, glam_s_v20, v21, glam_s_v22, v23, v24, v25, glam_s_v26, v27, v28, v29, v30)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v20, glam_s_v20)
    glam_scalar_store!(v22, glam_s_v22)
    glam_scalar_store!(v26, glam_s_v26)
    return map(x -> x === glam_s_v26 ? v26 : x === glam_s_v22 ? v22 : x === glam_s_v20 ? v20 : x === glam_s_v15 ? v15 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 26
# arguments: ###frontier#30637_alt#30725_stored#30755 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#30637_alt#30725_stored#30756 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#30637_alt#30725_size#30757 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#30637_alt#30725_size#30758 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#30648_stored#30656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30753 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30783 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30844 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30637_alt#30725 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30648 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30653 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30737 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30767 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30828 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30637 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30661 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30677 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30680 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30637_use_dense#30745 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#30637_to_sparse#30759 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30648_stored#30656, ##G_T#30648_stored#30753, ##G_T#30648_stored#30783, ##G_T#30648_stored#30813, ##G_T#30648_stored#30844, ##frontier#30637_alt#30725, ##frontier#30637_to_sparse#30759, ##frontier#30637_use_dense#30745, #G_T#30648, #G_stored#30653, #G_stored#30737, #G_stored#30767, #G_stored#30797, #G_stored#30828, #frontier#30637, #frontier_alt#30661, #unvisited_alt#30677, #unvisited_in_dense#30680, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_a4032713d5d746f0bd77336af8827188

# block kernel 27
# arguments: ##frontier#30637_alt#30725 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#30648_stored#30656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30753 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30783 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30844 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30637_use_dense#30745 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#30648 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30653 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30737 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30767 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30828 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#30661 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30677 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30680 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#30637 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#30648_stored#30656, ##G_T#30648_stored#30753, ##G_T#30648_stored#30783, ##G_T#30648_stored#30813, ##G_T#30648_stored#30844, ##frontier#30637_alt#30725, ##frontier#30637_use_dense#30745, #G_T#30648, #G_stored#30653, #G_stored#30737, #G_stored#30767, #G_stored#30797, #G_stored#30828, #frontier#30637, #frontier_alt#30661, #unvisited_alt#30677, #unvisited_in_dense#30680, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_6bed718f9f994368b4315db028886e26

# block kernel 28
# arguments: #frontier_alt#30661 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30648 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#30648_stored#30656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30753 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30783 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30844 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30637_alt#30725 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30637_use_dense#30745 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#30653 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30737 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30767 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30828 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_alt#30677 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30680 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#30637 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #short_circuit#33123 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64)
# produces: ##G_T#30648_stored#30656, ##G_T#30648_stored#30753, ##G_T#30648_stored#30783, ##G_T#30648_stored#30813, ##G_T#30648_stored#30844, ##frontier#30637_alt#30725, ##frontier#30637_use_dense#30745, #G_T#30648, #G_stored#30653, #G_stored#30737, #G_stored#30767, #G_stored#30797, #G_stored#30828, #frontier#30637, #frontier_alt#30661, #unvisited_alt#30677, #unvisited_in_dense#30680, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v9 = Finch.Scalar{false, Bool}(false)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Scalar{false, Bool}(false)
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v21 = Finch.Scalar{0, Int64}(0)
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v23 = Finch.Scalar{0, Int64}(0)
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v27 = Finch.ShortCircuitScalar{0.0, Float64}()
        v28 = 1
        v29 = 1
        v30 = 1
    Finch.@finch_kernel function kernel_506c3acfd5f5412dbd8f9701009f8870_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30)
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

function kernel_506c3acfd5f5412dbd8f9701009f8870(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v29, v30)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v9 = Finch.Scalar{false, Bool}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v16 = Finch.Scalar{false, Bool}(glam_scalar_value(v16))
    glam_s_v21 = Finch.Scalar{0, Int64}(glam_scalar_value(v21))
    glam_s_v23 = Finch.Scalar{0, Int64}(glam_scalar_value(v23))
    glam_results = kernel_506c3acfd5f5412dbd8f9701009f8870_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, glam_s_v16, v17, v18, v19, v20, glam_s_v21, v22, glam_s_v23, v24, v25, v26, v27, v28, v29, v30)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v16, glam_s_v16)
    glam_scalar_store!(v21, glam_s_v21)
    glam_scalar_store!(v23, glam_s_v23)
    return map(x -> x === glam_s_v23 ? v23 : x === glam_s_v21 ? v21 : x === glam_s_v16 ? v16 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 29
# arguments: ##frontier#30637_use_dense#30745 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#30648_stored#30656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30753 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30783 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30844 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30637_alt#30725 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30648 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30653 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30737 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30767 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30828 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30637 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30661 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30677 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30680 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30637_in_dense#30728 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30648_stored#30656, ##G_T#30648_stored#30753, ##G_T#30648_stored#30783, ##G_T#30648_stored#30813, ##G_T#30648_stored#30844, ##frontier#30637_alt#30725, ##frontier#30637_in_dense#30728, #G_T#30648, #G_stored#30653, #G_stored#30737, #G_stored#30767, #G_stored#30797, #G_stored#30828, #frontier#30637, #frontier_alt#30661, #unvisited_alt#30677, #unvisited_in_dense#30680, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_9a4d84268eaf4034ad0664b56fc70833

# block kernel 30
# arguments: #frontier_stored#30649 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#30650 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_stored#30651 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_size#30652 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#30653 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#30654 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_size#30655 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#30648_stored#30656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_size#30657 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#30648_stored#30753 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30783 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30844 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30637_alt#30725 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30648 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30737 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30767 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30828 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30637 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30661 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30677 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30680 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #push_pull_cost#30658 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#30659 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#30660 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30648_stored#30656, ##G_T#30648_stored#30753, ##G_T#30648_stored#30783, ##G_T#30648_stored#30813, ##G_T#30648_stored#30844, ##frontier#30637_alt#30725, #G_T#30648, #G_stored#30653, #G_stored#30737, #G_stored#30767, #G_stored#30797, #G_stored#30828, #frontier#30637, #frontier_alt#30661, #push_pull_condition#30660, #unvisited_alt#30677, #unvisited_in_dense#30680, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_01b5544f7e4344ab8b3d4cfc740444eb

# block kernel 31
# arguments: ##frontier_alt#30661_size#30763 :: FiberTensorFType(ElementLevelFType(fv=0)), ##unvisited_alt#30677_size#30764 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier_alt#30661_size#30765 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_size#30766 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#30767 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##unvisited_alt#30677_stored#30768 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#30637_alt#30725_size#30761 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#30637_alt#30725_size#30762 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#30648_stored#30656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30753 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30783 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30844 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30637_alt#30725 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30648 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30653 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30737 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30828 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30637 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30661 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30677 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30680 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30637_est#30769 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30637_use_dense#30760 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30648_stored#30656, ##G_T#30648_stored#30753, ##G_T#30648_stored#30783, ##G_T#30648_stored#30813, ##G_T#30648_stored#30844, ##frontier#30637_alt#30725, ##frontier#30637_use_dense#30760, #G_T#30648, #G_stored#30653, #G_stored#30737, #G_stored#30767, #G_stored#30797, #G_stored#30828, #frontier#30637, #frontier_alt#30661, #unvisited_alt#30677, #unvisited_in_dense#30680, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Scalar{0, Int64}(0)
        v1 = Finch.Scalar{0, Int64}(0)
        v2 = Finch.Scalar{0, Int64}(0)
        v3 = Finch.Scalar{0, Int64}(0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0, Int64}(0)
        v7 = Finch.Scalar{0, Int64}(0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Scalar{0.0, Float64}(0.0)
        v16 = Finch.Scalar{0.0, Float64}(0.0)
        v17 = Finch.Scalar{0.0, Float64}(0.0)
        v18 = Finch.Scalar{0.0, Float64}(0.0)
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v22 = Finch.Scalar{false, Bool}(false)
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v24 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v27 = Finch.Scalar{0, Int64}(0)
        v28 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v29 = Finch.Scalar{0, Int64}(0)
        v30 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v31 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v32 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v33 = Finch.Scalar{0.0, Float64}(0.0)
        v34 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_8eb542e5845f420a8840c1467b4e9b90_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34)
        v33[] := min(((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)) * max(min(v4[],v5[]),1)),(v6[] * v7[]))
        v34[] := (v33[] > (0.04 * (v6[] * v7[])))
        return v8,v9,v10,v11,v12,v13,v34,v14,v15,v16,v4,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32
    end
end)

function kernel_8eb542e5845f420a8840c1467b4e9b90(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v29, v30, v31, v32, v33, v34)
    glam_s_v0 = Finch.Scalar{0, Int64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0, Int64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0, Int64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0, Int64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0, Int64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v15 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v15))
    glam_s_v16 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v16))
    glam_s_v17 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v17))
    glam_s_v18 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v18))
    glam_s_v22 = Finch.Scalar{false, Bool}(glam_scalar_value(v22))
    glam_s_v27 = Finch.Scalar{0, Int64}(glam_scalar_value(v27))
    glam_s_v29 = Finch.Scalar{0, Int64}(glam_scalar_value(v29))
    glam_s_v33 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v33))
    glam_s_v34 = Finch.Scalar{false, Bool}(glam_scalar_value(v34))
    glam_results = kernel_8eb542e5845f420a8840c1467b4e9b90_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, glam_s_v15, glam_s_v16, glam_s_v17, glam_s_v18, v19, v20, v21, glam_s_v22, v23, v24, v25, v26, glam_s_v27, v28, glam_s_v29, v30, v31, v32, glam_s_v33, glam_s_v34)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v16, glam_s_v16)
    glam_scalar_store!(v17, glam_s_v17)
    glam_scalar_store!(v18, glam_s_v18)
    glam_scalar_store!(v22, glam_s_v22)
    glam_scalar_store!(v27, glam_s_v27)
    glam_scalar_store!(v29, glam_s_v29)
    glam_scalar_store!(v33, glam_s_v33)
    glam_scalar_store!(v34, glam_s_v34)
    return map(x -> x === glam_s_v34 ? v34 : x === glam_s_v33 ? v33 : x === glam_s_v29 ? v29 : x === glam_s_v27 ? v27 : x === glam_s_v22 ? v22 : x === glam_s_v18 ? v18 : x === glam_s_v17 ? v17 : x === glam_s_v16 ? v16 : x === glam_s_v15 ? v15 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 32
# arguments: #frontier_alt#30661 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#30677 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#30648_stored#30656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30753 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30783 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30844 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#30648 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30653 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30737 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30767 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30828 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30637 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_dense#30680 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30637_alt#30725 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ###frontier#30637_alt#30725_nnz_count#30729 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#30648_stored#30656, ##G_T#30648_stored#30753, ##G_T#30648_stored#30783, ##G_T#30648_stored#30813, ##G_T#30648_stored#30844, ##frontier#30637_alt#30725, #G_T#30648, #G_stored#30653, #G_stored#30737, #G_stored#30767, #G_stored#30797, #G_stored#30828, #frontier#30637, #frontier_alt#30661, #unvisited_alt#30677, #unvisited_in_dense#30680, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ###frontier#30637_alt#30725_nnz_count#30729
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Scalar{false, Bool}(false)
        v16 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v19 = Finch.Scalar{0, Int64}(0)
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v21 = Finch.Scalar{0, Int64}(0)
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v26 = Finch.Scalar{0, Int64}(0)
        v27 = 1
        v28 = 1
        v30 = 1
    Finch.@finch_kernel function kernel_f81092c2cd3a49918a42b1997eaee788_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v30)
        v25 .= 0.0
        for v54 = 1:v27
            for v55 = 1:v28
                let v56 = v0[v55,v54]
                    if !isequal(v56,0.0)
                        for v57 = 1:v30
                            v25[v57,v54] += ((v56 * v1[v57,v55]) * v2[Finch.follow(v57),v54])
                        end
                    end
                end
            end
        end
        v26 .= 0
        for v58 = 1:v27
            for v59 = 1:v30
                v26[] += !isequal(v25[v59,v58],0.0)
            end
        end
        return v3,v4,v5,v6,v7,v25,v8,v9,v10,v11,v12,v13,v14,v0,v2,v15,v1,v16,v17,v18,v19,v20,v21,v22,v23,v24,v26
    end
end)

function kernel_f81092c2cd3a49918a42b1997eaee788(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v30)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v15 = Finch.Scalar{false, Bool}(glam_scalar_value(v15))
    glam_s_v19 = Finch.Scalar{0, Int64}(glam_scalar_value(v19))
    glam_s_v21 = Finch.Scalar{0, Int64}(glam_scalar_value(v21))
    glam_s_v26 = Finch.Scalar{0, Int64}(glam_scalar_value(v26))
    glam_results = kernel_f81092c2cd3a49918a42b1997eaee788_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, glam_s_v15, v16, v17, v18, glam_s_v19, v20, glam_s_v21, v22, v23, v24, v25, glam_s_v26, v27, v28, v30)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v19, glam_s_v19)
    glam_scalar_store!(v21, glam_s_v21)
    glam_scalar_store!(v26, glam_s_v26)
    return map(x -> x === glam_s_v26 ? v26 : x === glam_s_v21 ? v21 : x === glam_s_v19 ? v19 : x === glam_s_v15 ? v15 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 33
# arguments: ###frontier#30637_alt#30725_stored#30770 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#30637_alt#30725_stored#30771 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#30637_alt#30725_size#30772 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#30637_alt#30725_size#30773 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#30648_stored#30656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30753 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30783 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30844 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30637_alt#30725 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30648 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30653 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30737 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30767 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30828 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30637 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30661 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30677 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30680 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30637_use_dense#30760 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#30637_to_sparse#30774 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30648_stored#30656, ##G_T#30648_stored#30753, ##G_T#30648_stored#30783, ##G_T#30648_stored#30813, ##G_T#30648_stored#30844, ##frontier#30637_alt#30725, ##frontier#30637_to_sparse#30774, ##frontier#30637_use_dense#30760, #G_T#30648, #G_stored#30653, #G_stored#30737, #G_stored#30767, #G_stored#30797, #G_stored#30828, #frontier#30637, #frontier_alt#30661, #unvisited_alt#30677, #unvisited_in_dense#30680, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_a4032713d5d746f0bd77336af8827188

# block kernel 34
# arguments: ##frontier#30637_alt#30725 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#30648_stored#30656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30753 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30783 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30844 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30637_use_dense#30760 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#30648 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30653 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30737 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30767 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30828 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#30661 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30677 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30680 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#30637 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#30648_stored#30656, ##G_T#30648_stored#30753, ##G_T#30648_stored#30783, ##G_T#30648_stored#30813, ##G_T#30648_stored#30844, ##frontier#30637_alt#30725, ##frontier#30637_use_dense#30760, #G_T#30648, #G_stored#30653, #G_stored#30737, #G_stored#30767, #G_stored#30797, #G_stored#30828, #frontier#30637, #frontier_alt#30661, #unvisited_alt#30677, #unvisited_in_dense#30680, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_6bed718f9f994368b4315db028886e26

# block kernel 35
# arguments: #frontier_alt#30661 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#30677 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#30648_stored#30656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30753 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30783 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30844 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30637_alt#30725 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30637_use_dense#30760 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#30648 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30653 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30737 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30767 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30828 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_in_dense#30680 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#30637 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#30648_stored#30656, ##G_T#30648_stored#30753, ##G_T#30648_stored#30783, ##G_T#30648_stored#30813, ##G_T#30648_stored#30844, ##frontier#30637_alt#30725, ##frontier#30637_use_dense#30760, #G_T#30648, #G_stored#30653, #G_stored#30737, #G_stored#30767, #G_stored#30797, #G_stored#30828, #frontier#30637, #frontier_alt#30661, #unvisited_alt#30677, #unvisited_in_dense#30680, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v9 = Finch.Scalar{false, Bool}(false)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Scalar{0.0, Float64}(0.0)
        v16 = Finch.Scalar{false, Bool}(false)
        v17 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v20 = Finch.Scalar{0, Int64}(0)
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v22 = Finch.Scalar{0, Int64}(0)
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v27 = 1
        v28 = 1
        v30 = 1
    Finch.@finch_kernel function kernel_767e3f7021fc4bec8a3477342ca3bc01_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v30)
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

function kernel_767e3f7021fc4bec8a3477342ca3bc01(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v30)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v9 = Finch.Scalar{false, Bool}(glam_scalar_value(v9))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v15))
    glam_s_v16 = Finch.Scalar{false, Bool}(glam_scalar_value(v16))
    glam_s_v20 = Finch.Scalar{0, Int64}(glam_scalar_value(v20))
    glam_s_v22 = Finch.Scalar{0, Int64}(glam_scalar_value(v22))
    glam_results = kernel_767e3f7021fc4bec8a3477342ca3bc01_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, glam_s_v16, v17, v18, v19, glam_s_v20, v21, glam_s_v22, v23, v24, v25, v26, v27, v28, v30)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v16, glam_s_v16)
    glam_scalar_store!(v20, glam_s_v20)
    glam_scalar_store!(v22, glam_s_v22)
    return map(x -> x === glam_s_v22 ? v22 : x === glam_s_v20 ? v20 : x === glam_s_v16 ? v16 : x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v9 ? v9 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 36
# arguments: ##frontier#30637_use_dense#30760 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#30648_stored#30656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30753 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30783 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30844 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30637_alt#30725 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30648 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30653 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30737 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30767 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30828 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30637 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30661 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30677 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30680 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30637_in_dense#30728 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30648_stored#30656, ##G_T#30648_stored#30753, ##G_T#30648_stored#30783, ##G_T#30648_stored#30813, ##G_T#30648_stored#30844, ##frontier#30637_alt#30725, ##frontier#30637_in_dense#30728, #G_T#30648, #G_stored#30653, #G_stored#30737, #G_stored#30767, #G_stored#30797, #G_stored#30828, #frontier#30637, #frontier_alt#30661, #unvisited_alt#30677, #unvisited_in_dense#30680, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_9a4d84268eaf4034ad0664b56fc70833

# block kernel 37
# arguments: ##frontier_alt#30661_size#30778 :: FiberTensorFType(ElementLevelFType(fv=0)), ##unvisited_alt#30677_size#30779 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#30648_size#30780 :: FiberTensorFType(ElementLevelFType(fv=0)), ##unvisited_alt#30677_stored#30781 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#30661_size#30782 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#30648_stored#30783 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#30637_alt#30725_size#30776 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#30637_alt#30725_size#30777 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#30648_stored#30656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30753 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30844 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30637_alt#30725 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30648 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30653 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30737 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30767 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30828 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30637 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30661 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30677 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30680 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30637_est#30784 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30637_use_dense#30775 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30648_stored#30656, ##G_T#30648_stored#30753, ##G_T#30648_stored#30783, ##G_T#30648_stored#30813, ##G_T#30648_stored#30844, ##frontier#30637_alt#30725, ##frontier#30637_use_dense#30775, #G_T#30648, #G_stored#30653, #G_stored#30737, #G_stored#30767, #G_stored#30797, #G_stored#30828, #frontier#30637, #frontier_alt#30661, #unvisited_alt#30677, #unvisited_in_dense#30680, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Scalar{0, Int64}(0)
        v1 = Finch.Scalar{0, Int64}(0)
        v2 = Finch.Scalar{0, Int64}(0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0, Int64}(0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0, Int64}(0)
        v7 = Finch.Scalar{0, Int64}(0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Scalar{0.0, Float64}(0.0)
        v16 = Finch.Scalar{0.0, Float64}(0.0)
        v17 = Finch.Scalar{0.0, Float64}(0.0)
        v18 = Finch.Scalar{0.0, Float64}(0.0)
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v22 = Finch.Scalar{false, Bool}(false)
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v24 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v27 = Finch.Scalar{0, Int64}(0)
        v28 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v29 = Finch.Scalar{0, Int64}(0)
        v30 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v31 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v32 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v33 = Finch.Scalar{0.0, Float64}(0.0)
        v34 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_810d148355164740836fd76814a24699_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34)
        v33[] := min(((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)) * max(min(min(v4[],v5[]),(v4[] / max(max(v4[],v5[]),1))),1)),(v6[] * v7[]))
        v34[] := (v33[] > (0.04 * (v6[] * v7[])))
        return v8,v9,v5,v10,v11,v12,v34,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32
    end
end)

function kernel_810d148355164740836fd76814a24699(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v29, v30, v31, v32, v33, v34)
    glam_s_v0 = Finch.Scalar{0, Int64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0, Int64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0, Int64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0, Int64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0, Int64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v15))
    glam_s_v16 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v16))
    glam_s_v17 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v17))
    glam_s_v18 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v18))
    glam_s_v22 = Finch.Scalar{false, Bool}(glam_scalar_value(v22))
    glam_s_v27 = Finch.Scalar{0, Int64}(glam_scalar_value(v27))
    glam_s_v29 = Finch.Scalar{0, Int64}(glam_scalar_value(v29))
    glam_s_v33 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v33))
    glam_s_v34 = Finch.Scalar{false, Bool}(glam_scalar_value(v34))
    glam_results = kernel_810d148355164740836fd76814a24699_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, v12, v13, glam_s_v14, glam_s_v15, glam_s_v16, glam_s_v17, glam_s_v18, v19, v20, v21, glam_s_v22, v23, v24, v25, v26, glam_s_v27, v28, glam_s_v29, v30, v31, v32, glam_s_v33, glam_s_v34)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v16, glam_s_v16)
    glam_scalar_store!(v17, glam_s_v17)
    glam_scalar_store!(v18, glam_s_v18)
    glam_scalar_store!(v22, glam_s_v22)
    glam_scalar_store!(v27, glam_s_v27)
    glam_scalar_store!(v29, glam_s_v29)
    glam_scalar_store!(v33, glam_s_v33)
    glam_scalar_store!(v34, glam_s_v34)
    return map(x -> x === glam_s_v34 ? v34 : x === glam_s_v33 ? v33 : x === glam_s_v29 ? v29 : x === glam_s_v27 ? v27 : x === glam_s_v22 ? v22 : x === glam_s_v18 ? v18 : x === glam_s_v17 ? v17 : x === glam_s_v16 ? v16 : x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 38
# arguments: #frontier_alt#30661 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30648 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#30677 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#30648_stored#30656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30753 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30783 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30844 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30653 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30737 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30767 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30828 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30637 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_dense#30680 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30637_alt#30725 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ###frontier#30637_alt#30725_nnz_count#30729 :: FiberTensorFType(ElementLevelFType(fv=0)), #short_circuit#34187 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64)
# produces: ##G_T#30648_stored#30656, ##G_T#30648_stored#30753, ##G_T#30648_stored#30783, ##G_T#30648_stored#30813, ##G_T#30648_stored#30844, ##frontier#30637_alt#30725, #G_T#30648, #G_stored#30653, #G_stored#30737, #G_stored#30767, #G_stored#30797, #G_stored#30828, #frontier#30637, #frontier_alt#30661, #unvisited_alt#30677, #unvisited_in_dense#30680, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ###frontier#30637_alt#30725_nnz_count#30729
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Scalar{false, Bool}(false)
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v19 = Finch.Scalar{0, Int64}(0)
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v21 = Finch.Scalar{0, Int64}(0)
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v26 = Finch.Scalar{0, Int64}(0)
        v27 = Finch.ShortCircuitScalar{0.0, Float64}()
        v28 = 1
        v29 = 1
        v30 = 1
    Finch.@finch_kernel function kernel_b97cc2d73ff14b3ca85f61bff7d45c78_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30)
        v25 .= 0.0
        v26 .= 0
        for v55 = 1:v28
            for v56 = 1:v30
                let v57 = v2[v56,v55]
                    if !isequal(v57,false)
                        v27 .= 0.0
                        for v58 = 1:v29
                            v27[] += ((v0[v58,v55] * v1[v58,v56]) * v57)
                        end
                        v25[v56,v55] += v27[]
                        v26[] += !isequal(v27[],0.0)
                    end
                end
            end
        end
        return v3,v4,v5,v6,v7,v25,v1,v8,v9,v10,v11,v12,v13,v0,v2,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v26
    end
end)

function kernel_b97cc2d73ff14b3ca85f61bff7d45c78(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v29, v30)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v14 = Finch.Scalar{false, Bool}(glam_scalar_value(v14))
    glam_s_v19 = Finch.Scalar{0, Int64}(glam_scalar_value(v19))
    glam_s_v21 = Finch.Scalar{0, Int64}(glam_scalar_value(v21))
    glam_s_v26 = Finch.Scalar{0, Int64}(glam_scalar_value(v26))
    glam_results = kernel_b97cc2d73ff14b3ca85f61bff7d45c78_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, glam_s_v14, v15, v16, v17, v18, glam_s_v19, v20, glam_s_v21, v22, v23, v24, v25, glam_s_v26, v27, v28, v29, v30)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v19, glam_s_v19)
    glam_scalar_store!(v21, glam_s_v21)
    glam_scalar_store!(v26, glam_s_v26)
    return map(x -> x === glam_s_v26 ? v26 : x === glam_s_v21 ? v21 : x === glam_s_v19 ? v19 : x === glam_s_v14 ? v14 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 39
# arguments: ###frontier#30637_alt#30725_stored#30785 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#30637_alt#30725_stored#30786 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#30637_alt#30725_size#30787 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#30637_alt#30725_size#30788 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#30648_stored#30656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30753 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30783 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30844 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30637_alt#30725 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30648 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30653 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30737 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30767 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30828 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30637 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30661 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30677 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30680 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30637_use_dense#30775 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#30637_to_sparse#30789 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30648_stored#30656, ##G_T#30648_stored#30753, ##G_T#30648_stored#30783, ##G_T#30648_stored#30813, ##G_T#30648_stored#30844, ##frontier#30637_alt#30725, ##frontier#30637_to_sparse#30789, ##frontier#30637_use_dense#30775, #G_T#30648, #G_stored#30653, #G_stored#30737, #G_stored#30767, #G_stored#30797, #G_stored#30828, #frontier#30637, #frontier_alt#30661, #unvisited_alt#30677, #unvisited_in_dense#30680, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_a4032713d5d746f0bd77336af8827188

# block kernel 40
# arguments: ##frontier#30637_alt#30725 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#30648_stored#30656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30753 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30783 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30844 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30637_use_dense#30775 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#30648 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30653 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30737 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30767 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30828 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#30661 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30677 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30680 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#30637 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#30648_stored#30656, ##G_T#30648_stored#30753, ##G_T#30648_stored#30783, ##G_T#30648_stored#30813, ##G_T#30648_stored#30844, ##frontier#30637_alt#30725, ##frontier#30637_use_dense#30775, #G_T#30648, #G_stored#30653, #G_stored#30737, #G_stored#30767, #G_stored#30797, #G_stored#30828, #frontier#30637, #frontier_alt#30661, #unvisited_alt#30677, #unvisited_in_dense#30680, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_6bed718f9f994368b4315db028886e26

# block kernel 41
# arguments: #frontier_alt#30661 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30648 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#30677 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#30648_stored#30656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30753 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30783 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30844 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30637_alt#30725 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30637_use_dense#30775 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#30653 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30737 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30767 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30828 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_in_dense#30680 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#30637 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #short_circuit#34274 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64)
# produces: ##G_T#30648_stored#30656, ##G_T#30648_stored#30753, ##G_T#30648_stored#30783, ##G_T#30648_stored#30813, ##G_T#30648_stored#30844, ##frontier#30637_alt#30725, ##frontier#30637_use_dense#30775, #G_T#30648, #G_stored#30653, #G_stored#30737, #G_stored#30767, #G_stored#30797, #G_stored#30828, #frontier#30637, #frontier_alt#30661, #unvisited_alt#30677, #unvisited_in_dense#30680, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v9 = Finch.Scalar{false, Bool}(false)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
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
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v27 = Finch.ShortCircuitScalar{0.0, Float64}()
        v28 = 1
        v29 = 1
        v30 = 1
    Finch.@finch_kernel function kernel_ebfb343770cc4f68b6be61a6be47d10f_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30)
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

function kernel_ebfb343770cc4f68b6be61a6be47d10f(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v29, v30)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v9 = Finch.Scalar{false, Bool}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{false, Bool}(glam_scalar_value(v15))
    glam_s_v20 = Finch.Scalar{0, Int64}(glam_scalar_value(v20))
    glam_s_v22 = Finch.Scalar{0, Int64}(glam_scalar_value(v22))
    glam_results = kernel_ebfb343770cc4f68b6be61a6be47d10f_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, v16, v17, v18, v19, glam_s_v20, v21, glam_s_v22, v23, v24, v25, v26, v27, v28, v29, v30)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v20, glam_s_v20)
    glam_scalar_store!(v22, glam_s_v22)
    return map(x -> x === glam_s_v22 ? v22 : x === glam_s_v20 ? v20 : x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 42
# arguments: ##frontier#30637_use_dense#30775 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#30648_stored#30656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30753 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30783 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30844 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30637_alt#30725 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30648 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30653 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30737 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30767 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30828 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30637 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30661 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30677 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30680 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30637_in_dense#30728 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30648_stored#30656, ##G_T#30648_stored#30753, ##G_T#30648_stored#30783, ##G_T#30648_stored#30813, ##G_T#30648_stored#30844, ##frontier#30637_alt#30725, ##frontier#30637_in_dense#30728, #G_T#30648, #G_stored#30653, #G_stored#30737, #G_stored#30767, #G_stored#30797, #G_stored#30828, #frontier#30637, #frontier_alt#30661, #unvisited_alt#30677, #unvisited_in_dense#30680, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_9a4d84268eaf4034ad0664b56fc70833

# block kernel 43
# arguments: d :: FiberTensorFType(ElementLevelFType(fv=0)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#30648_stored#30656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30753 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30783 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30844 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30637_alt#30725 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30648 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30653 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30737 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30767 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30828 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30637 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30661 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30677 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30680 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #init_arg#30644 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#30648_stored#30656, ##G_T#30648_stored#30753, ##G_T#30648_stored#30783, ##G_T#30648_stored#30813, ##G_T#30648_stored#30844, ##frontier#30637_alt#30725, #G_T#30648, #G_stored#30653, #G_stored#30737, #G_stored#30767, #G_stored#30797, #G_stored#30828, #frontier#30637, #frontier_alt#30661, #unvisited_alt#30677, #unvisited_in_dense#30680, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Scalar{0, Int64}(0)
        v1 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Scalar{false, Bool}(false)
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v22 = Finch.Scalar{0, Int64}(0)
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v26 = Finch.Scalar{0, Int64}(0)
        v30 = 1
        v31 = 1
    Finch.@finch_kernel function kernel_dd8c6b42637e4edfa668123c6e40fb48_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v30,v31)
        v26[] := (v0[] - 1)
        for v54 = 1:v30
            for v55 = 1:v31
                let v56 = v2[v55,v54]
                    if !isequal((v56 > 0.0),false)
                        v1[v55,v54,identity(v26[] + 1)] <<Finch.initwrite(false)>>= (v56 > 0.0)
                    end
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v1,v20,v21,v0,v2,v22,v23,v24,v25
    end
end)

function kernel_dd8c6b42637e4edfa668123c6e40fb48(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v30, v31)
    glam_s_v0 = Finch.Scalar{0, Int64}(glam_scalar_value(v0))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v18 = Finch.Scalar{false, Bool}(glam_scalar_value(v18))
    glam_s_v22 = Finch.Scalar{0, Int64}(glam_scalar_value(v22))
    glam_s_v26 = Finch.Scalar{0, Int64}(glam_scalar_value(v26))
    glam_results = kernel_dd8c6b42637e4edfa668123c6e40fb48_scalars(glam_s_v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, v16, v17, glam_s_v18, v19, v20, v21, glam_s_v22, v23, v24, v25, glam_s_v26, v30, v31)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v18, glam_s_v18)
    glam_scalar_store!(v22, glam_s_v22)
    glam_scalar_store!(v26, glam_s_v26)
    return map(x -> x === glam_s_v26 ? v26 : x === glam_s_v22 ? v22 : x === glam_s_v18 ? v18 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 44
# arguments: #unvisited_stored#30706 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#30707 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#30704 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#30705 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#30648_stored#30656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30753 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30783 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30844 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30637_alt#30725 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30648 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30653 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30737 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30767 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30828 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30637 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30661 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30677 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_est#30708 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_use_dense#30703 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30648_stored#30656, ##G_T#30648_stored#30753, ##G_T#30648_stored#30783, ##G_T#30648_stored#30813, ##G_T#30648_stored#30844, ##frontier#30637_alt#30725, #G_T#30648, #G_stored#30653, #G_stored#30737, #G_stored#30767, #G_stored#30797, #G_stored#30828, #frontier#30637, #frontier_alt#30661, #unvisited_alt#30677, #unvisited_use_dense#30703, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_4c884e50ae804959a654aa1a6632baad

# block kernel 45
# arguments: paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#30648_stored#30656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30753 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30783 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30844 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30637_alt#30725 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30648 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30653 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30737 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30767 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30828 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30637 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30661 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30677 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_nnz_count#30681 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_nnz_delta#34788 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#30648_stored#30656, ##G_T#30648_stored#30753, ##G_T#30648_stored#30783, ##G_T#30648_stored#30813, ##G_T#30648_stored#30844, ##frontier#30637_alt#30725, #G_T#30648, #G_stored#30653, #G_stored#30737, #G_stored#30767, #G_stored#30797, #G_stored#30828, #frontier#30637, #frontier_alt#30661, #unvisited_alt#30677, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, #unvisited_nnz_count#30681
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v22 = Finch.Scalar{0, Int64}(0)
        v23 = Finch.Scalar{0, Int64}(0)
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v25 = Finch.Scalar{0, Int64}(0)
        v26 = Finch.Scalar{0, Int64}(0)
        v27 = 1
        v28 = 1
    Finch.@finch_kernel function kernel_8172e36f45a942e48d932256d695e01d_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28)
        v26 .= 0
        for v54 = 1:v27
            for v55 = 1:v28
                let v56 = v1[v55,v54]
                    v0[v55,v54] += v56
                    v26[] += Finch.and(v2[v55,v54],!(isequal(v56,0.0)))
                end
            end
        end
        v25[] += -(v26[])
        for v57 = 1:v27
            for v58 = 1:v28
                v2[v58,v57] &= isequal(v1[v58,v57],0.0)
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v1,v23,v0,v2,v24,v25
    end
end)

function kernel_8172e36f45a942e48d932256d695e01d(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v22 = Finch.Scalar{0, Int64}(glam_scalar_value(v22))
    glam_s_v23 = Finch.Scalar{0, Int64}(glam_scalar_value(v23))
    glam_s_v25 = Finch.Scalar{0, Int64}(glam_scalar_value(v25))
    glam_s_v26 = Finch.Scalar{0, Int64}(glam_scalar_value(v26))
    glam_results = kernel_8172e36f45a942e48d932256d695e01d_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, v16, v17, v18, v19, v20, v21, glam_s_v22, glam_s_v23, v24, glam_s_v25, glam_s_v26, v27, v28)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v22, glam_s_v22)
    glam_scalar_store!(v23, glam_s_v23)
    glam_scalar_store!(v25, glam_s_v25)
    glam_scalar_store!(v26, glam_s_v26)
    return map(x -> x === glam_s_v26 ? v26 : x === glam_s_v25 ? v25 : x === glam_s_v23 ? v23 : x === glam_s_v22 ? v22 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 46
# arguments: #unvisited_stored#30709 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#30710 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#30711 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#30712 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#30648_stored#30656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30753 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30783 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30844 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30637_alt#30725 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30648 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30653 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30737 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30767 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30828 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30637 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30661 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30677 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#30703 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_to_sparse#30713 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30648_stored#30656, ##G_T#30648_stored#30753, ##G_T#30648_stored#30783, ##G_T#30648_stored#30813, ##G_T#30648_stored#30844, ##frontier#30637_alt#30725, #G_T#30648, #G_stored#30653, #G_stored#30737, #G_stored#30767, #G_stored#30797, #G_stored#30828, #frontier#30637, #frontier_alt#30661, #unvisited_alt#30677, #unvisited_to_sparse#30713, #unvisited_use_dense#30703, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_ac316c8f73f54f12963d3a4063407a16

# block kernel 47
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#30648_stored#30656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30753 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30783 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30844 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30637_alt#30725 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30648 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30653 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30737 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30767 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30828 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30637 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30661 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#30703 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30677 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#30648_stored#30656, ##G_T#30648_stored#30753, ##G_T#30648_stored#30783, ##G_T#30648_stored#30813, ##G_T#30648_stored#30844, ##frontier#30637_alt#30725, #G_T#30648, #G_stored#30653, #G_stored#30737, #G_stored#30767, #G_stored#30797, #G_stored#30828, #frontier#30637, #frontier_alt#30661, #unvisited_alt#30677, #unvisited_use_dense#30703, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_2bb8316023394d038333745d08caa9a9

# block kernel 48
# arguments: paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#30648_stored#30656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30753 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30783 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30844 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30637_alt#30725 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30648 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30653 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30737 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30767 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30828 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30637 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30661 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#30703 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30677 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#30648_stored#30656, ##G_T#30648_stored#30753, ##G_T#30648_stored#30783, ##G_T#30648_stored#30813, ##G_T#30648_stored#30844, ##frontier#30637_alt#30725, #G_T#30648, #G_stored#30653, #G_stored#30737, #G_stored#30767, #G_stored#30797, #G_stored#30828, #frontier#30637, #frontier_alt#30661, #unvisited_alt#30677, #unvisited_use_dense#30703, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v17 = Finch.Scalar{false, Bool}(false)
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v22 = Finch.Scalar{0, Int64}(0)
        v23 = Finch.Scalar{0, Int64}(0)
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v26 = 1
        v27 = 1
    Finch.@finch_kernel function kernel_e213b7ea243949628cc453ebe8d5b8f8_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27)
        v25 .= false
        for v53 = 1:v26
            for v54 = 1:v27
                let v55 = v2[v54,v53]
                    let v56 = v1[v54,v53]
                        v0[v54,v53] += v56
                        if !isequal(Finch.and(v55,isequal(v56,0.0)),false)
                            v25[v54,v53] <<Finch.initwrite(false)>>= Finch.and(v55,isequal(v56,0.0))
                        end
                    end
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v25,v17,v18,v19,v20,v21,v22,v1,v23,v0,v2,v24
    end
end)

function kernel_e213b7ea243949628cc453ebe8d5b8f8(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v17 = Finch.Scalar{false, Bool}(glam_scalar_value(v17))
    glam_s_v22 = Finch.Scalar{0, Int64}(glam_scalar_value(v22))
    glam_s_v23 = Finch.Scalar{0, Int64}(glam_scalar_value(v23))
    glam_results = kernel_e213b7ea243949628cc453ebe8d5b8f8_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, v16, glam_s_v17, v18, v19, v20, v21, glam_s_v22, glam_s_v23, v24, v25, v26, v27)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v17, glam_s_v17)
    glam_scalar_store!(v22, glam_s_v22)
    glam_scalar_store!(v23, glam_s_v23)
    return map(x -> x === glam_s_v23 ? v23 : x === glam_s_v22 ? v22 : x === glam_s_v17 ? v17 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 49
# arguments: ##unvisited_alt#30677_stored#30716 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##unvisited_alt#30677_stored#30717 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#30714 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#30715 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#30648_stored#30656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30753 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30783 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30844 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30637_alt#30725 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30648 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30653 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30737 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30767 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30828 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30637 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30661 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30677 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_est#30718 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_use_dense#30703 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30648_stored#30656, ##G_T#30648_stored#30753, ##G_T#30648_stored#30783, ##G_T#30648_stored#30813, ##G_T#30648_stored#30844, ##frontier#30637_alt#30725, #G_T#30648, #G_stored#30653, #G_stored#30737, #G_stored#30767, #G_stored#30797, #G_stored#30828, #frontier#30637, #frontier_alt#30661, #unvisited_alt#30677, #unvisited_use_dense#30703, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_4c884e50ae804959a654aa1a6632baad

# block kernel 50
# arguments: paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30677 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#30648_stored#30656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30753 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30783 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30844 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30637_alt#30725 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30648 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30653 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30737 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30767 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30828 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30637 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30661 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #unvisited_nnz_count#30681 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#30648_stored#30656, ##G_T#30648_stored#30753, ##G_T#30648_stored#30783, ##G_T#30648_stored#30813, ##G_T#30648_stored#30844, ##frontier#30637_alt#30725, #G_T#30648, #G_stored#30653, #G_stored#30737, #G_stored#30767, #G_stored#30797, #G_stored#30828, #frontier#30637, #frontier_alt#30661, #unvisited_alt#30677, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, #unvisited_nnz_count#30681
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v21 = Finch.Scalar{0, Int64}(0)
        v22 = Finch.Scalar{0, Int64}(0)
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v25 = Finch.Scalar{0, Int64}(0)
        v26 = 1
        v27 = 1
    Finch.@finch_kernel function kernel_0cfc82af4a944fffb1fb8e70b9bb2310_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27)
        v24 .= false
        v25 .= 0
        for v53 = 1:v26
            for v54 = 1:v27
                let v55 = v2[v54,v53]
                    let v56 = v1[v54,v53]
                        v0[v54,v53] += v56
                        v24[v54,v53] <<Finch.initwrite(false)>>= Finch.and(v55,isequal(v56,0.0))
                        v25[] += !isequal(Finch.and(v55,isequal(v56,0.0)),false)
                    end
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v2,v17,v18,v19,v20,v21,v1,v22,v0,v24,v23,v25
    end
end)

function kernel_0cfc82af4a944fffb1fb8e70b9bb2310(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v21 = Finch.Scalar{0, Int64}(glam_scalar_value(v21))
    glam_s_v22 = Finch.Scalar{0, Int64}(glam_scalar_value(v22))
    glam_s_v25 = Finch.Scalar{0, Int64}(glam_scalar_value(v25))
    glam_results = kernel_0cfc82af4a944fffb1fb8e70b9bb2310_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, v16, v17, v18, v19, v20, glam_s_v21, glam_s_v22, v23, v24, glam_s_v25, v26, v27)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v21, glam_s_v21)
    glam_scalar_store!(v22, glam_s_v22)
    glam_scalar_store!(v25, glam_s_v25)
    return map(x -> x === glam_s_v25 ? v25 : x === glam_s_v22 ? v22 : x === glam_s_v21 ? v21 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 51
# arguments: #unvisited_stored#30719 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#30720 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#30721 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#30722 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#30648_stored#30656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30753 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30783 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30844 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30637_alt#30725 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30648 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30653 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30737 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30767 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30828 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30637 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30661 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30677 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#30703 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_to_sparse#30723 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30648_stored#30656, ##G_T#30648_stored#30753, ##G_T#30648_stored#30783, ##G_T#30648_stored#30813, ##G_T#30648_stored#30844, ##frontier#30637_alt#30725, #G_T#30648, #G_stored#30653, #G_stored#30737, #G_stored#30767, #G_stored#30797, #G_stored#30828, #frontier#30637, #frontier_alt#30661, #unvisited_alt#30677, #unvisited_to_sparse#30723, #unvisited_use_dense#30703, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_ac316c8f73f54f12963d3a4063407a16

# block kernel 52
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#30648_stored#30656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30753 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30783 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30844 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30637_alt#30725 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30648 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30653 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30737 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30767 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30828 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30637 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30661 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#30703 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30677 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#30648_stored#30656, ##G_T#30648_stored#30753, ##G_T#30648_stored#30783, ##G_T#30648_stored#30813, ##G_T#30648_stored#30844, ##frontier#30637_alt#30725, #G_T#30648, #G_stored#30653, #G_stored#30737, #G_stored#30767, #G_stored#30797, #G_stored#30828, #frontier#30637, #frontier_alt#30661, #unvisited_alt#30677, #unvisited_use_dense#30703, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_2bb8316023394d038333745d08caa9a9

# block kernel 53
# arguments: paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30677 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#30648_stored#30656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30753 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30783 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30844 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30637_alt#30725 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30648 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30653 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30737 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30767 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30828 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30637 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30661 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#30703 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#30648_stored#30656, ##G_T#30648_stored#30753, ##G_T#30648_stored#30783, ##G_T#30648_stored#30813, ##G_T#30648_stored#30844, ##frontier#30637_alt#30725, #G_T#30648, #G_stored#30653, #G_stored#30737, #G_stored#30767, #G_stored#30797, #G_stored#30828, #frontier#30637, #frontier_alt#30661, #unvisited_alt#30677, #unvisited_use_dense#30703, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v17 = Finch.Scalar{false, Bool}(false)
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v22 = Finch.Scalar{0, Int64}(0)
        v23 = Finch.Scalar{0, Int64}(0)
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v26 = 1
        v27 = 1
    Finch.@finch_kernel function kernel_b41eae221c264e87adc3c7f31c0d05a3_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27)
        for v53 = 1:v26
            for v54 = 1:v27
                let v55 = v1[v54,v53]
                    v0[v54,v53] += v55
                    v2[v54,v53] &= isequal(v55,0.0)
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v2,v17,v18,v19,v20,v21,v22,v1,v23,v0,v24,v25
    end
end)

function kernel_b41eae221c264e87adc3c7f31c0d05a3(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v17 = Finch.Scalar{false, Bool}(glam_scalar_value(v17))
    glam_s_v22 = Finch.Scalar{0, Int64}(glam_scalar_value(v22))
    glam_s_v23 = Finch.Scalar{0, Int64}(glam_scalar_value(v23))
    glam_results = kernel_b41eae221c264e87adc3c7f31c0d05a3_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, v16, glam_s_v17, v18, v19, v20, v21, glam_s_v22, glam_s_v23, v24, v25, v26, v27)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v17, glam_s_v17)
    glam_scalar_store!(v22, glam_s_v22)
    glam_scalar_store!(v23, glam_s_v23)
    return map(x -> x === glam_s_v23 ? v23 : x === glam_s_v22 ? v22 : x === glam_s_v17 ? v17 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 54
# arguments: #unvisited_use_dense#30703 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#30648_stored#30656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30753 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30783 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30844 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30637_alt#30725 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30648 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30653 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30737 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30767 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30828 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30637 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30661 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30677 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_dense#30680 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30648_stored#30656, ##G_T#30648_stored#30753, ##G_T#30648_stored#30783, ##G_T#30648_stored#30813, ##G_T#30648_stored#30844, ##frontier#30637_alt#30725, #G_T#30648, #G_stored#30653, #G_stored#30737, #G_stored#30767, #G_stored#30797, #G_stored#30828, #frontier#30637, #frontier_alt#30661, #unvisited_alt#30677, #unvisited_in_dense#30680, #unvisited_use_dense#30703, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_0ae65714dfa34309ad2e4320e14deba1

# block kernel 55
# arguments: #frontier_stored#30649 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#30650 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_stored#30651 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_size#30652 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#30653 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#30654 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_size#30655 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#30648_stored#30656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_size#30657 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#30648_stored#30753 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30783 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30844 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30637_alt#30725 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30648 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30737 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30767 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30828 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30637 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30661 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30677 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30680 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #push_pull_cost#30658 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#30659 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#30660 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30648_stored#30656, ##G_T#30648_stored#30753, ##G_T#30648_stored#30783, ##G_T#30648_stored#30813, ##G_T#30648_stored#30844, ##frontier#30637_alt#30725, #G_T#30648, #G_stored#30653, #G_stored#30737, #G_stored#30767, #G_stored#30797, #G_stored#30828, #frontier#30637, #frontier_alt#30661, #push_pull_condition#30660, #unvisited_alt#30677, #unvisited_in_dense#30680, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_01b5544f7e4344ab8b3d4cfc740444eb

# block kernel 56
# arguments: #frontier_stored#30793 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#30794 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_stored#30795 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_size#30796 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#30798 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#30637_alt#30725_size#30791 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#30637_alt#30725_size#30792 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#30648_stored#30656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30753 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30783 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30844 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30637_alt#30725 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30648 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30653 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30737 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30767 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30828 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30637 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30661 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30677 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30680 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30637_est#30799 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30637_use_dense#30790 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30648_stored#30656, ##G_T#30648_stored#30753, ##G_T#30648_stored#30783, ##G_T#30648_stored#30813, ##G_T#30648_stored#30844, ##frontier#30637_alt#30725, ##frontier#30637_use_dense#30790, #G_T#30648, #G_stored#30653, #G_stored#30737, #G_stored#30767, #G_stored#30797, #G_stored#30828, #frontier#30637, #frontier_alt#30661, #unvisited_alt#30677, #unvisited_in_dense#30680, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0, Int64}(0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0, Int64}(0)
        v7 = Finch.Scalar{0, Int64}(0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Scalar{0.0, Float64}(0.0)
        v16 = Finch.Scalar{0.0, Float64}(0.0)
        v17 = Finch.Scalar{0.0, Float64}(0.0)
        v18 = Finch.Scalar{0.0, Float64}(0.0)
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v22 = Finch.Scalar{false, Bool}(false)
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v24 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v27 = Finch.Scalar{0, Int64}(0)
        v28 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v29 = Finch.Scalar{0, Int64}(0)
        v30 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v31 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v32 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v33 = Finch.Scalar{0.0, Float64}(0.0)
        v34 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_dc25d735146043cb9aae7edc1056c7fc_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34)
        v33[] := min(((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)) * max(min(v4[],v5[]),1)),(v6[] * v7[]))
        v34[] := (v33[] > (0.04 * (v6[] * v7[])))
        return v8,v9,v10,v11,v12,v13,v34,v14,v15,v16,v17,v4,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32
    end
end)

function kernel_dc25d735146043cb9aae7edc1056c7fc(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v29, v30, v31, v32, v33, v34)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0, Int64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0, Int64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0, Int64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v15 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v15))
    glam_s_v16 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v16))
    glam_s_v17 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v17))
    glam_s_v18 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v18))
    glam_s_v22 = Finch.Scalar{false, Bool}(glam_scalar_value(v22))
    glam_s_v27 = Finch.Scalar{0, Int64}(glam_scalar_value(v27))
    glam_s_v29 = Finch.Scalar{0, Int64}(glam_scalar_value(v29))
    glam_s_v33 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v33))
    glam_s_v34 = Finch.Scalar{false, Bool}(glam_scalar_value(v34))
    glam_results = kernel_dc25d735146043cb9aae7edc1056c7fc_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, glam_s_v15, glam_s_v16, glam_s_v17, glam_s_v18, v19, v20, v21, glam_s_v22, v23, v24, v25, v26, glam_s_v27, v28, glam_s_v29, v30, v31, v32, glam_s_v33, glam_s_v34)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v16, glam_s_v16)
    glam_scalar_store!(v17, glam_s_v17)
    glam_scalar_store!(v18, glam_s_v18)
    glam_scalar_store!(v22, glam_s_v22)
    glam_scalar_store!(v27, glam_s_v27)
    glam_scalar_store!(v29, glam_s_v29)
    glam_scalar_store!(v33, glam_s_v33)
    glam_scalar_store!(v34, glam_s_v34)
    return map(x -> x === glam_s_v34 ? v34 : x === glam_s_v33 ? v33 : x === glam_s_v29 ? v29 : x === glam_s_v27 ? v27 : x === glam_s_v22 ? v22 : x === glam_s_v18 ? v18 : x === glam_s_v17 ? v17 : x === glam_s_v16 ? v16 : x === glam_s_v15 ? v15 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 57
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#30648_stored#30656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30753 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30783 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30844 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#30648 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30653 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30737 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30767 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30828 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30637 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30661 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30677 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30680 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30637_alt#30725 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ###frontier#30637_alt#30725_nnz_count#30729 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#30648_stored#30656, ##G_T#30648_stored#30753, ##G_T#30648_stored#30783, ##G_T#30648_stored#30813, ##G_T#30648_stored#30844, ##frontier#30637_alt#30725, #G_T#30648, #G_stored#30653, #G_stored#30737, #G_stored#30767, #G_stored#30797, #G_stored#30828, #frontier#30637, #frontier_alt#30661, #unvisited_alt#30677, #unvisited_in_dense#30680, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ###frontier#30637_alt#30725_nnz_count#30729
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Scalar{false, Bool}(false)
        v18 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v21 = Finch.Scalar{0, Int64}(0)
        v22 = Finch.Scalar{0, Int64}(0)
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v26 = Finch.Scalar{0, Int64}(0)
        v27 = 1
        v28 = 1
        v30 = 1
    Finch.@finch_kernel function kernel_83be09b5c8eb4ee3957263af2716e297_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v30)
        v25 .= 0.0
        for v54 = 1:v27
            for v55 = 1:v28
                let v56 = v0[v55,v54]
                    if !isequal(v56,0.0)
                        for v57 = 1:v30
                            v25[v57,v54] += ((v56 * v1[v57,v55]) * v2[v57,v54])
                        end
                    end
                end
            end
        end
        v26 .= 0
        for v58 = 1:v27
            for v59 = 1:v30
                v26[] += !isequal(v25[v59,v58],0.0)
            end
        end
        return v3,v4,v5,v6,v7,v25,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v1,v18,v19,v20,v21,v0,v22,v23,v2,v24,v26
    end
end)

function kernel_83be09b5c8eb4ee3957263af2716e297(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v30)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v17 = Finch.Scalar{false, Bool}(glam_scalar_value(v17))
    glam_s_v21 = Finch.Scalar{0, Int64}(glam_scalar_value(v21))
    glam_s_v22 = Finch.Scalar{0, Int64}(glam_scalar_value(v22))
    glam_s_v26 = Finch.Scalar{0, Int64}(glam_scalar_value(v26))
    glam_results = kernel_83be09b5c8eb4ee3957263af2716e297_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, v15, v16, glam_s_v17, v18, v19, v20, glam_s_v21, glam_s_v22, v23, v24, v25, glam_s_v26, v27, v28, v30)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v17, glam_s_v17)
    glam_scalar_store!(v21, glam_s_v21)
    glam_scalar_store!(v22, glam_s_v22)
    glam_scalar_store!(v26, glam_s_v26)
    return map(x -> x === glam_s_v26 ? v26 : x === glam_s_v22 ? v22 : x === glam_s_v21 ? v21 : x === glam_s_v17 ? v17 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 58
# arguments: ###frontier#30637_alt#30725_stored#30800 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#30637_alt#30725_stored#30801 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#30637_alt#30725_size#30802 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#30637_alt#30725_size#30803 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#30648_stored#30656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30753 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30783 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30844 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30637_alt#30725 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30648 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30653 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30737 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30767 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30828 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30637 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30661 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30677 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30680 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30637_use_dense#30790 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#30637_to_sparse#30804 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30648_stored#30656, ##G_T#30648_stored#30753, ##G_T#30648_stored#30783, ##G_T#30648_stored#30813, ##G_T#30648_stored#30844, ##frontier#30637_alt#30725, ##frontier#30637_to_sparse#30804, ##frontier#30637_use_dense#30790, #G_T#30648, #G_stored#30653, #G_stored#30737, #G_stored#30767, #G_stored#30797, #G_stored#30828, #frontier#30637, #frontier_alt#30661, #unvisited_alt#30677, #unvisited_in_dense#30680, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_a4032713d5d746f0bd77336af8827188

# block kernel 59
# arguments: ##frontier#30637_alt#30725 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#30648_stored#30656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30753 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30783 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30844 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30637_use_dense#30790 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#30648 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30653 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30737 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30767 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30828 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#30661 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30677 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30680 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#30637 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#30648_stored#30656, ##G_T#30648_stored#30753, ##G_T#30648_stored#30783, ##G_T#30648_stored#30813, ##G_T#30648_stored#30844, ##frontier#30637_alt#30725, ##frontier#30637_use_dense#30790, #G_T#30648, #G_stored#30653, #G_stored#30737, #G_stored#30767, #G_stored#30797, #G_stored#30828, #frontier#30637, #frontier_alt#30661, #unvisited_alt#30677, #unvisited_in_dense#30680, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_6bed718f9f994368b4315db028886e26

# block kernel 60
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#30648_stored#30656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30753 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30783 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30844 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30637_alt#30725 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30637_use_dense#30790 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#30648 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30653 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30737 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30767 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30828 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#30661 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30677 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30680 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#30637 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#30648_stored#30656, ##G_T#30648_stored#30753, ##G_T#30648_stored#30783, ##G_T#30648_stored#30813, ##G_T#30648_stored#30844, ##frontier#30637_alt#30725, ##frontier#30637_use_dense#30790, #G_T#30648, #G_stored#30653, #G_stored#30737, #G_stored#30767, #G_stored#30797, #G_stored#30828, #frontier#30637, #frontier_alt#30661, #unvisited_alt#30677, #unvisited_in_dense#30680, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v9 = Finch.Scalar{false, Bool}(false)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Scalar{0.0, Float64}(0.0)
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Scalar{false, Bool}(false)
        v19 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v22 = Finch.Scalar{0, Int64}(0)
        v23 = Finch.Scalar{0, Int64}(0)
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v27 = 1
        v28 = 1
        v30 = 1
    Finch.@finch_kernel function kernel_49e33a5ac0524b399a2ea13fb7680d66_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v30)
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

function kernel_49e33a5ac0524b399a2ea13fb7680d66(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v30)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v9 = Finch.Scalar{false, Bool}(glam_scalar_value(v9))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v15))
    glam_s_v18 = Finch.Scalar{false, Bool}(glam_scalar_value(v18))
    glam_s_v22 = Finch.Scalar{0, Int64}(glam_scalar_value(v22))
    glam_s_v23 = Finch.Scalar{0, Int64}(glam_scalar_value(v23))
    glam_results = kernel_49e33a5ac0524b399a2ea13fb7680d66_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, v16, v17, glam_s_v18, v19, v20, v21, glam_s_v22, glam_s_v23, v24, v25, v26, v27, v28, v30)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v18, glam_s_v18)
    glam_scalar_store!(v22, glam_s_v22)
    glam_scalar_store!(v23, glam_s_v23)
    return map(x -> x === glam_s_v23 ? v23 : x === glam_s_v22 ? v22 : x === glam_s_v18 ? v18 : x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v9 ? v9 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 61
# arguments: ##frontier#30637_use_dense#30790 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#30648_stored#30656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30753 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30783 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30844 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30637_alt#30725 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30648 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30653 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30737 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30767 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30828 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30637 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30661 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30677 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30680 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30637_in_dense#30728 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30648_stored#30656, ##G_T#30648_stored#30753, ##G_T#30648_stored#30783, ##G_T#30648_stored#30813, ##G_T#30648_stored#30844, ##frontier#30637_alt#30725, ##frontier#30637_in_dense#30728, #G_T#30648, #G_stored#30653, #G_stored#30737, #G_stored#30767, #G_stored#30797, #G_stored#30828, #frontier#30637, #frontier_alt#30661, #unvisited_alt#30677, #unvisited_in_dense#30680, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_9a4d84268eaf4034ad0664b56fc70833

# block kernel 62
# arguments: #frontier_stored#30808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#30809 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_size#30810 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_stored#30811 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_stored#30812 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_size#30814 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#30637_alt#30725_size#30806 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#30637_alt#30725_size#30807 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#30648_stored#30656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30753 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30783 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30844 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30637_alt#30725 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30648 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30653 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30737 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30767 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30828 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30637 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30661 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30677 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30680 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30637_est#30815 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30637_use_dense#30805 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30648_stored#30656, ##G_T#30648_stored#30753, ##G_T#30648_stored#30783, ##G_T#30648_stored#30813, ##G_T#30648_stored#30844, ##frontier#30637_alt#30725, ##frontier#30637_use_dense#30805, #G_T#30648, #G_stored#30653, #G_stored#30737, #G_stored#30767, #G_stored#30797, #G_stored#30828, #frontier#30637, #frontier_alt#30661, #unvisited_alt#30677, #unvisited_in_dense#30680, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Scalar{0, Int64}(0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0, Int64}(0)
        v7 = Finch.Scalar{0, Int64}(0)
        v8 = Finch.Scalar{0, Int64}(0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Scalar{0.0, Float64}(0.0)
        v16 = Finch.Scalar{0.0, Float64}(0.0)
        v17 = Finch.Scalar{0.0, Float64}(0.0)
        v18 = Finch.Scalar{0.0, Float64}(0.0)
        v19 = Finch.Scalar{0.0, Float64}(0.0)
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v23 = Finch.Scalar{false, Bool}(false)
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v25 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v27 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v28 = Finch.Scalar{0, Int64}(0)
        v29 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v30 = Finch.Scalar{0, Int64}(0)
        v31 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v32 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v33 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v34 = Finch.Scalar{0.0, Float64}(0.0)
        v35 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_c137b9639faf4fa49829a2e73f9a8a1d_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35)
        v34[] := min(((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)) * max(min(min(v4[],v5[]),(v6[] / max(max(v4[],v5[]),1))),1)),(v7[] * v8[]))
        v35[] := (v34[] > (0.04 * (v7[] * v8[])))
        return v9,v10,v11,v5,v12,v13,v35,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33
    end
end)

function kernel_c137b9639faf4fa49829a2e73f9a8a1d(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v29, v30, v31, v32, v33, v34, v35)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0, Int64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0, Int64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v15 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v15))
    glam_s_v16 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v16))
    glam_s_v17 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v17))
    glam_s_v18 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v18))
    glam_s_v19 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v19))
    glam_s_v23 = Finch.Scalar{false, Bool}(glam_scalar_value(v23))
    glam_s_v28 = Finch.Scalar{0, Int64}(glam_scalar_value(v28))
    glam_s_v30 = Finch.Scalar{0, Int64}(glam_scalar_value(v30))
    glam_s_v34 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v34))
    glam_s_v35 = Finch.Scalar{false, Bool}(glam_scalar_value(v35))
    glam_results = kernel_c137b9639faf4fa49829a2e73f9a8a1d_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, glam_s_v15, glam_s_v16, glam_s_v17, glam_s_v18, glam_s_v19, v20, v21, v22, glam_s_v23, v24, v25, v26, v27, glam_s_v28, v29, glam_s_v30, v31, v32, v33, glam_s_v34, glam_s_v35)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v16, glam_s_v16)
    glam_scalar_store!(v17, glam_s_v17)
    glam_scalar_store!(v18, glam_s_v18)
    glam_scalar_store!(v19, glam_s_v19)
    glam_scalar_store!(v23, glam_s_v23)
    glam_scalar_store!(v28, glam_s_v28)
    glam_scalar_store!(v30, glam_s_v30)
    glam_scalar_store!(v34, glam_s_v34)
    glam_scalar_store!(v35, glam_s_v35)
    return map(x -> x === glam_s_v35 ? v35 : x === glam_s_v34 ? v34 : x === glam_s_v30 ? v30 : x === glam_s_v28 ? v28 : x === glam_s_v23 ? v23 : x === glam_s_v19 ? v19 : x === glam_s_v18 ? v18 : x === glam_s_v17 ? v17 : x === glam_s_v16 ? v16 : x === glam_s_v15 ? v15 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 63
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30648 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#30648_stored#30656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30753 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30783 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30844 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30653 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30737 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30767 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30828 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30637 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30661 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30677 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30680 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30637_alt#30725 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ###frontier#30637_alt#30725_nnz_count#30729 :: FiberTensorFType(ElementLevelFType(fv=0)), #short_circuit#36276 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64)
# produces: ##G_T#30648_stored#30656, ##G_T#30648_stored#30753, ##G_T#30648_stored#30783, ##G_T#30648_stored#30813, ##G_T#30648_stored#30844, ##frontier#30637_alt#30725, #G_T#30648, #G_stored#30653, #G_stored#30737, #G_stored#30767, #G_stored#30797, #G_stored#30828, #frontier#30637, #frontier_alt#30661, #unvisited_alt#30677, #unvisited_in_dense#30680, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ###frontier#30637_alt#30725_nnz_count#30729
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Scalar{false, Bool}(false)
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v21 = Finch.Scalar{0, Int64}(0)
        v22 = Finch.Scalar{0, Int64}(0)
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v26 = Finch.Scalar{0, Int64}(0)
        v27 = Finch.ShortCircuitScalar{0.0, Float64}()
        v28 = 1
        v29 = 1
        v30 = 1
    Finch.@finch_kernel function kernel_d7fcbc71e0ce46e99fd54721d7c97a47_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30)
        v25 .= 0.0
        v26 .= 0
        for v55 = 1:v28
            for v56 = 1:v30
                let v57 = v2[v56,v55]
                    if !isequal(v57,false)
                        v27 .= 0.0
                        for v58 = 1:v29
                            v27[] += ((v0[Finch.follow(v58),v55] * v1[v58,v56]) * v57)
                        end
                        v25[v56,v55] += v27[]
                        v26[] += !isequal(v27[],0.0)
                    end
                end
            end
        end
        return v3,v4,v5,v6,v7,v25,v1,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v0,v22,v23,v2,v24,v26
    end
end)

function kernel_d7fcbc71e0ce46e99fd54721d7c97a47(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v29, v30)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v16 = Finch.Scalar{false, Bool}(glam_scalar_value(v16))
    glam_s_v21 = Finch.Scalar{0, Int64}(glam_scalar_value(v21))
    glam_s_v22 = Finch.Scalar{0, Int64}(glam_scalar_value(v22))
    glam_s_v26 = Finch.Scalar{0, Int64}(glam_scalar_value(v26))
    glam_results = kernel_d7fcbc71e0ce46e99fd54721d7c97a47_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, v15, glam_s_v16, v17, v18, v19, v20, glam_s_v21, glam_s_v22, v23, v24, v25, glam_s_v26, v27, v28, v29, v30)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v16, glam_s_v16)
    glam_scalar_store!(v21, glam_s_v21)
    glam_scalar_store!(v22, glam_s_v22)
    glam_scalar_store!(v26, glam_s_v26)
    return map(x -> x === glam_s_v26 ? v26 : x === glam_s_v22 ? v22 : x === glam_s_v21 ? v21 : x === glam_s_v16 ? v16 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 64
# arguments: ###frontier#30637_alt#30725_stored#30816 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#30637_alt#30725_stored#30817 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#30637_alt#30725_size#30818 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#30637_alt#30725_size#30819 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#30648_stored#30656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30753 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30783 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30844 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30637_alt#30725 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30648 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30653 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30737 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30767 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30828 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30637 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30661 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30677 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30680 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30637_use_dense#30805 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#30637_to_sparse#30820 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30648_stored#30656, ##G_T#30648_stored#30753, ##G_T#30648_stored#30783, ##G_T#30648_stored#30813, ##G_T#30648_stored#30844, ##frontier#30637_alt#30725, ##frontier#30637_to_sparse#30820, ##frontier#30637_use_dense#30805, #G_T#30648, #G_stored#30653, #G_stored#30737, #G_stored#30767, #G_stored#30797, #G_stored#30828, #frontier#30637, #frontier_alt#30661, #unvisited_alt#30677, #unvisited_in_dense#30680, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_a4032713d5d746f0bd77336af8827188

# block kernel 65
# arguments: ##frontier#30637_alt#30725 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#30648_stored#30656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30753 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30783 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30844 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30637_use_dense#30805 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#30648 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30653 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30737 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30767 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30828 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#30661 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30677 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30680 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#30637 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#30648_stored#30656, ##G_T#30648_stored#30753, ##G_T#30648_stored#30783, ##G_T#30648_stored#30813, ##G_T#30648_stored#30844, ##frontier#30637_alt#30725, ##frontier#30637_use_dense#30805, #G_T#30648, #G_stored#30653, #G_stored#30737, #G_stored#30767, #G_stored#30797, #G_stored#30828, #frontier#30637, #frontier_alt#30661, #unvisited_alt#30677, #unvisited_in_dense#30680, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_6bed718f9f994368b4315db028886e26

# block kernel 66
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30648 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#30648_stored#30656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30753 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30783 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30844 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30637_alt#30725 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30637_use_dense#30805 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#30653 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30737 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30767 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30828 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#30661 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30677 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30680 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#30637 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #short_circuit#36363 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64)
# produces: ##G_T#30648_stored#30656, ##G_T#30648_stored#30753, ##G_T#30648_stored#30783, ##G_T#30648_stored#30813, ##G_T#30648_stored#30844, ##frontier#30637_alt#30725, ##frontier#30637_use_dense#30805, #G_T#30648, #G_stored#30653, #G_stored#30737, #G_stored#30767, #G_stored#30797, #G_stored#30828, #frontier#30637, #frontier_alt#30661, #unvisited_alt#30677, #unvisited_in_dense#30680, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v9 = Finch.Scalar{false, Bool}(false)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Scalar{false, Bool}(false)
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v22 = Finch.Scalar{0, Int64}(0)
        v23 = Finch.Scalar{0, Int64}(0)
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v27 = Finch.ShortCircuitScalar{0.0, Float64}()
        v28 = 1
        v29 = 1
        v30 = 1
    Finch.@finch_kernel function kernel_139e1209ca5748eebd660f1c8e6915bd_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30)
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

function kernel_139e1209ca5748eebd660f1c8e6915bd(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v29, v30)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v9 = Finch.Scalar{false, Bool}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v17 = Finch.Scalar{false, Bool}(glam_scalar_value(v17))
    glam_s_v22 = Finch.Scalar{0, Int64}(glam_scalar_value(v22))
    glam_s_v23 = Finch.Scalar{0, Int64}(glam_scalar_value(v23))
    glam_results = kernel_139e1209ca5748eebd660f1c8e6915bd_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, v16, glam_s_v17, v18, v19, v20, v21, glam_s_v22, glam_s_v23, v24, v25, v26, v27, v28, v29, v30)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v17, glam_s_v17)
    glam_scalar_store!(v22, glam_s_v22)
    glam_scalar_store!(v23, glam_s_v23)
    return map(x -> x === glam_s_v23 ? v23 : x === glam_s_v22 ? v22 : x === glam_s_v17 ? v17 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 67
# arguments: ##frontier#30637_use_dense#30805 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#30648_stored#30656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30753 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30783 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30844 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30637_alt#30725 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30648 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30653 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30737 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30767 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30828 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30637 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30661 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30677 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30680 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30637_in_dense#30728 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30648_stored#30656, ##G_T#30648_stored#30753, ##G_T#30648_stored#30783, ##G_T#30648_stored#30813, ##G_T#30648_stored#30844, ##frontier#30637_alt#30725, ##frontier#30637_in_dense#30728, #G_T#30648, #G_stored#30653, #G_stored#30737, #G_stored#30767, #G_stored#30797, #G_stored#30828, #frontier#30637, #frontier_alt#30661, #unvisited_alt#30677, #unvisited_in_dense#30680, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_9a4d84268eaf4034ad0664b56fc70833

# block kernel 68
# arguments: #frontier_stored#30649 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#30650 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_stored#30651 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_size#30652 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#30653 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#30654 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_size#30655 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#30648_stored#30656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_size#30657 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#30648_stored#30753 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30783 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30844 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30637_alt#30725 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30648 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30737 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30767 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30828 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30637 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30661 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30677 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30680 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #push_pull_cost#30658 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#30659 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#30660 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30648_stored#30656, ##G_T#30648_stored#30753, ##G_T#30648_stored#30783, ##G_T#30648_stored#30813, ##G_T#30648_stored#30844, ##frontier#30637_alt#30725, #G_T#30648, #G_stored#30653, #G_stored#30737, #G_stored#30767, #G_stored#30797, #G_stored#30828, #frontier#30637, #frontier_alt#30661, #push_pull_condition#30660, #unvisited_alt#30677, #unvisited_in_dense#30680, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_01b5544f7e4344ab8b3d4cfc740444eb

# block kernel 69
# arguments: #frontier_stored#30824 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##unvisited_alt#30677_size#30825 :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_stored#30826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_size#30827 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#30828 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##unvisited_alt#30677_stored#30829 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#30637_alt#30725_size#30822 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#30637_alt#30725_size#30823 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#30648_stored#30656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30753 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30783 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30844 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30637_alt#30725 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30648 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30653 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30737 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30767 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30637 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30661 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30677 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30680 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30637_est#30830 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30637_use_dense#30821 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30648_stored#30656, ##G_T#30648_stored#30753, ##G_T#30648_stored#30783, ##G_T#30648_stored#30813, ##G_T#30648_stored#30844, ##frontier#30637_alt#30725, ##frontier#30637_use_dense#30821, #G_T#30648, #G_stored#30653, #G_stored#30737, #G_stored#30767, #G_stored#30797, #G_stored#30828, #frontier#30637, #frontier_alt#30661, #unvisited_alt#30677, #unvisited_in_dense#30680, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Scalar{0, Int64}(0)
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0, Int64}(0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0, Int64}(0)
        v7 = Finch.Scalar{0, Int64}(0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Scalar{0.0, Float64}(0.0)
        v16 = Finch.Scalar{0.0, Float64}(0.0)
        v17 = Finch.Scalar{0.0, Float64}(0.0)
        v18 = Finch.Scalar{0.0, Float64}(0.0)
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v22 = Finch.Scalar{false, Bool}(false)
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v24 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v27 = Finch.Scalar{0, Int64}(0)
        v28 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v29 = Finch.Scalar{0, Int64}(0)
        v30 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v31 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v32 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v33 = Finch.Scalar{0.0, Float64}(0.0)
        v34 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_ff61a84ae1024c74b98b68b981690ab9_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34)
        v33[] := min(((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)) * max(min(v4[],v5[]),1)),(v6[] * v7[]))
        v34[] := (v33[] > (0.04 * (v6[] * v7[])))
        return v8,v9,v10,v11,v12,v13,v34,v14,v15,v16,v17,v18,v4,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32
    end
end)

function kernel_ff61a84ae1024c74b98b68b981690ab9(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v29, v30, v31, v32, v33, v34)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0, Int64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0, Int64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0, Int64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0, Int64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v15 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v15))
    glam_s_v16 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v16))
    glam_s_v17 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v17))
    glam_s_v18 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v18))
    glam_s_v22 = Finch.Scalar{false, Bool}(glam_scalar_value(v22))
    glam_s_v27 = Finch.Scalar{0, Int64}(glam_scalar_value(v27))
    glam_s_v29 = Finch.Scalar{0, Int64}(glam_scalar_value(v29))
    glam_s_v33 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v33))
    glam_s_v34 = Finch.Scalar{false, Bool}(glam_scalar_value(v34))
    glam_results = kernel_ff61a84ae1024c74b98b68b981690ab9_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, glam_s_v15, glam_s_v16, glam_s_v17, glam_s_v18, v19, v20, v21, glam_s_v22, v23, v24, v25, v26, glam_s_v27, v28, glam_s_v29, v30, v31, v32, glam_s_v33, glam_s_v34)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v16, glam_s_v16)
    glam_scalar_store!(v17, glam_s_v17)
    glam_scalar_store!(v18, glam_s_v18)
    glam_scalar_store!(v22, glam_s_v22)
    glam_scalar_store!(v27, glam_s_v27)
    glam_scalar_store!(v29, glam_s_v29)
    glam_scalar_store!(v33, glam_s_v33)
    glam_scalar_store!(v34, glam_s_v34)
    return map(x -> x === glam_s_v34 ? v34 : x === glam_s_v33 ? v33 : x === glam_s_v29 ? v29 : x === glam_s_v27 ? v27 : x === glam_s_v22 ? v22 : x === glam_s_v18 ? v18 : x === glam_s_v17 ? v17 : x === glam_s_v16 ? v16 : x === glam_s_v15 ? v15 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 70
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#30677 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#30648_stored#30656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30753 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30783 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30844 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#30648 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30653 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30737 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30767 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30828 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30637 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30661 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_dense#30680 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30637_alt#30725 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ###frontier#30637_alt#30725_nnz_count#30729 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#30648_stored#30656, ##G_T#30648_stored#30753, ##G_T#30648_stored#30783, ##G_T#30648_stored#30813, ##G_T#30648_stored#30844, ##frontier#30637_alt#30725, #G_T#30648, #G_stored#30653, #G_stored#30737, #G_stored#30767, #G_stored#30797, #G_stored#30828, #frontier#30637, #frontier_alt#30661, #unvisited_alt#30677, #unvisited_in_dense#30680, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ###frontier#30637_alt#30725_nnz_count#30729
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v16 = Finch.Scalar{false, Bool}(false)
        v17 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v20 = Finch.Scalar{0, Int64}(0)
        v21 = Finch.Scalar{0, Int64}(0)
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v26 = Finch.Scalar{0, Int64}(0)
        v27 = 1
        v28 = 1
        v30 = 1
    Finch.@finch_kernel function kernel_899ff1cea0064e8ba84775146bf66c2b_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v30)
        v25 .= 0.0
        for v54 = 1:v27
            for v55 = 1:v28
                let v56 = v0[v55,v54]
                    if !isequal(v56,0.0)
                        for v57 = 1:v30
                            v25[v57,v54] += ((v56 * v1[v57,v55]) * v2[Finch.follow(v57),v54])
                        end
                    end
                end
            end
        end
        v26 .= 0
        for v58 = 1:v27
            for v59 = 1:v30
                v26[] += !isequal(v25[v59,v58],0.0)
            end
        end
        return v3,v4,v5,v6,v7,v25,v8,v9,v10,v11,v12,v13,v14,v15,v2,v16,v1,v17,v18,v19,v20,v0,v21,v22,v23,v24,v26
    end
end)

function kernel_899ff1cea0064e8ba84775146bf66c2b(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v30)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v16 = Finch.Scalar{false, Bool}(glam_scalar_value(v16))
    glam_s_v20 = Finch.Scalar{0, Int64}(glam_scalar_value(v20))
    glam_s_v21 = Finch.Scalar{0, Int64}(glam_scalar_value(v21))
    glam_s_v26 = Finch.Scalar{0, Int64}(glam_scalar_value(v26))
    glam_results = kernel_899ff1cea0064e8ba84775146bf66c2b_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, v15, glam_s_v16, v17, v18, v19, glam_s_v20, glam_s_v21, v22, v23, v24, v25, glam_s_v26, v27, v28, v30)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v16, glam_s_v16)
    glam_scalar_store!(v20, glam_s_v20)
    glam_scalar_store!(v21, glam_s_v21)
    glam_scalar_store!(v26, glam_s_v26)
    return map(x -> x === glam_s_v26 ? v26 : x === glam_s_v21 ? v21 : x === glam_s_v20 ? v20 : x === glam_s_v16 ? v16 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 71
# arguments: ###frontier#30637_alt#30725_stored#30831 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#30637_alt#30725_stored#30832 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#30637_alt#30725_size#30833 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#30637_alt#30725_size#30834 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#30648_stored#30656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30753 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30783 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30844 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30637_alt#30725 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30648 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30653 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30737 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30767 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30828 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30637 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30661 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30677 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30680 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30637_use_dense#30821 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#30637_to_sparse#30835 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30648_stored#30656, ##G_T#30648_stored#30753, ##G_T#30648_stored#30783, ##G_T#30648_stored#30813, ##G_T#30648_stored#30844, ##frontier#30637_alt#30725, ##frontier#30637_to_sparse#30835, ##frontier#30637_use_dense#30821, #G_T#30648, #G_stored#30653, #G_stored#30737, #G_stored#30767, #G_stored#30797, #G_stored#30828, #frontier#30637, #frontier_alt#30661, #unvisited_alt#30677, #unvisited_in_dense#30680, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_a4032713d5d746f0bd77336af8827188

# block kernel 72
# arguments: ##frontier#30637_alt#30725 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#30648_stored#30656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30753 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30783 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30844 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30637_use_dense#30821 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#30648 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30653 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30737 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30767 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30828 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#30661 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30677 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30680 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#30637 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#30648_stored#30656, ##G_T#30648_stored#30753, ##G_T#30648_stored#30783, ##G_T#30648_stored#30813, ##G_T#30648_stored#30844, ##frontier#30637_alt#30725, ##frontier#30637_use_dense#30821, #G_T#30648, #G_stored#30653, #G_stored#30737, #G_stored#30767, #G_stored#30797, #G_stored#30828, #frontier#30637, #frontier_alt#30661, #unvisited_alt#30677, #unvisited_in_dense#30680, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_6bed718f9f994368b4315db028886e26

# block kernel 73
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#30677 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#30648_stored#30656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30753 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30783 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30844 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30637_alt#30725 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30637_use_dense#30821 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#30648 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30653 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30737 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30767 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30828 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#30661 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_dense#30680 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#30637 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#30648_stored#30656, ##G_T#30648_stored#30753, ##G_T#30648_stored#30783, ##G_T#30648_stored#30813, ##G_T#30648_stored#30844, ##frontier#30637_alt#30725, ##frontier#30637_use_dense#30821, #G_T#30648, #G_stored#30653, #G_stored#30737, #G_stored#30767, #G_stored#30797, #G_stored#30828, #frontier#30637, #frontier_alt#30661, #unvisited_alt#30677, #unvisited_in_dense#30680, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v9 = Finch.Scalar{false, Bool}(false)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Scalar{0.0, Float64}(0.0)
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v17 = Finch.Scalar{false, Bool}(false)
        v18 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v21 = Finch.Scalar{0, Int64}(0)
        v22 = Finch.Scalar{0, Int64}(0)
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v27 = 1
        v28 = 1
        v30 = 1
    Finch.@finch_kernel function kernel_412892b37f094df89051329ea4111fba_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v30)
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

function kernel_412892b37f094df89051329ea4111fba(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v30)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v9 = Finch.Scalar{false, Bool}(glam_scalar_value(v9))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v15))
    glam_s_v17 = Finch.Scalar{false, Bool}(glam_scalar_value(v17))
    glam_s_v21 = Finch.Scalar{0, Int64}(glam_scalar_value(v21))
    glam_s_v22 = Finch.Scalar{0, Int64}(glam_scalar_value(v22))
    glam_results = kernel_412892b37f094df89051329ea4111fba_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, v16, glam_s_v17, v18, v19, v20, glam_s_v21, glam_s_v22, v23, v24, v25, v26, v27, v28, v30)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v17, glam_s_v17)
    glam_scalar_store!(v21, glam_s_v21)
    glam_scalar_store!(v22, glam_s_v22)
    return map(x -> x === glam_s_v22 ? v22 : x === glam_s_v21 ? v21 : x === glam_s_v17 ? v17 : x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v9 ? v9 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 74
# arguments: ##frontier#30637_use_dense#30821 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#30648_stored#30656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30753 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30783 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30844 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30637_alt#30725 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30648 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30653 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30737 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30767 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30828 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30637 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30661 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30677 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30680 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30637_in_dense#30728 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30648_stored#30656, ##G_T#30648_stored#30753, ##G_T#30648_stored#30783, ##G_T#30648_stored#30813, ##G_T#30648_stored#30844, ##frontier#30637_alt#30725, ##frontier#30637_in_dense#30728, #G_T#30648, #G_stored#30653, #G_stored#30737, #G_stored#30767, #G_stored#30797, #G_stored#30828, #frontier#30637, #frontier_alt#30661, #unvisited_alt#30677, #unvisited_in_dense#30680, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_9a4d84268eaf4034ad0664b56fc70833

# block kernel 75
# arguments: #frontier_stored#30839 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##unvisited_alt#30677_size#30840 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#30648_size#30841 :: FiberTensorFType(ElementLevelFType(fv=0)), ##unvisited_alt#30677_stored#30842 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_stored#30843 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30844 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_size#30845 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#30637_alt#30725_size#30837 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#30637_alt#30725_size#30838 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#30648_stored#30656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30753 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30783 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30637_alt#30725 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30648 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30653 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30737 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30767 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30828 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30637 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30661 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30677 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30680 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30637_est#30846 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30637_use_dense#30836 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30648_stored#30656, ##G_T#30648_stored#30753, ##G_T#30648_stored#30783, ##G_T#30648_stored#30813, ##G_T#30648_stored#30844, ##frontier#30637_alt#30725, ##frontier#30637_use_dense#30836, #G_T#30648, #G_stored#30653, #G_stored#30737, #G_stored#30767, #G_stored#30797, #G_stored#30828, #frontier#30637, #frontier_alt#30661, #unvisited_alt#30677, #unvisited_in_dense#30680, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Scalar{0, Int64}(0)
        v2 = Finch.Scalar{0, Int64}(0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0, Int64}(0)
        v7 = Finch.Scalar{0, Int64}(0)
        v8 = Finch.Scalar{0, Int64}(0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Scalar{0.0, Float64}(0.0)
        v16 = Finch.Scalar{0.0, Float64}(0.0)
        v17 = Finch.Scalar{0.0, Float64}(0.0)
        v18 = Finch.Scalar{0.0, Float64}(0.0)
        v19 = Finch.Scalar{0.0, Float64}(0.0)
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v23 = Finch.Scalar{false, Bool}(false)
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v25 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v27 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v28 = Finch.Scalar{0, Int64}(0)
        v29 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v30 = Finch.Scalar{0, Int64}(0)
        v31 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v32 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v33 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v34 = Finch.Scalar{0.0, Float64}(0.0)
        v35 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_7e9ff03615ef4352a71e21732ecfa6b0_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35)
        v34[] := min(((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)) * max(min(min(v4[],v5[]),(v6[] / max(max(v4[],v5[]),1))),1)),(v7[] * v8[]))
        v35[] := (v34[] > (0.04 * (v7[] * v8[])))
        return v9,v10,v11,v12,v5,v13,v35,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33
    end
end)

function kernel_7e9ff03615ef4352a71e21732ecfa6b0(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v29, v30, v31, v32, v33, v34, v35)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0, Int64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0, Int64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0, Int64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v15 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v15))
    glam_s_v16 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v16))
    glam_s_v17 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v17))
    glam_s_v18 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v18))
    glam_s_v19 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v19))
    glam_s_v23 = Finch.Scalar{false, Bool}(glam_scalar_value(v23))
    glam_s_v28 = Finch.Scalar{0, Int64}(glam_scalar_value(v28))
    glam_s_v30 = Finch.Scalar{0, Int64}(glam_scalar_value(v30))
    glam_s_v34 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v34))
    glam_s_v35 = Finch.Scalar{false, Bool}(glam_scalar_value(v35))
    glam_results = kernel_7e9ff03615ef4352a71e21732ecfa6b0_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, glam_s_v15, glam_s_v16, glam_s_v17, glam_s_v18, glam_s_v19, v20, v21, v22, glam_s_v23, v24, v25, v26, v27, glam_s_v28, v29, glam_s_v30, v31, v32, v33, glam_s_v34, glam_s_v35)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v16, glam_s_v16)
    glam_scalar_store!(v17, glam_s_v17)
    glam_scalar_store!(v18, glam_s_v18)
    glam_scalar_store!(v19, glam_s_v19)
    glam_scalar_store!(v23, glam_s_v23)
    glam_scalar_store!(v28, glam_s_v28)
    glam_scalar_store!(v30, glam_s_v30)
    glam_scalar_store!(v34, glam_s_v34)
    glam_scalar_store!(v35, glam_s_v35)
    return map(x -> x === glam_s_v35 ? v35 : x === glam_s_v34 ? v34 : x === glam_s_v30 ? v30 : x === glam_s_v28 ? v28 : x === glam_s_v23 ? v23 : x === glam_s_v19 ? v19 : x === glam_s_v18 ? v18 : x === glam_s_v17 ? v17 : x === glam_s_v16 ? v16 : x === glam_s_v15 ? v15 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 76
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30648 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#30677 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#30648_stored#30656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30753 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30783 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30844 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30653 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30737 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30767 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30828 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30637 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30661 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_dense#30680 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30637_alt#30725 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ###frontier#30637_alt#30725_nnz_count#30729 :: FiberTensorFType(ElementLevelFType(fv=0)), #short_circuit#37429 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64)
# produces: ##G_T#30648_stored#30656, ##G_T#30648_stored#30753, ##G_T#30648_stored#30783, ##G_T#30648_stored#30813, ##G_T#30648_stored#30844, ##frontier#30637_alt#30725, #G_T#30648, #G_stored#30653, #G_stored#30737, #G_stored#30767, #G_stored#30797, #G_stored#30828, #frontier#30637, #frontier_alt#30661, #unvisited_alt#30677, #unvisited_in_dense#30680, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ###frontier#30637_alt#30725_nnz_count#30729
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v15 = Finch.Scalar{false, Bool}(false)
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v20 = Finch.Scalar{0, Int64}(0)
        v21 = Finch.Scalar{0, Int64}(0)
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v26 = Finch.Scalar{0, Int64}(0)
        v27 = Finch.ShortCircuitScalar{0.0, Float64}()
        v28 = 1
        v29 = 1
        v30 = 1
    Finch.@finch_kernel function kernel_ff0b73d5842045858add644f7181fccc_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30)
        v25 .= 0.0
        v26 .= 0
        for v55 = 1:v28
            for v56 = 1:v30
                let v57 = v2[v56,v55]
                    if !isequal(v57,false)
                        v27 .= 0.0
                        for v58 = 1:v29
                            v27[] += ((v0[Finch.follow(v58),v55] * v1[v58,v56]) * v57)
                        end
                        v25[v56,v55] += v27[]
                        v26[] += !isequal(v27[],0.0)
                    end
                end
            end
        end
        return v3,v4,v5,v6,v7,v25,v1,v8,v9,v10,v11,v12,v13,v14,v2,v15,v16,v17,v18,v19,v20,v0,v21,v22,v23,v24,v26
    end
end)

function kernel_ff0b73d5842045858add644f7181fccc(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v29, v30)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v15 = Finch.Scalar{false, Bool}(glam_scalar_value(v15))
    glam_s_v20 = Finch.Scalar{0, Int64}(glam_scalar_value(v20))
    glam_s_v21 = Finch.Scalar{0, Int64}(glam_scalar_value(v21))
    glam_s_v26 = Finch.Scalar{0, Int64}(glam_scalar_value(v26))
    glam_results = kernel_ff0b73d5842045858add644f7181fccc_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, glam_s_v15, v16, v17, v18, v19, glam_s_v20, glam_s_v21, v22, v23, v24, v25, glam_s_v26, v27, v28, v29, v30)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v20, glam_s_v20)
    glam_scalar_store!(v21, glam_s_v21)
    glam_scalar_store!(v26, glam_s_v26)
    return map(x -> x === glam_s_v26 ? v26 : x === glam_s_v21 ? v21 : x === glam_s_v20 ? v20 : x === glam_s_v15 ? v15 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 77
# arguments: ###frontier#30637_alt#30725_stored#30847 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#30637_alt#30725_stored#30848 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#30637_alt#30725_size#30849 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#30637_alt#30725_size#30850 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#30648_stored#30656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30753 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30783 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30844 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30637_alt#30725 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30648 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30653 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30737 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30767 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30828 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30637 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30661 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30677 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30680 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30637_use_dense#30836 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#30637_to_sparse#30851 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30648_stored#30656, ##G_T#30648_stored#30753, ##G_T#30648_stored#30783, ##G_T#30648_stored#30813, ##G_T#30648_stored#30844, ##frontier#30637_alt#30725, ##frontier#30637_to_sparse#30851, ##frontier#30637_use_dense#30836, #G_T#30648, #G_stored#30653, #G_stored#30737, #G_stored#30767, #G_stored#30797, #G_stored#30828, #frontier#30637, #frontier_alt#30661, #unvisited_alt#30677, #unvisited_in_dense#30680, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_a4032713d5d746f0bd77336af8827188

# block kernel 78
# arguments: ##frontier#30637_alt#30725 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#30648_stored#30656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30753 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30783 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30844 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30637_use_dense#30836 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#30648 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30653 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30737 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30767 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30828 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#30661 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30677 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30680 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#30637 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#30648_stored#30656, ##G_T#30648_stored#30753, ##G_T#30648_stored#30783, ##G_T#30648_stored#30813, ##G_T#30648_stored#30844, ##frontier#30637_alt#30725, ##frontier#30637_use_dense#30836, #G_T#30648, #G_stored#30653, #G_stored#30737, #G_stored#30767, #G_stored#30797, #G_stored#30828, #frontier#30637, #frontier_alt#30661, #unvisited_alt#30677, #unvisited_in_dense#30680, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_6bed718f9f994368b4315db028886e26

# block kernel 79
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30648 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#30677 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#30648_stored#30656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30753 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30783 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30844 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30637_alt#30725 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30637_use_dense#30836 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#30653 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30737 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30767 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30828 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#30661 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_dense#30680 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#30637 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #short_circuit#37516 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64)
# produces: ##G_T#30648_stored#30656, ##G_T#30648_stored#30753, ##G_T#30648_stored#30783, ##G_T#30648_stored#30813, ##G_T#30648_stored#30844, ##frontier#30637_alt#30725, ##frontier#30637_use_dense#30836, #G_T#30648, #G_stored#30653, #G_stored#30737, #G_stored#30767, #G_stored#30797, #G_stored#30828, #frontier#30637, #frontier_alt#30661, #unvisited_alt#30677, #unvisited_in_dense#30680, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v9 = Finch.Scalar{false, Bool}(false)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v16 = Finch.Scalar{false, Bool}(false)
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v21 = Finch.Scalar{0, Int64}(0)
        v22 = Finch.Scalar{0, Int64}(0)
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v27 = Finch.ShortCircuitScalar{0.0, Float64}()
        v28 = 1
        v29 = 1
        v30 = 1
    Finch.@finch_kernel function kernel_6cef693d3fb4452080a0efec5a587f5d_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30)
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

function kernel_6cef693d3fb4452080a0efec5a587f5d(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v29, v30)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v9 = Finch.Scalar{false, Bool}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v16 = Finch.Scalar{false, Bool}(glam_scalar_value(v16))
    glam_s_v21 = Finch.Scalar{0, Int64}(glam_scalar_value(v21))
    glam_s_v22 = Finch.Scalar{0, Int64}(glam_scalar_value(v22))
    glam_results = kernel_6cef693d3fb4452080a0efec5a587f5d_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, glam_s_v16, v17, v18, v19, v20, glam_s_v21, glam_s_v22, v23, v24, v25, v26, v27, v28, v29, v30)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v16, glam_s_v16)
    glam_scalar_store!(v21, glam_s_v21)
    glam_scalar_store!(v22, glam_s_v22)
    return map(x -> x === glam_s_v22 ? v22 : x === glam_s_v21 ? v21 : x === glam_s_v16 ? v16 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 80
# arguments: ##frontier#30637_use_dense#30836 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#30648_stored#30656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30753 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30783 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30844 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30637_alt#30725 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30648 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30653 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30737 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30767 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30828 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30637 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30661 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30677 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30680 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30637_in_dense#30728 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30648_stored#30656, ##G_T#30648_stored#30753, ##G_T#30648_stored#30783, ##G_T#30648_stored#30813, ##G_T#30648_stored#30844, ##frontier#30637_alt#30725, ##frontier#30637_in_dense#30728, #G_T#30648, #G_stored#30653, #G_stored#30737, #G_stored#30767, #G_stored#30797, #G_stored#30828, #frontier#30637, #frontier_alt#30661, #unvisited_alt#30677, #unvisited_in_dense#30680, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_9a4d84268eaf4034ad0664b56fc70833

# block kernel 81
# arguments: ##frontier#30637_stored#30669 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30637_stored#30670 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#30661_size#30667 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier_alt#30661_size#30668 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#30648_stored#30656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30753 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30783 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30844 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30637_alt#30725 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30637_in_dense#30728 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#30648 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30653 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30737 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30767 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30828 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30637 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30661 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30677 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30680 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_est#30671 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_use_dense#30666 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30648_stored#30656, ##G_T#30648_stored#30753, ##G_T#30648_stored#30783, ##G_T#30648_stored#30813, ##G_T#30648_stored#30844, ##frontier#30637_alt#30725, ##frontier#30637_in_dense#30728, #G_T#30648, #G_stored#30653, #G_stored#30737, #G_stored#30767, #G_stored#30797, #G_stored#30828, #frontier#30637, #frontier_alt#30661, #frontier_use_dense#30666, #unvisited_alt#30677, #unvisited_in_dense#30680, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Scalar{0, Int64}(0)
        v3 = Finch.Scalar{0, Int64}(0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v10 = Finch.Scalar{false, Bool}(false)
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Scalar{0.0, Float64}(0.0)
        v16 = Finch.Scalar{0.0, Float64}(0.0)
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v20 = Finch.Scalar{false, Bool}(false)
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v22 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v25 = Finch.Scalar{0, Int64}(0)
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v27 = Finch.Scalar{0, Int64}(0)
        v28 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v29 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v30 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v31 = Finch.Scalar{0.0, Float64}(0.0)
        v32 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_f81c133e1b9e4068bc9645f42e1a87d1_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32)
        v31[] := min((max(v0[],1) * max(v1[],1)),(v2[] * v3[]))
        v32[] := (v31[] > (0.04 * (v2[] * v3[])))
        return v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v32,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30
    end
end)

function kernel_f81c133e1b9e4068bc9645f42e1a87d1(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v29, v30, v31, v32)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0, Int64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v10 = Finch.Scalar{false, Bool}(glam_scalar_value(v10))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v15))
    glam_s_v16 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v16))
    glam_s_v20 = Finch.Scalar{false, Bool}(glam_scalar_value(v20))
    glam_s_v25 = Finch.Scalar{0, Int64}(glam_scalar_value(v25))
    glam_s_v27 = Finch.Scalar{0, Int64}(glam_scalar_value(v27))
    glam_s_v31 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v31))
    glam_s_v32 = Finch.Scalar{false, Bool}(glam_scalar_value(v32))
    glam_results = kernel_f81c133e1b9e4068bc9645f42e1a87d1_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, v9, glam_s_v10, v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, glam_s_v16, v17, v18, v19, glam_s_v20, v21, v22, v23, v24, glam_s_v25, v26, glam_s_v27, v28, v29, v30, glam_s_v31, glam_s_v32)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v16, glam_s_v16)
    glam_scalar_store!(v20, glam_s_v20)
    glam_scalar_store!(v25, glam_s_v25)
    glam_scalar_store!(v27, glam_s_v27)
    glam_scalar_store!(v31, glam_s_v31)
    glam_scalar_store!(v32, glam_s_v32)
    return map(x -> x === glam_s_v32 ? v32 : x === glam_s_v31 ? v31 : x === glam_s_v27 ? v27 : x === glam_s_v25 ? v25 : x === glam_s_v20 ? v20 : x === glam_s_v16 ? v16 : x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v10 ? v10 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 82
# arguments: ##frontier#30637_alt#30725 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#30648_stored#30656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30753 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30783 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30844 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30637_in_dense#30728 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#30648 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30653 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30737 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30767 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30828 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30637 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30677 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30680 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30661 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier_alt#30661_nnz_count#30665 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#30648_stored#30656, ##G_T#30648_stored#30753, ##G_T#30648_stored#30783, ##G_T#30648_stored#30813, ##G_T#30648_stored#30844, ##frontier#30637_alt#30725, ##frontier#30637_in_dense#30728, #G_T#30648, #G_stored#30653, #G_stored#30737, #G_stored#30767, #G_stored#30797, #G_stored#30828, #frontier#30637, #frontier_alt#30661, #unvisited_alt#30677, #unvisited_in_dense#30680, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ##frontier_alt#30661_nnz_count#30665
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{false, Bool}(false)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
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
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v27 = Finch.Scalar{0, Int64}(0)
        v28 = 1
        v29 = 1
    Finch.@finch_kernel function kernel_d061b9fa985e4022b0b91ab3937eda62_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29)
        v26 .= 0.0
        v27 .= 0
        for v55 = 1:v28
            for v56 = 1:v29
                let v57 = v0[v56,v55]
                    v26[v56,v55] <<Finch.initwrite(0.0)>>= v57
                    v27[] += !isequal(v57,0.0)
                end
            end
        end
        return v1,v2,v3,v4,v5,v0,v6,v7,v8,v9,v10,v11,v12,v13,v26,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v27
    end
end)

function kernel_d061b9fa985e4022b0b91ab3937eda62(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v29)
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v15 = Finch.Scalar{false, Bool}(glam_scalar_value(v15))
    glam_s_v20 = Finch.Scalar{0, Int64}(glam_scalar_value(v20))
    glam_s_v22 = Finch.Scalar{0, Int64}(glam_scalar_value(v22))
    glam_s_v27 = Finch.Scalar{0, Int64}(glam_scalar_value(v27))
    glam_results = kernel_d061b9fa985e4022b0b91ab3937eda62_scalars(v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, glam_s_v15, v16, v17, v18, v19, glam_s_v20, v21, glam_s_v22, v23, v24, v25, v26, glam_s_v27, v28, v29)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v20, glam_s_v20)
    glam_scalar_store!(v22, glam_s_v22)
    glam_scalar_store!(v27, glam_s_v27)
    return map(x -> x === glam_s_v27 ? v27 : x === glam_s_v22 ? v22 : x === glam_s_v20 ? v20 : x === glam_s_v15 ? v15 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 83
# arguments: ##frontier_alt#30661_stored#30672 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#30661_stored#30673 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#30661_size#30674 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier_alt#30661_size#30675 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#30648_stored#30656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30753 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30783 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30844 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30637_alt#30725 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30637_in_dense#30728 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#30648 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30653 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30737 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30767 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30828 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30637 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30661 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30677 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30680 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_use_dense#30666 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_to_sparse#30676 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30648_stored#30656, ##G_T#30648_stored#30753, ##G_T#30648_stored#30783, ##G_T#30648_stored#30813, ##G_T#30648_stored#30844, ##frontier#30637_alt#30725, ##frontier#30637_in_dense#30728, #G_T#30648, #G_stored#30653, #G_stored#30737, #G_stored#30767, #G_stored#30797, #G_stored#30828, #frontier#30637, #frontier_alt#30661, #frontier_to_sparse#30676, #frontier_use_dense#30666, #unvisited_alt#30677, #unvisited_in_dense#30680, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Scalar{0, Int64}(0)
        v3 = Finch.Scalar{0, Int64}(0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v10 = Finch.Scalar{false, Bool}(false)
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Scalar{0.0, Float64}(0.0)
        v16 = Finch.Scalar{0.0, Float64}(0.0)
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v20 = Finch.Scalar{false, Bool}(false)
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v22 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v25 = Finch.Scalar{0, Int64}(0)
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v27 = Finch.Scalar{0, Int64}(0)
        v28 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v29 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v30 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v31 = Finch.Scalar{false, Bool}(false)
        v32 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_a922359bd5064955a5e6fc3a060f3c8d_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32)
        v31[] := ((v0[] * v1[]) > (0.04 * (v2[] * v3[])))
        v32 .= false
        v32[] <<Finch.initwrite(false)>>= !(v31[])
        return v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v32,v31,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30
    end
end)

function kernel_a922359bd5064955a5e6fc3a060f3c8d(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v29, v30, v31, v32)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0, Int64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v10 = Finch.Scalar{false, Bool}(glam_scalar_value(v10))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v15))
    glam_s_v16 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v16))
    glam_s_v20 = Finch.Scalar{false, Bool}(glam_scalar_value(v20))
    glam_s_v25 = Finch.Scalar{0, Int64}(glam_scalar_value(v25))
    glam_s_v27 = Finch.Scalar{0, Int64}(glam_scalar_value(v27))
    glam_s_v31 = Finch.Scalar{false, Bool}(glam_scalar_value(v31))
    glam_s_v32 = Finch.Scalar{false, Bool}(glam_scalar_value(v32))
    glam_results = kernel_a922359bd5064955a5e6fc3a060f3c8d_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, v9, glam_s_v10, v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, glam_s_v16, v17, v18, v19, glam_s_v20, v21, v22, v23, v24, glam_s_v25, v26, glam_s_v27, v28, v29, v30, glam_s_v31, glam_s_v32)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v16, glam_s_v16)
    glam_scalar_store!(v20, glam_s_v20)
    glam_scalar_store!(v25, glam_s_v25)
    glam_scalar_store!(v27, glam_s_v27)
    glam_scalar_store!(v31, glam_s_v31)
    glam_scalar_store!(v32, glam_s_v32)
    return map(x -> x === glam_s_v32 ? v32 : x === glam_s_v31 ? v31 : x === glam_s_v27 ? v27 : x === glam_s_v25 ? v25 : x === glam_s_v20 ? v20 : x === glam_s_v16 ? v16 : x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v10 ? v10 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 84
# arguments: ##frontier#30637_alt#30725 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#30648_stored#30656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30753 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30783 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30844 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30637_in_dense#30728 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#30648 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30653 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30737 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30767 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30828 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30637 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30661 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_use_dense#30666 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#30677 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30680 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#30648_stored#30656, ##G_T#30648_stored#30753, ##G_T#30648_stored#30783, ##G_T#30648_stored#30813, ##G_T#30648_stored#30844, ##frontier#30637_alt#30725, ##frontier#30637_in_dense#30728, #G_T#30648, #G_stored#30653, #G_stored#30737, #G_stored#30767, #G_stored#30797, #G_stored#30828, #frontier#30637, #frontier_alt#30661, #frontier_use_dense#30666, #unvisited_alt#30677, #unvisited_in_dense#30680, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{false, Bool}(false)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v15 = Finch.Scalar{false, Bool}(false)
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Scalar{false, Bool}(false)
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v22 = Finch.Scalar{0, Int64}(0)
        v23 = Finch.Scalar{0, Int64}(0)
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v27 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v28 = 1
        v29 = 1
    Finch.@finch_kernel function kernel_df8d7d23db0949d49735d7c1de0b609e_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29)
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

function kernel_df8d7d23db0949d49735d7c1de0b609e(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v29)
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v15 = Finch.Scalar{false, Bool}(glam_scalar_value(v15))
    glam_s_v17 = Finch.Scalar{false, Bool}(glam_scalar_value(v17))
    glam_s_v22 = Finch.Scalar{0, Int64}(glam_scalar_value(v22))
    glam_s_v23 = Finch.Scalar{0, Int64}(glam_scalar_value(v23))
    glam_results = kernel_df8d7d23db0949d49735d7c1de0b609e_scalars(v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, glam_s_v15, v16, glam_s_v17, v18, v19, v20, v21, glam_s_v22, glam_s_v23, v24, v25, v26, v27, v28, v29)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v17, glam_s_v17)
    glam_scalar_store!(v22, glam_s_v22)
    glam_scalar_store!(v23, glam_s_v23)
    return map(x -> x === glam_s_v23 ? v23 : x === glam_s_v22 ? v22 : x === glam_s_v17 ? v17 : x === glam_s_v15 ? v15 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 85
# arguments: ##frontier#30637_alt#30725 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#30648_stored#30656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30753 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30783 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30844 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30637_in_dense#30728 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#30648 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30653 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30737 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30767 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30828 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30637 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30661 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_use_dense#30666 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#30677 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30680 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#30648_stored#30656, ##G_T#30648_stored#30753, ##G_T#30648_stored#30783, ##G_T#30648_stored#30813, ##G_T#30648_stored#30844, ##frontier#30637_alt#30725, ##frontier#30637_in_dense#30728, #G_T#30648, #G_stored#30653, #G_stored#30737, #G_stored#30767, #G_stored#30797, #G_stored#30828, #frontier#30637, #frontier_alt#30661, #frontier_use_dense#30666, #unvisited_alt#30677, #unvisited_in_dense#30680, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_df8d7d23db0949d49735d7c1de0b609e

# block kernel 86
# arguments: ##frontier#30637_stored#30669 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30637_stored#30670 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#30661_size#30667 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier_alt#30661_size#30668 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#30648_stored#30656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30753 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30783 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30844 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30637_alt#30725 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30637_in_dense#30728 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#30648 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30653 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30737 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30767 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30828 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30637 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30661 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30677 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30680 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_est#30671 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_use_dense#30666 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30648_stored#30656, ##G_T#30648_stored#30753, ##G_T#30648_stored#30783, ##G_T#30648_stored#30813, ##G_T#30648_stored#30844, ##frontier#30637_alt#30725, ##frontier#30637_in_dense#30728, #G_T#30648, #G_stored#30653, #G_stored#30737, #G_stored#30767, #G_stored#30797, #G_stored#30828, #frontier#30637, #frontier_alt#30661, #frontier_use_dense#30666, #unvisited_alt#30677, #unvisited_in_dense#30680, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_f81c133e1b9e4068bc9645f42e1a87d1

# block kernel 87
# arguments: #frontier#30637 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#30648_stored#30656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30753 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30783 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30844 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30637_alt#30725 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30637_in_dense#30728 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#30648 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30653 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30737 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30767 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30828 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_alt#30677 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30680 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30661 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier_alt#30661_nnz_count#30665 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#30648_stored#30656, ##G_T#30648_stored#30753, ##G_T#30648_stored#30783, ##G_T#30648_stored#30813, ##G_T#30648_stored#30844, ##frontier#30637_alt#30725, ##frontier#30637_in_dense#30728, #G_T#30648, #G_stored#30653, #G_stored#30737, #G_stored#30767, #G_stored#30797, #G_stored#30828, #frontier#30637, #frontier_alt#30661, #unvisited_alt#30677, #unvisited_in_dense#30680, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ##frontier_alt#30661_nnz_count#30665
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v7 = Finch.Scalar{false, Bool}(false)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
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
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v27 = Finch.Scalar{0, Int64}(0)
        v28 = 1
        v29 = 1
    Finch.@finch_kernel function kernel_89265350856c44f1bc3a30fe24d21e03_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29)
        v26 .= 0.0
        v27 .= 0
        for v55 = 1:v28
            for v56 = 1:v29
                let v57 = v0[v56,v55]
                    v26[v56,v55] <<Finch.initwrite(0.0)>>= v57
                    v27[] += !isequal(v57,0.0)
                end
            end
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v0,v26,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v27
    end
end)

function kernel_89265350856c44f1bc3a30fe24d21e03(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v29)
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{false, Bool}(glam_scalar_value(v7))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v15 = Finch.Scalar{false, Bool}(glam_scalar_value(v15))
    glam_s_v20 = Finch.Scalar{0, Int64}(glam_scalar_value(v20))
    glam_s_v22 = Finch.Scalar{0, Int64}(glam_scalar_value(v22))
    glam_s_v27 = Finch.Scalar{0, Int64}(glam_scalar_value(v27))
    glam_results = kernel_89265350856c44f1bc3a30fe24d21e03_scalars(v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, glam_s_v15, v16, v17, v18, v19, glam_s_v20, v21, glam_s_v22, v23, v24, v25, v26, glam_s_v27, v28, v29)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v20, glam_s_v20)
    glam_scalar_store!(v22, glam_s_v22)
    glam_scalar_store!(v27, glam_s_v27)
    return map(x -> x === glam_s_v27 ? v27 : x === glam_s_v22 ? v22 : x === glam_s_v20 ? v20 : x === glam_s_v15 ? v15 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v7 ? v7 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 88
# arguments: ##frontier_alt#30661_stored#30672 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#30661_stored#30673 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#30661_size#30674 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier_alt#30661_size#30675 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#30648_stored#30656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30753 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30783 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30844 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30637_alt#30725 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30637_in_dense#30728 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#30648 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30653 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30737 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30767 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30828 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30637 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30661 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30677 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30680 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_use_dense#30666 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_to_sparse#30676 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30648_stored#30656, ##G_T#30648_stored#30753, ##G_T#30648_stored#30783, ##G_T#30648_stored#30813, ##G_T#30648_stored#30844, ##frontier#30637_alt#30725, ##frontier#30637_in_dense#30728, #G_T#30648, #G_stored#30653, #G_stored#30737, #G_stored#30767, #G_stored#30797, #G_stored#30828, #frontier#30637, #frontier_alt#30661, #frontier_to_sparse#30676, #frontier_use_dense#30666, #unvisited_alt#30677, #unvisited_in_dense#30680, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_a922359bd5064955a5e6fc3a060f3c8d

# block kernel 89
# arguments: #frontier_alt#30661 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#30648_stored#30656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30753 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30783 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30844 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30637_alt#30725 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30637_in_dense#30728 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#30648 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30653 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30737 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30767 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30828 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30637 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_use_dense#30666 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#30677 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30680 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#30648_stored#30656, ##G_T#30648_stored#30753, ##G_T#30648_stored#30783, ##G_T#30648_stored#30813, ##G_T#30648_stored#30844, ##frontier#30637_alt#30725, ##frontier#30637_in_dense#30728, #G_T#30648, #G_stored#30653, #G_stored#30737, #G_stored#30767, #G_stored#30797, #G_stored#30828, #frontier#30637, #frontier_alt#30661, #frontier_use_dense#30666, #unvisited_alt#30677, #unvisited_in_dense#30680, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v7 = Finch.Scalar{false, Bool}(false)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Scalar{false, Bool}(false)
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Scalar{false, Bool}(false)
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v22 = Finch.Scalar{0, Int64}(0)
        v23 = Finch.Scalar{0, Int64}(0)
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v27 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v28 = 1
        v29 = 1
    Finch.@finch_kernel function kernel_1ae825c5bdaa4449a9475ef2aa59838b_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29)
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

function kernel_1ae825c5bdaa4449a9475ef2aa59838b(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v29)
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{false, Bool}(glam_scalar_value(v7))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v15 = Finch.Scalar{false, Bool}(glam_scalar_value(v15))
    glam_s_v17 = Finch.Scalar{false, Bool}(glam_scalar_value(v17))
    glam_s_v22 = Finch.Scalar{0, Int64}(glam_scalar_value(v22))
    glam_s_v23 = Finch.Scalar{0, Int64}(glam_scalar_value(v23))
    glam_results = kernel_1ae825c5bdaa4449a9475ef2aa59838b_scalars(v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, glam_s_v15, v16, glam_s_v17, v18, v19, v20, v21, glam_s_v22, glam_s_v23, v24, v25, v26, v27, v28, v29)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v17, glam_s_v17)
    glam_scalar_store!(v22, glam_s_v22)
    glam_scalar_store!(v23, glam_s_v23)
    return map(x -> x === glam_s_v23 ? v23 : x === glam_s_v22 ? v22 : x === glam_s_v17 ? v17 : x === glam_s_v15 ? v15 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v7 ? v7 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 90
# arguments: #frontier#30637 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#30648_stored#30656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30753 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30783 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30844 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30637_alt#30725 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30637_in_dense#30728 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#30648 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30653 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30737 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30767 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30828 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#30661 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_use_dense#30666 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#30677 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30680 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#30648_stored#30656, ##G_T#30648_stored#30753, ##G_T#30648_stored#30783, ##G_T#30648_stored#30813, ##G_T#30648_stored#30844, ##frontier#30637_alt#30725, ##frontier#30637_in_dense#30728, #G_T#30648, #G_stored#30653, #G_stored#30737, #G_stored#30767, #G_stored#30797, #G_stored#30828, #frontier#30637, #frontier_alt#30661, #frontier_use_dense#30666, #unvisited_alt#30677, #unvisited_in_dense#30680, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v7 = Finch.Scalar{false, Bool}(false)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v15 = Finch.Scalar{false, Bool}(false)
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Scalar{false, Bool}(false)
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v22 = Finch.Scalar{0, Int64}(0)
        v23 = Finch.Scalar{0, Int64}(0)
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v27 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v28 = 1
        v29 = 1
    Finch.@finch_kernel function kernel_ec69446649a042ceb30097a6f85cc704_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29)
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

function kernel_ec69446649a042ceb30097a6f85cc704(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v29)
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{false, Bool}(glam_scalar_value(v7))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v15 = Finch.Scalar{false, Bool}(glam_scalar_value(v15))
    glam_s_v17 = Finch.Scalar{false, Bool}(glam_scalar_value(v17))
    glam_s_v22 = Finch.Scalar{0, Int64}(glam_scalar_value(v22))
    glam_s_v23 = Finch.Scalar{0, Int64}(glam_scalar_value(v23))
    glam_results = kernel_ec69446649a042ceb30097a6f85cc704_scalars(v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, glam_s_v15, v16, glam_s_v17, v18, v19, v20, v21, glam_s_v22, glam_s_v23, v24, v25, v26, v27, v28, v29)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v17, glam_s_v17)
    glam_scalar_store!(v22, glam_s_v22)
    glam_scalar_store!(v23, glam_s_v23)
    return map(x -> x === glam_s_v23 ? v23 : x === glam_s_v22 ? v22 : x === glam_s_v17 ? v17 : x === glam_s_v15 ? v15 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v7 ? v7 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 91
# arguments: #frontier_use_dense#30666 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#30648_stored#30656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30753 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30783 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30844 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30637_alt#30725 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30637_in_dense#30728 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#30648 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30653 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30737 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30767 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30828 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30637 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30661 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30677 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30680 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_in_dense#30664 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30648_stored#30656, ##G_T#30648_stored#30753, ##G_T#30648_stored#30783, ##G_T#30648_stored#30813, ##G_T#30648_stored#30844, ##frontier#30637_alt#30725, ##frontier#30637_in_dense#30728, #G_T#30648, #G_stored#30653, #G_stored#30737, #G_stored#30767, #G_stored#30797, #G_stored#30828, #frontier#30637, #frontier_alt#30661, #frontier_in_dense#30664, #frontier_use_dense#30666, #unvisited_alt#30677, #unvisited_in_dense#30680, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Scalar{false, Bool}(false)
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v7 = Finch.Scalar{false, Bool}(false)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Scalar{false, Bool}(false)
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v22 = Finch.Scalar{0, Int64}(0)
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v24 = Finch.Scalar{0, Int64}(0)
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v27 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v28 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_2140d20036c44e16a817d924b9437f53_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28)
        v28 .= false
        v28[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v28,v0,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27
    end
end)

function kernel_2140d20036c44e16a817d924b9437f53(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{false, Bool}(glam_scalar_value(v7))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v17 = Finch.Scalar{false, Bool}(glam_scalar_value(v17))
    glam_s_v22 = Finch.Scalar{0, Int64}(glam_scalar_value(v22))
    glam_s_v24 = Finch.Scalar{0, Int64}(glam_scalar_value(v24))
    glam_s_v28 = Finch.Scalar{false, Bool}(glam_scalar_value(v28))
    glam_results = kernel_2140d20036c44e16a817d924b9437f53_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, v15, v16, glam_s_v17, v18, v19, v20, v21, glam_s_v22, v23, glam_s_v24, v25, v26, v27, glam_s_v28)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v17, glam_s_v17)
    glam_scalar_store!(v22, glam_s_v22)
    glam_scalar_store!(v24, glam_s_v24)
    glam_scalar_store!(v28, glam_s_v28)
    return map(x -> x === glam_s_v28 ? v28 : x === glam_s_v24 ? v24 : x === glam_s_v22 ? v22 : x === glam_s_v17 ? v17 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v7 ? v7 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 92
# arguments: #frontier_alt#30661 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#30648_stored#30656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30753 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30783 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30844 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30637_alt#30725 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30637_in_dense#30728 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#30648 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30653 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30737 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30767 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30828 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30637 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_in_dense#30664 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#30677 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30680 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nonempty :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30648_stored#30656, ##G_T#30648_stored#30753, ##G_T#30648_stored#30783, ##G_T#30648_stored#30813, ##G_T#30648_stored#30844, ##frontier#30637_alt#30725, ##frontier#30637_in_dense#30728, #G_T#30648, #G_stored#30653, #G_stored#30737, #G_stored#30767, #G_stored#30797, #G_stored#30828, #frontier#30637, #frontier_alt#30661, #frontier_in_dense#30664, #unvisited_alt#30677, #unvisited_in_dense#30680, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v7 = Finch.Scalar{false, Bool}(false)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Scalar{false, Bool}(false)
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Scalar{false, Bool}(false)
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v22 = Finch.Scalar{0, Int64}(0)
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v24 = Finch.Scalar{0, Int64}(0)
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v27 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v28 = Finch.Scalar{false, Bool}(false)
        v29 = 1
        v30 = 1
    Finch.@finch_kernel function kernel_43e5d043d13741d78d761a84c0ebfc1a_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30)
        v28 .= false
        for v56 = 1:v29
            for v57 = 1:v30
                v28[] |= (v0[v57,v56] > 0.0)
            end
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v0,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v28,v25,v26,v27
    end
end)

function kernel_43e5d043d13741d78d761a84c0ebfc1a(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v29, v30)
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{false, Bool}(glam_scalar_value(v7))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v15 = Finch.Scalar{false, Bool}(glam_scalar_value(v15))
    glam_s_v17 = Finch.Scalar{false, Bool}(glam_scalar_value(v17))
    glam_s_v22 = Finch.Scalar{0, Int64}(glam_scalar_value(v22))
    glam_s_v24 = Finch.Scalar{0, Int64}(glam_scalar_value(v24))
    glam_s_v28 = Finch.Scalar{false, Bool}(glam_scalar_value(v28))
    glam_results = kernel_43e5d043d13741d78d761a84c0ebfc1a_scalars(v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, glam_s_v15, v16, glam_s_v17, v18, v19, v20, v21, glam_s_v22, v23, glam_s_v24, v25, v26, v27, glam_s_v28, v29, v30)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v17, glam_s_v17)
    glam_scalar_store!(v22, glam_s_v22)
    glam_scalar_store!(v24, glam_s_v24)
    glam_scalar_store!(v28, glam_s_v28)
    return map(x -> x === glam_s_v28 ? v28 : x === glam_s_v24 ? v24 : x === glam_s_v22 ? v22 : x === glam_s_v17 ? v17 : x === glam_s_v15 ? v15 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v7 ? v7 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 93
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#30648_stored#30656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30753 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30783 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30648_stored#30844 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30637_alt#30725 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30637_in_dense#30728 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#30648 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30653 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30737 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30767 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30828 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30637 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30661 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_in_dense#30664 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#30677 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30680 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nonempty :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30648_stored#30656, ##G_T#30648_stored#30753, ##G_T#30648_stored#30783, ##G_T#30648_stored#30813, ##G_T#30648_stored#30844, ##frontier#30637_alt#30725, ##frontier#30637_in_dense#30728, #G_T#30648, #G_stored#30653, #G_stored#30737, #G_stored#30767, #G_stored#30797, #G_stored#30828, #frontier#30637, #frontier_alt#30661, #frontier_in_dense#30664, #unvisited_alt#30677, #unvisited_in_dense#30680, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v7 = Finch.Scalar{false, Bool}(false)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v16 = Finch.Scalar{false, Bool}(false)
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Scalar{false, Bool}(false)
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v20 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v23 = Finch.Scalar{0, Int64}(0)
        v24 = Finch.Scalar{0, Int64}(0)
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v27 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v28 = Finch.Scalar{false, Bool}(false)
        v29 = 1
        v30 = 1
    Finch.@finch_kernel function kernel_ebba3420fab94888a1b9a1d298d45211_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30)
        v28 .= false
        for v56 = 1:v29
            for v57 = 1:v30
                v28[] |= (v0[v57,v56] > 0.0)
            end
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v0,v24,v28,v25,v26,v27
    end
end)

function kernel_ebba3420fab94888a1b9a1d298d45211(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v29, v30)
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{false, Bool}(glam_scalar_value(v7))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v16 = Finch.Scalar{false, Bool}(glam_scalar_value(v16))
    glam_s_v18 = Finch.Scalar{false, Bool}(glam_scalar_value(v18))
    glam_s_v23 = Finch.Scalar{0, Int64}(glam_scalar_value(v23))
    glam_s_v24 = Finch.Scalar{0, Int64}(glam_scalar_value(v24))
    glam_s_v28 = Finch.Scalar{false, Bool}(glam_scalar_value(v28))
    glam_results = kernel_ebba3420fab94888a1b9a1d298d45211_scalars(v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, v15, glam_s_v16, v17, glam_s_v18, v19, v20, v21, v22, glam_s_v23, glam_s_v24, v25, v26, v27, glam_s_v28, v29, v30)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v16, glam_s_v16)
    glam_scalar_store!(v18, glam_s_v18)
    glam_scalar_store!(v23, glam_s_v23)
    glam_scalar_store!(v24, glam_s_v24)
    glam_scalar_store!(v28, glam_s_v28)
    return map(x -> x === glam_s_v28 ? v28 : x === glam_s_v24 ? v24 : x === glam_s_v23 ? v23 : x === glam_s_v18 ? v18 : x === glam_s_v16 ? v16 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v7 ? v7 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 94
# arguments: #unvisited_in_dense#30680 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#30637_in_dense#30728 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_alt#30724 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#30637_in_dense#30728, #unvisited_in_alt#30724, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_d2955e5e4a934888b252d05596746e16_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v10 .= false
        v10[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v10,v2,v3,v4,v5,v6,v7,v8,v9
    end
end)

function kernel_d2955e5e4a934888b252d05596746e16(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{false, Bool}(glam_scalar_value(v1))
    glam_s_v6 = Finch.Scalar{0, Int64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0, Int64}(glam_scalar_value(v7))
    glam_s_v10 = Finch.Scalar{false, Bool}(glam_scalar_value(v10))
    glam_results = kernel_d2955e5e4a934888b252d05596746e16_scalars(glam_s_v0, glam_s_v1, v2, v3, v4, v5, glam_s_v6, glam_s_v7, v8, v9, glam_s_v10)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v10, glam_s_v10)
    return map(x -> x === glam_s_v10 ? v10 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 95
# arguments: bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #condition#30645 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #condition#30645, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_99b208abf5414340a89f7d85e4311917_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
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

function kernel_99b208abf5414340a89f7d85e4311917(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10)
    glam_s_v1 = Finch.Scalar{0, Int64}(glam_scalar_value(v1))
    glam_s_v5 = Finch.Scalar{0, Int64}(glam_scalar_value(v5))
    glam_s_v8 = Finch.Scalar{false, Bool}(glam_scalar_value(v8))
    glam_results = kernel_99b208abf5414340a89f7d85e4311917_scalars(v0, glam_s_v1, v2, v3, v4, glam_s_v5, v6, v7, glam_s_v8, v9, v10)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v8, glam_s_v8)
    return map(x -> x === glam_s_v8 ? v8 : x === glam_s_v5 ? v5 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 96
# arguments: #W_alt#30852 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #condition#30645 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#30855 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #W_alt#30852, #W_in_dense#30855, #condition#30645, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_c65cf526e73148a1a1673dbd058a4069_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v10[] := false
        return v0,v10,v1,v2,v3,v4,v5,v6,v7,v8,v9
    end
end)

function kernel_c65cf526e73148a1a1673dbd058a4069(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10)
    glam_s_v1 = Finch.Scalar{false, Bool}(glam_scalar_value(v1))
    glam_s_v6 = Finch.Scalar{0, Int64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0, Int64}(glam_scalar_value(v7))
    glam_s_v10 = Finch.Scalar{false, Bool}(glam_scalar_value(v10))
    glam_results = kernel_c65cf526e73148a1a1673dbd058a4069_scalars(v0, glam_s_v1, v2, v3, v4, v5, glam_s_v6, glam_s_v7, v8, v9, glam_s_v10)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v10, glam_s_v10)
    return map(x -> x === glam_s_v10 ? v10 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 97
# arguments: #W_alt#30852 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#30855 :: FiberTensorFType(ElementLevelFType(fv=False)), #condition#30645 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#30868 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_in_dense#30871 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #W_alt#30852, #W_in_dense#30855, #condition#30645, #upd_alt#30868, #upd_in_dense#30871, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_b5a3bda5432a4554a236b5f6d335f050_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12[] := false
        return v0,v1,v2,v3,v12,v4,v5,v6,v7,v8,v9,v10,v11
    end
end)

function kernel_b5a3bda5432a4554a236b5f6d335f050(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12)
    glam_s_v1 = Finch.Scalar{false, Bool}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v12 = Finch.Scalar{false, Bool}(glam_scalar_value(v12))
    glam_results = kernel_b5a3bda5432a4554a236b5f6d335f050_scalars(v0, glam_s_v1, glam_s_v2, v3, v4, v5, v6, v7, glam_s_v8, glam_s_v9, v10, v11, glam_s_v12)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v12, glam_s_v12)
    return map(x -> x === glam_s_v12 ? v12 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 98
# arguments: d :: FiberTensorFType(ElementLevelFType(fv=0)), #H_slice#30631 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), #H_size#30632 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#30633 :: FiberTensorFType(ElementLevelFType(fv=0)), #W_alt#30852 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_alt#30868 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #init_arg#30646 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #H_size#30632, #H_size#30633, #H_slice#30631, #W_alt#30852, #upd_alt#30868, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_24fcc7072b914a698a5199c1f533d88f_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v17,v18)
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

function kernel_24fcc7072b914a698a5199c1f533d88f(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v17, v18)
    glam_s_v0 = Finch.Scalar{0, Int64}(glam_scalar_value(v0))
    glam_s_v3 = Finch.Scalar{0, Int64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0, Int64}(glam_scalar_value(v4))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_results = kernel_24fcc7072b914a698a5199c1f533d88f_scalars(glam_s_v0, v1, v2, glam_s_v3, glam_s_v4, v5, v6, v7, v8, v9, glam_s_v10, v11, v12, glam_s_v13, v17, v18)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v13, glam_s_v13)
    return map(x -> x === glam_s_v13 ? v13 : x === glam_s_v10 ? v10 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 99
# arguments: ##H_slice#30631_stored#30860 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##H_slice#30631_stored#30861 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##W_alt#30852_size#30858 :: FiberTensorFType(ElementLevelFType(fv=0)), ##W_alt#30852_size#30859 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#30632 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#30633 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_slice#30631 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #W_alt#30852 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_alt#30868 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #W_est#30862 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #W_use_dense#30857 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #H_size#30632, #H_size#30633, #H_slice#30631, #W_alt#30852, #W_use_dense#30857, #upd_alt#30868, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_0160bf0d690f49f6b4a364eecb8f8656_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v17[] := min((v0[] * v1[]),(v2[] * v3[]))
        v18[] := (v17[] > (0.04 * (v2[] * v3[])))
        return v4,v5,v6,v7,v18,v8,v9,v10,v11,v12,v13,v14,v15,v16
    end
end)

function kernel_0160bf0d690f49f6b4a364eecb8f8656(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18)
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
    glam_results = kernel_0160bf0d690f49f6b4a364eecb8f8656_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, v7, v8, v9, v10, v11, v12, glam_s_v13, glam_s_v14, v15, v16, glam_s_v17, glam_s_v18)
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

# block kernel 100
# arguments: #H_slice#30631 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #H_size#30632 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#30633 :: FiberTensorFType(ElementLevelFType(fv=0)), #upd_alt#30868 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #W_alt#30852 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##W_alt#30852_nnz_count#30856 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #H_size#30632, #H_size#30633, #W_alt#30852, #upd_alt#30868, G, H, W, bc_update, d, nS0, paths, upd, ##W_alt#30852_nnz_count#30856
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
    Finch.@finch_kernel function kernel_c35450a1afd54ddd9865919af3476d4a_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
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

function kernel_c35450a1afd54ddd9865919af3476d4a(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15)
    glam_s_v3 = Finch.Scalar{0, Int64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0, Int64}(glam_scalar_value(v4))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_results = kernel_c35450a1afd54ddd9865919af3476d4a_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, v5, v6, v7, v8, glam_s_v9, glam_s_v10, v11, v12, glam_s_v13, v14, v15)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v13, glam_s_v13)
    return map(x -> x === glam_s_v13 ? v13 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 101
# arguments: ##W_alt#30852_stored#30863 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##W_alt#30852_stored#30864 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##W_alt#30852_size#30865 :: FiberTensorFType(ElementLevelFType(fv=0)), ##W_alt#30852_size#30866 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#30632 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#30633 :: FiberTensorFType(ElementLevelFType(fv=0)), #W_alt#30852 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_alt#30868 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #W_use_dense#30857 :: FiberTensorFType(ElementLevelFType(fv=False)), #W_to_sparse#30867 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #H_size#30632, #H_size#30633, #W_alt#30852, #W_to_sparse#30867, #W_use_dense#30857, #upd_alt#30868, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_46a8c20f996e4c9dad0436e14408b40e_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v16[] := ((v0[] * v1[]) > (0.04 * (v2[] * v3[])))
        v17 .= false
        v17[] <<Finch.initwrite(false)>>= !(v16[])
        return v4,v5,v6,v17,v16,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

function kernel_46a8c20f996e4c9dad0436e14408b40e(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17)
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
    glam_results = kernel_46a8c20f996e4c9dad0436e14408b40e_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, v7, v8, v9, v10, v11, glam_s_v12, glam_s_v13, v14, v15, glam_s_v16, glam_s_v17)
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

# block kernel 102
# arguments: #W_alt#30852 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #H_size#30632 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#30633 :: FiberTensorFType(ElementLevelFType(fv=0)), #W_use_dense#30857 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#30868 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: #H_size#30632, #H_size#30633, #W_alt#30852, #W_use_dense#30857, #upd_alt#30868, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_84b734e09b824f9e98e997c8dbfe23a5_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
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

function kernel_84b734e09b824f9e98e997c8dbfe23a5(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14)
    glam_s_v1 = Finch.Scalar{0, Int64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_results = kernel_84b734e09b824f9e98e997c8dbfe23a5_scalars(v0, glam_s_v1, glam_s_v2, glam_s_v3, v4, v5, v6, v7, glam_s_v8, glam_s_v9, v10, v11, v12, v13, v14)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    return map(x -> x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 103
# arguments: #H_slice#30631 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #H_size#30632 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#30633 :: FiberTensorFType(ElementLevelFType(fv=0)), #W_alt#30852 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_use_dense#30857 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#30868 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: #H_size#30632, #H_size#30633, #W_alt#30852, #W_use_dense#30857, #upd_alt#30868, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_ded9977da00e4bd98182e5f948c86d05_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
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

function kernel_ded9977da00e4bd98182e5f948c86d05(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15)
    glam_s_v3 = Finch.Scalar{0, Int64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0, Int64}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_results = kernel_ded9977da00e4bd98182e5f948c86d05_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, v5, glam_s_v6, v7, v8, v9, glam_s_v10, glam_s_v11, v12, v13, v14, v15)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    return map(x -> x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v6 ? v6 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 104
# arguments: #W_use_dense#30857 :: FiberTensorFType(ElementLevelFType(fv=False)), #H_size#30632 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#30633 :: FiberTensorFType(ElementLevelFType(fv=0)), #W_alt#30852 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_alt#30868 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#30855 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #H_size#30632, #H_size#30633, #W_alt#30852, #W_in_dense#30855, #W_use_dense#30857, #upd_alt#30868, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_b0d16769aab94e55b0daa28d31f9a751_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v13,v0,v4,v5,v6,v7,v8,v9,v10,v11,v12
    end
end)

function kernel_b0d16769aab94e55b0daa28d31f9a751(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0, Int64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v13 = Finch.Scalar{false, Bool}(glam_scalar_value(v13))
    glam_results = kernel_b0d16769aab94e55b0daa28d31f9a751_scalars(glam_s_v0, glam_s_v1, glam_s_v2, v3, v4, v5, v6, v7, v8, glam_s_v9, glam_s_v10, v11, v12, glam_s_v13)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v13, glam_s_v13)
    return map(x -> x === glam_s_v13 ? v13 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 105
# arguments: d :: FiberTensorFType(ElementLevelFType(fv=0)), #H_slice#30634 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), #W_alt#30852 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#30855 :: FiberTensorFType(ElementLevelFType(fv=False)), #W_use_dense#30857 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#30868 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #init_arg#30647 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #H_slice#30634, #W_alt#30852, #W_in_dense#30855, #W_use_dense#30857, #upd_alt#30868, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_3ab2a2cc2c4f444b95324ec522c5a5bf_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v17,v18)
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

function kernel_3ab2a2cc2c4f444b95324ec522c5a5bf(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v17, v18)
    glam_s_v0 = Finch.Scalar{0, Int64}(glam_scalar_value(v0))
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_results = kernel_3ab2a2cc2c4f444b95324ec522c5a5bf_scalars(glam_s_v0, v1, v2, v3, glam_s_v4, glam_s_v5, v6, v7, v8, v9, glam_s_v10, v11, v12, glam_s_v13, v17, v18)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v13, glam_s_v13)
    return map(x -> x === glam_s_v13 ? v13 : x === glam_s_v10 ? v10 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 106
# arguments: ##H_slice#30634_stored#30876 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##H_slice#30634_stored#30877 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##upd_alt#30868_size#30874 :: FiberTensorFType(ElementLevelFType(fv=0)), ##upd_alt#30868_size#30875 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_slice#30634 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #W_alt#30852 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#30855 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#30868 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_est#30878 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #upd_use_dense#30873 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #H_slice#30634, #W_alt#30852, #W_in_dense#30855, #upd_alt#30868, #upd_use_dense#30873, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_a732e0068d504d19b28880edb347d716_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v16[] := min((v0[] * v1[]),(v2[] * v3[]))
        v17[] := (v16[] > (0.04 * (v2[] * v3[])))
        return v4,v5,v6,v7,v17,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

function kernel_a732e0068d504d19b28880edb347d716(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0, Int64}(glam_scalar_value(v3))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_s_v16 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v16))
    glam_s_v17 = Finch.Scalar{false, Bool}(glam_scalar_value(v17))
    glam_results = kernel_a732e0068d504d19b28880edb347d716_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, v4, v5, glam_s_v6, v7, v8, v9, v10, v11, glam_s_v12, glam_s_v13, v14, v15, glam_s_v16, glam_s_v17)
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

# block kernel 107
# arguments: #H_slice#30634 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #W_alt#30852 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#30855 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_alt#30868 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##upd_alt#30868_nnz_count#30872 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #W_alt#30852, #W_in_dense#30855, #upd_alt#30868, G, H, W, bc_update, d, nS0, paths, upd, ##upd_alt#30868_nnz_count#30872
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
    Finch.@finch_kernel function kernel_cb514b019e954d2789a7d04afbbbc71d_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v16)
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

function kernel_cb514b019e954d2789a7d04afbbbc71d(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v16)
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v7 = Finch.Scalar{0, Int64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_results = kernel_cb514b019e954d2789a7d04afbbbc71d_scalars(v0, v1, v2, glam_s_v3, v4, v5, v6, glam_s_v7, glam_s_v8, v9, v10, v11, glam_s_v12, v13, v14, v16)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v12, glam_s_v12)
    return map(x -> x === glam_s_v12 ? v12 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 108
# arguments: ##upd_alt#30868_stored#30879 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##upd_alt#30868_stored#30880 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##upd_alt#30868_size#30881 :: FiberTensorFType(ElementLevelFType(fv=0)), ##upd_alt#30868_size#30882 :: FiberTensorFType(ElementLevelFType(fv=0)), #W_alt#30852 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#30855 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#30868 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_use_dense#30873 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_to_sparse#30883 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #W_alt#30852, #W_in_dense#30855, #upd_alt#30868, #upd_to_sparse#30883, #upd_use_dense#30873, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_3bed564bd0c94f6d9b179417044cf332_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v15[] := ((v0[] * v1[]) > (0.04 * (v2[] * v3[])))
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= !(v15[])
        return v4,v5,v6,v16,v15,v7,v8,v9,v10,v11,v12,v13,v14
    end
end)

function kernel_3bed564bd0c94f6d9b179417044cf332(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0, Int64}(glam_scalar_value(v3))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_s_v15 = Finch.Scalar{false, Bool}(glam_scalar_value(v15))
    glam_s_v16 = Finch.Scalar{false, Bool}(glam_scalar_value(v16))
    glam_results = kernel_3bed564bd0c94f6d9b179417044cf332_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, v4, glam_s_v5, v6, v7, v8, v9, v10, glam_s_v11, glam_s_v12, v13, v14, glam_s_v15, glam_s_v16)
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

# block kernel 109
# arguments: #upd_alt#30868 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_alt#30852 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#30855 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_use_dense#30873 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: #W_alt#30852, #W_in_dense#30855, #upd_alt#30868, #upd_use_dense#30873, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_a50f680c50d4428d9a5b33551572eb1e_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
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

function kernel_a50f680c50d4428d9a5b33551572eb1e(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_results = kernel_a50f680c50d4428d9a5b33551572eb1e_scalars(v0, v1, glam_s_v2, glam_s_v3, v4, v5, v6, v7, glam_s_v8, glam_s_v9, v10, v11, v12, v13)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    return map(x -> x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 110
# arguments: #H_slice#30634 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #W_alt#30852 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#30855 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#30868 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_use_dense#30873 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: #W_alt#30852, #W_in_dense#30855, #upd_alt#30868, #upd_use_dense#30873, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_0e57837860be4aef9024dbae29de27ac_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v16)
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

function kernel_0e57837860be4aef9024dbae29de27ac(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v16)
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_results = kernel_0e57837860be4aef9024dbae29de27ac_scalars(v0, v1, v2, glam_s_v3, v4, glam_s_v5, v6, v7, v8, glam_s_v9, glam_s_v10, v11, v12, v13, v14, v16)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    return map(x -> x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v5 ? v5 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 111
# arguments: #upd_use_dense#30873 :: FiberTensorFType(ElementLevelFType(fv=False)), #W_alt#30852 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#30855 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#30868 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_in_dense#30871 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #W_alt#30852, #W_in_dense#30855, #upd_alt#30868, #upd_in_dense#30871, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_1af574a0945f46758397369f80eaba99_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v12,v4,v5,v6,v7,v8,v9,v10,v11
    end
end)

function kernel_1af574a0945f46758397369f80eaba99(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v12 = Finch.Scalar{false, Bool}(glam_scalar_value(v12))
    glam_results = kernel_1af574a0945f46758397369f80eaba99_scalars(glam_s_v0, v1, glam_s_v2, v3, v4, v5, v6, v7, glam_s_v8, glam_s_v9, v10, v11, glam_s_v12)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v12, glam_s_v12)
    return map(x -> x === glam_s_v12 ? v12 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v2 ? v2 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 112
# arguments: ##H_slice#30634_stored#30887 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##H_slice#30634_stored#30888 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##upd_alt#30868_size#30885 :: FiberTensorFType(ElementLevelFType(fv=0)), ##upd_alt#30868_size#30886 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_slice#30634 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #W_alt#30852 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#30855 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#30868 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_est#30889 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #upd_use_dense#30884 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #H_slice#30634, #W_alt#30852, #W_in_dense#30855, #upd_alt#30868, #upd_use_dense#30884, G, H, W, bc_update, d, nS0, paths, upd
# reuses kernel_a732e0068d504d19b28880edb347d716

# block kernel 113
# arguments: #H_slice#30634 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #W_alt#30852 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#30855 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_alt#30868 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##upd_alt#30868_nnz_count#30872 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #W_alt#30852, #W_in_dense#30855, #upd_alt#30868, G, H, W, bc_update, d, nS0, paths, upd, ##upd_alt#30868_nnz_count#30872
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
    Finch.@finch_kernel function kernel_1a5861c2f9124dee9736c6b61ec4bbaa_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v16)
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

function kernel_1a5861c2f9124dee9736c6b61ec4bbaa(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v16)
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v7 = Finch.Scalar{0, Int64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_results = kernel_1a5861c2f9124dee9736c6b61ec4bbaa_scalars(v0, v1, v2, v3, glam_s_v4, v5, v6, glam_s_v7, glam_s_v8, v9, v10, v11, glam_s_v12, v13, v14, v16)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v12, glam_s_v12)
    return map(x -> x === glam_s_v12 ? v12 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 114
# arguments: ##upd_alt#30868_stored#30890 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##upd_alt#30868_stored#30891 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##upd_alt#30868_size#30892 :: FiberTensorFType(ElementLevelFType(fv=0)), ##upd_alt#30868_size#30893 :: FiberTensorFType(ElementLevelFType(fv=0)), #W_alt#30852 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#30855 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#30868 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_use_dense#30884 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_to_sparse#30894 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #W_alt#30852, #W_in_dense#30855, #upd_alt#30868, #upd_to_sparse#30894, #upd_use_dense#30884, G, H, W, bc_update, d, nS0, paths, upd
# reuses kernel_3bed564bd0c94f6d9b179417044cf332

# block kernel 115
# arguments: #upd_alt#30868 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_alt#30852 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#30855 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_use_dense#30884 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: #W_alt#30852, #W_in_dense#30855, #upd_alt#30868, #upd_use_dense#30884, G, H, W, bc_update, d, nS0, paths, upd
# reuses kernel_a50f680c50d4428d9a5b33551572eb1e

# block kernel 116
# arguments: #H_slice#30634 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #W_alt#30852 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#30855 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#30868 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_use_dense#30884 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: #W_alt#30852, #W_in_dense#30855, #upd_alt#30868, #upd_use_dense#30884, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_97b4e8f6f4d544858f9c77f12bca4f01_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v16)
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

function kernel_97b4e8f6f4d544858f9c77f12bca4f01(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v16)
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_results = kernel_97b4e8f6f4d544858f9c77f12bca4f01_scalars(v0, v1, v2, v3, glam_s_v4, v5, glam_s_v6, v7, v8, glam_s_v9, glam_s_v10, v11, v12, v13, v14, v16)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    return map(x -> x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v6 ? v6 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 117
# arguments: #upd_use_dense#30884 :: FiberTensorFType(ElementLevelFType(fv=False)), #W_alt#30852 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#30855 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#30868 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_in_dense#30871 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #W_alt#30852, #W_in_dense#30855, #upd_alt#30868, #upd_in_dense#30871, G, H, W, bc_update, d, nS0, paths, upd
# reuses kernel_1af574a0945f46758397369f80eaba99

# block kernel 118
# arguments: bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_alt#30868 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_alt#30852 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#30855 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_in_dense#30871 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: #W_alt#30852, #W_in_dense#30855, #upd_alt#30868, #upd_in_dense#30871, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_ac16f3b0f50c4f10bd0263d155d0e746_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        for v29 = 1:v12
            for v30 = 1:v13
                v0[v30,v29] += (v1[v30,v29] * v2[v30,v29])
            end
        end
        return v3,v4,v1,v5,v6,v7,v8,v0,v9,v10,v2,v11
    end
end)

function kernel_ac16f3b0f50c4f10bd0263d155d0e746(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13)
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_results = kernel_ac16f3b0f50c4f10bd0263d155d0e746_scalars(v0, v1, v2, v3, glam_s_v4, glam_s_v5, v6, v7, v8, glam_s_v9, glam_s_v10, v11, v12, v13)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    return map(x -> x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 119
# arguments: bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_alt#30852 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#30855 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#30868 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_in_dense#30871 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #W_alt#30852, #W_in_dense#30855, #upd_alt#30868, #upd_in_dense#30871, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_e9fabe70a8ed4d5f810c541210a2c117_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        for v29 = 1:v12
            for v30 = 1:v13
                v0[v30,v29] += (v1[v30,v29] * v2[v30,v29])
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v0,v10,v11,v2,v1
    end
end)

function kernel_e9fabe70a8ed4d5f810c541210a2c117(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13)
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_results = kernel_e9fabe70a8ed4d5f810c541210a2c117_scalars(v0, v1, v2, v3, glam_s_v4, v5, glam_s_v6, v7, v8, v9, glam_s_v10, glam_s_v11, v12, v13)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    return map(x -> x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v6 ? v6 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 120
# arguments: d :: FiberTensorFType(ElementLevelFType(fv=0)), #W_alt#30852 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#30855 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#30868 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_in_dense#30871 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #d#30642 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#30645 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #W_alt#30852, #W_in_dense#30855, #condition#30645, #upd_alt#30868, #upd_in_dense#30871, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_2f2aec13aed441959a3b7d99fff855a5_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v12[] := (v0[] - 1)
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= (v12[] > 2)
        return v1,v2,v13,v3,v4,v5,v6,v7,v8,v12,v9,v10,v11
    end
end)

function kernel_2f2aec13aed441959a3b7d99fff855a5(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13)
    glam_s_v0 = Finch.Scalar{0, Int64}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{false, Bool}(glam_scalar_value(v13))
    glam_results = kernel_2f2aec13aed441959a3b7d99fff855a5_scalars(glam_s_v0, v1, glam_s_v2, v3, glam_s_v4, v5, v6, v7, v8, glam_s_v9, v10, v11, glam_s_v12, glam_s_v13)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    return map(x -> x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v9 ? v9 : x === glam_s_v4 ? v4 : x === glam_s_v2 ? v2 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 121
# arguments: bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), centrality :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #centrality#30640 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0)))
# produces: centrality
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v1 = Finch.Scalar{0, Int64}(0)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v4 = 1
        v5 = 1
    Finch.@finch_kernel function kernel_caf878ef9b9e490388059018cbd8f528_scalars(v0,v1,v2,v3,v4,v5)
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

function kernel_caf878ef9b9e490388059018cbd8f528(v0, v1, v2, v3, v4, v5)
    glam_s_v1 = Finch.Scalar{0, Int64}(glam_scalar_value(v1))
    glam_results = kernel_caf878ef9b9e490388059018cbd8f528_scalars(v0, glam_s_v1, v2, v3, v4, v5)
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
    local nS0, nG0, paths, H, unvisited, _unvisited_nnz_count_30681, bc_update, W, upd, frontier, d, nonempty, _init_arg_30638, _init_arg_30639, _frontier_30637, _G_T_30648, _G_stored_30653, __G_T_30648_stored_30656, _init_arg_30662, _init_arg_30663, _frontier_alt_30661, __frontier_alt_30661_nnz_count_30665, _frontier_in_dense_30664, _init_arg_30678, _init_arg_30679, _unvisited_alt_30677, _unvisited_in_dense_30680, _init_arg_30726, _init_arg_30727, __frontier_30637_alt_30725, ___frontier_30637_alt_30725_nnz_count_30729, __frontier_30637_in_dense_30728, _G_stored_30737, __G_T_30648_stored_30753, _G_stored_30767, __G_T_30648_stored_30783, _G_stored_30797, __G_T_30648_stored_30813, _G_stored_30828, __G_T_30648_stored_30844, _init_arg_30644, _unvisited_size_30683, _unvisited_size_30684, _unvisited_stored_30685, _unvisited_stored_30686, _unvisited_est_30687, _unvisited_use_dense_30682, _unvisited_nnz_delta_31550, _unvisited_stored_30688, _unvisited_stored_30689, _unvisited_size_30690, _unvisited_size_30691, _unvisited_to_sparse_30692, _unvisited_size_30693, _unvisited_size_30694, __unvisited_alt_30677_stored_30695, __unvisited_alt_30677_stored_30696, _unvisited_est_30697, _unvisited_stored_30698, _unvisited_stored_30699, _unvisited_size_30700, _unvisited_size_30701, _unvisited_to_sparse_30702, _frontier_stored_30649, _unvisited_stored_30650, _frontier_stored_30651, _G_size_30652, _unvisited_stored_30654, __G_T_30648_size_30655, _frontier_size_30657, _push_pull_cost_30658, _push_pull_cost_30659, _push_pull_condition_30660, ___frontier_30637_alt_30725_size_30731, ___frontier_30637_alt_30725_size_30732, __frontier_alt_30661_size_30733, _unvisited_stored_30734, __frontier_alt_30661_size_30735, _G_size_30736, _unvisited_stored_30738, __frontier_30637_est_30739, __frontier_30637_use_dense_30730, ___frontier_30637_alt_30725_stored_30740, ___frontier_30637_alt_30725_stored_30741, ___frontier_30637_alt_30725_size_30742, ___frontier_30637_alt_30725_size_30743, __frontier_30637_to_sparse_30744, ___frontier_30637_alt_30725_size_30746, ___frontier_30637_alt_30725_size_30747, __frontier_alt_30661_size_30748, _unvisited_stored_30749, __G_T_30648_size_30750, _unvisited_stored_30751, __frontier_alt_30661_size_30752, __frontier_30637_est_30754, __frontier_30637_use_dense_30745, _short_circuit_33036, ___frontier_30637_alt_30725_stored_30755, ___frontier_30637_alt_30725_stored_30756, ___frontier_30637_alt_30725_size_30757, ___frontier_30637_alt_30725_size_30758, __frontier_30637_to_sparse_30759, _short_circuit_33123, ___frontier_30637_alt_30725_size_30761, ___frontier_30637_alt_30725_size_30762, __frontier_alt_30661_size_30763, __unvisited_alt_30677_size_30764, __frontier_alt_30661_size_30765, _G_size_30766, __unvisited_alt_30677_stored_30768, __frontier_30637_est_30769, __frontier_30637_use_dense_30760, ___frontier_30637_alt_30725_stored_30770, ___frontier_30637_alt_30725_stored_30771, ___frontier_30637_alt_30725_size_30772, ___frontier_30637_alt_30725_size_30773, __frontier_30637_to_sparse_30774, ___frontier_30637_alt_30725_size_30776, ___frontier_30637_alt_30725_size_30777, __frontier_alt_30661_size_30778, __unvisited_alt_30677_size_30779, __G_T_30648_size_30780, __unvisited_alt_30677_stored_30781, __frontier_alt_30661_size_30782, __frontier_30637_est_30784, __frontier_30637_use_dense_30775, _short_circuit_34187, ___frontier_30637_alt_30725_stored_30785, ___frontier_30637_alt_30725_stored_30786, ___frontier_30637_alt_30725_size_30787, ___frontier_30637_alt_30725_size_30788, __frontier_30637_to_sparse_30789, _short_circuit_34274, _unvisited_size_30704, _unvisited_size_30705, _unvisited_stored_30706, _unvisited_stored_30707, _unvisited_est_30708, _unvisited_use_dense_30703, _unvisited_nnz_delta_34788, _unvisited_stored_30709, _unvisited_stored_30710, _unvisited_size_30711, _unvisited_size_30712, _unvisited_to_sparse_30713, _unvisited_size_30714, _unvisited_size_30715, __unvisited_alt_30677_stored_30716, __unvisited_alt_30677_stored_30717, _unvisited_est_30718, _unvisited_stored_30719, _unvisited_stored_30720, _unvisited_size_30721, _unvisited_size_30722, _unvisited_to_sparse_30723, ___frontier_30637_alt_30725_size_30791, ___frontier_30637_alt_30725_size_30792, _frontier_stored_30793, _unvisited_stored_30794, _frontier_stored_30795, _G_size_30796, _unvisited_stored_30798, __frontier_30637_est_30799, __frontier_30637_use_dense_30790, ___frontier_30637_alt_30725_stored_30800, ___frontier_30637_alt_30725_stored_30801, ___frontier_30637_alt_30725_size_30802, ___frontier_30637_alt_30725_size_30803, __frontier_30637_to_sparse_30804, ___frontier_30637_alt_30725_size_30806, ___frontier_30637_alt_30725_size_30807, _frontier_stored_30808, _unvisited_stored_30809, __G_T_30648_size_30810, _unvisited_stored_30811, _frontier_stored_30812, _frontier_size_30814, __frontier_30637_est_30815, __frontier_30637_use_dense_30805, _short_circuit_36276, ___frontier_30637_alt_30725_stored_30816, ___frontier_30637_alt_30725_stored_30817, ___frontier_30637_alt_30725_size_30818, ___frontier_30637_alt_30725_size_30819, __frontier_30637_to_sparse_30820, _short_circuit_36363, ___frontier_30637_alt_30725_size_30822, ___frontier_30637_alt_30725_size_30823, _frontier_stored_30824, __unvisited_alt_30677_size_30825, _frontier_stored_30826, _G_size_30827, __unvisited_alt_30677_stored_30829, __frontier_30637_est_30830, __frontier_30637_use_dense_30821, ___frontier_30637_alt_30725_stored_30831, ___frontier_30637_alt_30725_stored_30832, ___frontier_30637_alt_30725_size_30833, ___frontier_30637_alt_30725_size_30834, __frontier_30637_to_sparse_30835, ___frontier_30637_alt_30725_size_30837, ___frontier_30637_alt_30725_size_30838, _frontier_stored_30839, __unvisited_alt_30677_size_30840, __G_T_30648_size_30841, __unvisited_alt_30677_stored_30842, _frontier_stored_30843, _frontier_size_30845, __frontier_30637_est_30846, __frontier_30637_use_dense_30836, _short_circuit_37429, ___frontier_30637_alt_30725_stored_30847, ___frontier_30637_alt_30725_stored_30848, ___frontier_30637_alt_30725_size_30849, ___frontier_30637_alt_30725_size_30850, __frontier_30637_to_sparse_30851, _short_circuit_37516, __frontier_alt_30661_size_30667, __frontier_alt_30661_size_30668, __frontier_30637_stored_30669, __frontier_30637_stored_30670, _frontier_est_30671, _frontier_use_dense_30666, __frontier_alt_30661_stored_30672, __frontier_alt_30661_stored_30673, __frontier_alt_30661_size_30674, __frontier_alt_30661_size_30675, _frontier_to_sparse_30676, _unvisited_in_alt_30724, _condition_30645, _init_arg_30853, _init_arg_30854, _W_alt_30852, __W_alt_30852_nnz_count_30856, _W_in_dense_30855, _init_arg_30869, _init_arg_30870, _upd_alt_30868, __upd_alt_30868_nnz_count_30872, _upd_in_dense_30871, _H_size_30632, _H_size_30633, _H_slice_30631, _init_arg_30646, __W_alt_30852_size_30858, __W_alt_30852_size_30859, __H_slice_30631_stored_30860, __H_slice_30631_stored_30861, _W_est_30862, _W_use_dense_30857, __W_alt_30852_stored_30863, __W_alt_30852_stored_30864, __W_alt_30852_size_30865, __W_alt_30852_size_30866, _W_to_sparse_30867, _H_slice_30634, _init_arg_30647, __upd_alt_30868_size_30874, __upd_alt_30868_size_30875, __H_slice_30634_stored_30876, __H_slice_30634_stored_30877, _upd_est_30878, _upd_use_dense_30873, __upd_alt_30868_stored_30879, __upd_alt_30868_stored_30880, __upd_alt_30868_size_30881, __upd_alt_30868_size_30882, _upd_to_sparse_30883, __upd_alt_30868_size_30885, __upd_alt_30868_size_30886, __H_slice_30634_stored_30887, __H_slice_30634_stored_30888, _upd_est_30889, _upd_use_dense_30884, __upd_alt_30868_stored_30890, __upd_alt_30868_stored_30891, __upd_alt_30868_size_30892, __upd_alt_30868_size_30893, _upd_to_sparse_30894, _d_30642, centrality, _centrality_30640
    glam_args = (G, S, )
    nS0 = glam_size(S, 0)
    nG0 = glam_size(G, 0)
    paths = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(nS0[]) * Int(nG0[]))), Int(nG0[])), Int(nS0[])))
    H = Finch.Tensor(Finch.SparseHashLevel{Int64}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, fill(Bool(false), 0)), Int(nG0[]), Finch.PlusOneVector(zeros(Int64, 0 * Int(nS0[]) + 1)), Finch.PlusOneVector(Int64[])), Int(nS0[])), Int(nG0[]), 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(zeros(Int64, 2)), UInt8[], Int64[], Tuple{Int64,Int64,UInt8}[], Int64[], zeros(Int, 1)))
    unvisited = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(nS0[]) * Int(nG0[]))), Int(nG0[])), Int(nS0[])))
    _unvisited_nnz_count_30681 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
    _unvisited_nnz_count_30681 = glam_release!(_unvisited_nnz_count_30681, glam_args)
    bc_update = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(nS0[]) * Int(nG0[]))), Int(nG0[])), Int(nS0[])))
    W = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(nS0[]) * Int(nG0[]))), Int(nG0[]), Finch.PlusOneVector(zeros(Int64, Int(nS0[]) + 1)), zeros(Bool, Int(nS0[]) * Int(nG0[])), Finch.PlusOneVector(Int64[])), Int(nS0[])))
    upd = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(nS0[]) * Int(nG0[]))), Int(nG0[]), Finch.PlusOneVector(zeros(Int64, Int(nS0[]) + 1)), zeros(Bool, Int(nS0[]) * Int(nG0[])), Finch.PlusOneVector(Int64[])), Int(nS0[])))
    nG0 = glam_release!(nG0, glam_args)
    frontier = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(S, 0), finch_size(S, 1), ))
    d = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    nonempty = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    _unvisited_nnz_count_30681 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    (G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, _unvisited_nnz_count_30681, ) = kernel_14f43334745147a28c76e2696bed1144(S, paths, unvisited, G, H, W, bc_update, nS0, upd, frontier, d, nonempty, _unvisited_nnz_count_30681, finch_size(S, 0), finch_size(S, 1), finch_size(unvisited, 0), finch_size(unvisited, 1))
    _init_arg_30638 = glam_size(frontier, 0)
    _init_arg_30639 = glam_size(frontier, 1)
    _frontier_30637 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(_init_arg_30638[]) * Int(_init_arg_30639[]))), Int(_init_arg_30639[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_30638[]) + 1)), zeros(Bool, Int(_init_arg_30638[]) * Int(_init_arg_30639[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_30638[])))
    _init_arg_30638 = glam_release!(_init_arg_30638, glam_args)
    _init_arg_30639 = glam_release!(_init_arg_30639, glam_args)
    _G_T_30648 = glam_transpose(G, (1, 0,))
    _G_stored_30653 = glam_dimension_size(G, 1)
    __G_T_30648_stored_30656 = glam_dimension_size(_G_T_30648, 1)
    _init_arg_30662 = glam_size(frontier, 0)
    _init_arg_30663 = glam_size(frontier, 1)
    _frontier_alt_30661 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(_init_arg_30662[]) * Int(_init_arg_30663[]))), Int(_init_arg_30663[])), Int(_init_arg_30662[])))
    _init_arg_30662 = glam_release!(_init_arg_30662, glam_args)
    _init_arg_30663 = glam_release!(_init_arg_30663, glam_args)
    __frontier_alt_30661_nnz_count_30665 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
    _frontier_in_dense_30664 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (__G_T_30648_stored_30656, _G_T_30648, _G_stored_30653, _frontier_30637, _frontier_alt_30661, _frontier_in_dense_30664, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, ) = kernel_8390ad473f20473d836cef3c13288b9f(__G_T_30648_stored_30656, _G_T_30648, _G_stored_30653, _frontier_30637, _frontier_alt_30661, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, _frontier_in_dense_30664)
    _init_arg_30678 = glam_size(unvisited, 0)
    _init_arg_30679 = glam_size(unvisited, 1)
    _unvisited_alt_30677 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_30678[]) * Int(_init_arg_30679[]))), Int(_init_arg_30679[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_30678[]) + 1)), zeros(Bool, Int(_init_arg_30678[]) * Int(_init_arg_30679[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_30678[])))
    _init_arg_30678 = glam_release!(_init_arg_30678, glam_args)
    _init_arg_30679 = glam_release!(_init_arg_30679, glam_args)
    _unvisited_in_dense_30680 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (__G_T_30648_stored_30656, _G_T_30648, _G_stored_30653, _frontier_30637, _frontier_alt_30661, _frontier_in_dense_30664, _unvisited_alt_30677, _unvisited_in_dense_30680, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, ) = kernel_a76064f376914b3da4d75191e15a6739(__G_T_30648_stored_30656, _G_T_30648, _G_stored_30653, _frontier_30637, _frontier_alt_30661, _frontier_in_dense_30664, _unvisited_alt_30677, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, _unvisited_in_dense_30680)
    _init_arg_30726 = glam_size(_frontier_30637, 0)
    _init_arg_30727 = glam_size(_frontier_30637, 1)
    __frontier_30637_alt_30725 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(_init_arg_30726[]) * Int(_init_arg_30727[]))), Int(_init_arg_30727[])), Int(_init_arg_30726[])))
    _init_arg_30726 = glam_release!(_init_arg_30726, glam_args)
    _init_arg_30727 = glam_release!(_init_arg_30727, glam_args)
    ___frontier_30637_alt_30725_nnz_count_30729 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
    __frontier_30637_in_dense_30728 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (__G_T_30648_stored_30656, __frontier_30637_alt_30725, __frontier_30637_in_dense_30728, _G_T_30648, _G_stored_30653, _frontier_30637, _frontier_alt_30661, _frontier_in_dense_30664, _unvisited_alt_30677, _unvisited_in_dense_30680, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, ) = kernel_ef3d76fc2a7f407eab6216c5dbff54fb(__G_T_30648_stored_30656, __frontier_30637_alt_30725, _G_T_30648, _G_stored_30653, _frontier_30637, _frontier_alt_30661, _frontier_in_dense_30664, _unvisited_alt_30677, _unvisited_in_dense_30680, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, __frontier_30637_in_dense_30728)
    _G_stored_30737 = glam_dimension_size(G, 1)
    __G_T_30648_stored_30753 = glam_dimension_size(_G_T_30648, 1)
    _G_stored_30767 = glam_dimension_size(G, 1)
    __G_T_30648_stored_30783 = glam_dimension_size(_G_T_30648, 1)
    _G_stored_30797 = glam_dimension_size(G, 1)
    __G_T_30648_stored_30813 = glam_dimension_size(_G_T_30648, 1)
    _G_stored_30828 = glam_dimension_size(G, 1)
    __G_T_30648_stored_30844 = glam_dimension_size(_G_T_30648, 1)
    while nonempty[]
        nonempty = glam_release!(nonempty, glam_args)
        (__G_T_30648_stored_30656, __G_T_30648_stored_30753, __G_T_30648_stored_30783, __G_T_30648_stored_30813, __G_T_30648_stored_30844, __frontier_30637_alt_30725, _G_T_30648, _G_stored_30653, _G_stored_30737, _G_stored_30767, _G_stored_30797, _G_stored_30828, _frontier_30637, _frontier_alt_30661, _frontier_in_dense_30664, _unvisited_alt_30677, _unvisited_in_dense_30680, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_2c6aa71e3a30436eaf274ed749b3ecb8(d, __G_T_30648_stored_30656, __G_T_30648_stored_30753, __G_T_30648_stored_30783, __G_T_30648_stored_30813, __G_T_30648_stored_30844, __frontier_30637_alt_30725, _G_T_30648, _G_stored_30653, _G_stored_30737, _G_stored_30767, _G_stored_30797, _G_stored_30828, _frontier_30637, _frontier_alt_30661, _frontier_in_dense_30664, _unvisited_alt_30677, _unvisited_in_dense_30680, G, H, W, bc_update, frontier, nS0, paths, unvisited, upd)
        __frontier_30637_in_dense_30728 = glam_release!(__frontier_30637_in_dense_30728, glam_args)
        if _frontier_in_dense_30664[]
            _frontier_in_dense_30664 = glam_release!(_frontier_in_dense_30664, glam_args)
            _init_arg_30644 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (__G_T_30648_stored_30656, __G_T_30648_stored_30753, __G_T_30648_stored_30783, __G_T_30648_stored_30813, __G_T_30648_stored_30844, __frontier_30637_alt_30725, _G_T_30648, _G_stored_30653, _G_stored_30737, _G_stored_30767, _G_stored_30797, _G_stored_30828, _frontier_30637, _frontier_alt_30661, _unvisited_alt_30677, _unvisited_in_dense_30680, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_7c6057b8e944469284445ce1750253ef(d, H, _frontier_alt_30661, __G_T_30648_stored_30656, __G_T_30648_stored_30753, __G_T_30648_stored_30783, __G_T_30648_stored_30813, __G_T_30648_stored_30844, __frontier_30637_alt_30725, _G_T_30648, _G_stored_30653, _G_stored_30737, _G_stored_30767, _G_stored_30797, _G_stored_30828, _frontier_30637, _unvisited_alt_30677, _unvisited_in_dense_30680, G, W, bc_update, frontier, nS0, paths, unvisited, upd, _init_arg_30644, finch_size(_frontier_alt_30661, 0), finch_size(_frontier_alt_30661, 1))
            _init_arg_30644 = glam_release!(_init_arg_30644, glam_args)
            if _unvisited_in_dense_30680[]
                _unvisited_in_dense_30680 = glam_release!(_unvisited_in_dense_30680, glam_args)
                _unvisited_size_30683 = glam_size(unvisited, 0)
                _unvisited_size_30684 = glam_size(unvisited, 1)
                _unvisited_stored_30685 = glam_nnz(unvisited, _unvisited_nnz_count_30681, 0)
                _unvisited_stored_30686 = glam_nnz(unvisited, _unvisited_nnz_count_30681, 1)
                _unvisited_est_30687 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _unvisited_use_dense_30682 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_30648_stored_30656, __G_T_30648_stored_30753, __G_T_30648_stored_30783, __G_T_30648_stored_30813, __G_T_30648_stored_30844, __frontier_30637_alt_30725, _G_T_30648, _G_stored_30653, _G_stored_30737, _G_stored_30767, _G_stored_30797, _G_stored_30828, _frontier_30637, _frontier_alt_30661, _unvisited_alt_30677, _unvisited_use_dense_30682, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_4c884e50ae804959a654aa1a6632baad(_unvisited_stored_30685, _unvisited_stored_30686, _unvisited_size_30683, _unvisited_size_30684, __G_T_30648_stored_30656, __G_T_30648_stored_30753, __G_T_30648_stored_30783, __G_T_30648_stored_30813, __G_T_30648_stored_30844, __frontier_30637_alt_30725, _G_T_30648, _G_stored_30653, _G_stored_30737, _G_stored_30767, _G_stored_30797, _G_stored_30828, _frontier_30637, _frontier_alt_30661, _unvisited_alt_30677, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_est_30687, _unvisited_use_dense_30682)
                _unvisited_est_30687 = glam_release!(_unvisited_est_30687, glam_args)
                _unvisited_size_30683 = glam_release!(_unvisited_size_30683, glam_args)
                _unvisited_size_30684 = glam_release!(_unvisited_size_30684, glam_args)
                _unvisited_stored_30685 = glam_release!(_unvisited_stored_30685, glam_args)
                _unvisited_stored_30686 = glam_release!(_unvisited_stored_30686, glam_args)
                if _unvisited_use_dense_30682[]
                    _unvisited_nnz_delta_31550 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_30648_stored_30656, __G_T_30648_stored_30753, __G_T_30648_stored_30783, __G_T_30648_stored_30813, __G_T_30648_stored_30844, __frontier_30637_alt_30725, _G_T_30648, _G_stored_30653, _G_stored_30737, _G_stored_30767, _G_stored_30797, _G_stored_30828, _frontier_30637, _frontier_alt_30661, _unvisited_alt_30677, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_nnz_count_30681, ) = kernel_83dd58177d344b50a602046665915b3a(paths, _frontier_alt_30661, unvisited, __G_T_30648_stored_30656, __G_T_30648_stored_30753, __G_T_30648_stored_30783, __G_T_30648_stored_30813, __G_T_30648_stored_30844, __frontier_30637_alt_30725, _G_T_30648, _G_stored_30653, _G_stored_30737, _G_stored_30767, _G_stored_30797, _G_stored_30828, _frontier_30637, _unvisited_alt_30677, G, H, W, bc_update, d, frontier, nS0, upd, _unvisited_nnz_count_30681, _unvisited_nnz_delta_31550, finch_size(paths, 0), finch_size(paths, 1))
                    _unvisited_nnz_delta_31550 = glam_release!(_unvisited_nnz_delta_31550, glam_args)
                    _unvisited_use_dense_30682 = glam_release!(_unvisited_use_dense_30682, glam_args)
                    _unvisited_stored_30688 = glam_nnz(unvisited, _unvisited_nnz_count_30681, 0)
                    _unvisited_stored_30689 = glam_nnz(unvisited, _unvisited_nnz_count_30681, 1)
                    _unvisited_size_30690 = glam_size(unvisited, 0)
                    _unvisited_size_30691 = glam_size(unvisited, 1)
                    _unvisited_use_dense_30682 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _unvisited_to_sparse_30692 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_30648_stored_30656, __G_T_30648_stored_30753, __G_T_30648_stored_30783, __G_T_30648_stored_30813, __G_T_30648_stored_30844, __frontier_30637_alt_30725, _G_T_30648, _G_stored_30653, _G_stored_30737, _G_stored_30767, _G_stored_30797, _G_stored_30828, _frontier_30637, _frontier_alt_30661, _unvisited_alt_30677, _unvisited_to_sparse_30692, _unvisited_use_dense_30682, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_ac316c8f73f54f12963d3a4063407a16(_unvisited_stored_30688, _unvisited_stored_30689, _unvisited_size_30690, _unvisited_size_30691, __G_T_30648_stored_30656, __G_T_30648_stored_30753, __G_T_30648_stored_30783, __G_T_30648_stored_30813, __G_T_30648_stored_30844, __frontier_30637_alt_30725, _G_T_30648, _G_stored_30653, _G_stored_30737, _G_stored_30767, _G_stored_30797, _G_stored_30828, _frontier_30637, _frontier_alt_30661, _unvisited_alt_30677, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_use_dense_30682, _unvisited_to_sparse_30692)
                    _unvisited_size_30690 = glam_release!(_unvisited_size_30690, glam_args)
                    _unvisited_size_30691 = glam_release!(_unvisited_size_30691, glam_args)
                    _unvisited_stored_30688 = glam_release!(_unvisited_stored_30688, glam_args)
                    _unvisited_stored_30689 = glam_release!(_unvisited_stored_30689, glam_args)
                    if _unvisited_to_sparse_30692[]
                        _unvisited_to_sparse_30692 = glam_release!(_unvisited_to_sparse_30692, glam_args)
                        _unvisited_alt_30677 = glam_release!(_unvisited_alt_30677, glam_args)
                        _unvisited_alt_30677 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(unvisited, 0), finch_size(unvisited, 1), ))
                        (__G_T_30648_stored_30656, __G_T_30648_stored_30753, __G_T_30648_stored_30783, __G_T_30648_stored_30813, __G_T_30648_stored_30844, __frontier_30637_alt_30725, _G_T_30648, _G_stored_30653, _G_stored_30737, _G_stored_30767, _G_stored_30797, _G_stored_30828, _frontier_30637, _frontier_alt_30661, _unvisited_alt_30677, _unvisited_use_dense_30682, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_2bb8316023394d038333745d08caa9a9(unvisited, __G_T_30648_stored_30656, __G_T_30648_stored_30753, __G_T_30648_stored_30783, __G_T_30648_stored_30813, __G_T_30648_stored_30844, __frontier_30637_alt_30725, _G_T_30648, _G_stored_30653, _G_stored_30737, _G_stored_30767, _G_stored_30797, _G_stored_30828, _frontier_30637, _frontier_alt_30661, _unvisited_use_dense_30682, G, H, W, bc_update, d, frontier, nS0, paths, upd, _unvisited_alt_30677, finch_size(unvisited, 0), finch_size(unvisited, 1))
                    else
                        _unvisited_to_sparse_30692 = glam_release!(_unvisited_to_sparse_30692, glam_args)
                    end
                else
                    _unvisited_alt_30677 = glam_release!(_unvisited_alt_30677, glam_args)
                    _unvisited_alt_30677 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(paths, 0), finch_size(paths, 1), ))
                    (__G_T_30648_stored_30656, __G_T_30648_stored_30753, __G_T_30648_stored_30783, __G_T_30648_stored_30813, __G_T_30648_stored_30844, __frontier_30637_alt_30725, _G_T_30648, _G_stored_30653, _G_stored_30737, _G_stored_30767, _G_stored_30797, _G_stored_30828, _frontier_30637, _frontier_alt_30661, _unvisited_alt_30677, _unvisited_use_dense_30682, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_ce044b82664b44c4938692aa6670d99b(paths, _frontier_alt_30661, unvisited, __G_T_30648_stored_30656, __G_T_30648_stored_30753, __G_T_30648_stored_30783, __G_T_30648_stored_30813, __G_T_30648_stored_30844, __frontier_30637_alt_30725, _G_T_30648, _G_stored_30653, _G_stored_30737, _G_stored_30767, _G_stored_30797, _G_stored_30828, _frontier_30637, _unvisited_use_dense_30682, G, H, W, bc_update, d, frontier, nS0, upd, _unvisited_alt_30677, finch_size(paths, 0), finch_size(paths, 1))
                end
            else
                _unvisited_in_dense_30680 = glam_release!(_unvisited_in_dense_30680, glam_args)
                _unvisited_size_30693 = glam_size(unvisited, 0)
                _unvisited_size_30694 = glam_size(unvisited, 1)
                __unvisited_alt_30677_stored_30695 = glam_dimension_size(_unvisited_alt_30677, 0)
                __unvisited_alt_30677_stored_30696 = glam_dimension_size(_unvisited_alt_30677, 1)
                _unvisited_est_30697 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _unvisited_use_dense_30682 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_30648_stored_30656, __G_T_30648_stored_30753, __G_T_30648_stored_30783, __G_T_30648_stored_30813, __G_T_30648_stored_30844, __frontier_30637_alt_30725, _G_T_30648, _G_stored_30653, _G_stored_30737, _G_stored_30767, _G_stored_30797, _G_stored_30828, _frontier_30637, _frontier_alt_30661, _unvisited_alt_30677, _unvisited_use_dense_30682, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_4c884e50ae804959a654aa1a6632baad(__unvisited_alt_30677_stored_30695, __unvisited_alt_30677_stored_30696, _unvisited_size_30693, _unvisited_size_30694, __G_T_30648_stored_30656, __G_T_30648_stored_30753, __G_T_30648_stored_30783, __G_T_30648_stored_30813, __G_T_30648_stored_30844, __frontier_30637_alt_30725, _G_T_30648, _G_stored_30653, _G_stored_30737, _G_stored_30767, _G_stored_30797, _G_stored_30828, _frontier_30637, _frontier_alt_30661, _unvisited_alt_30677, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_est_30697, _unvisited_use_dense_30682)
                __unvisited_alt_30677_stored_30695 = glam_release!(__unvisited_alt_30677_stored_30695, glam_args)
                __unvisited_alt_30677_stored_30696 = glam_release!(__unvisited_alt_30677_stored_30696, glam_args)
                _unvisited_est_30697 = glam_release!(_unvisited_est_30697, glam_args)
                _unvisited_size_30693 = glam_release!(_unvisited_size_30693, glam_args)
                _unvisited_size_30694 = glam_release!(_unvisited_size_30694, glam_args)
                if _unvisited_use_dense_30682[]
                    _unvisited_nnz_count_30681 = glam_release!(_unvisited_nnz_count_30681, glam_args)
                    unvisited = glam_release!(unvisited, glam_args)
                    unvisited = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(paths, 0), finch_size(paths, 1), ))
                    _unvisited_nnz_count_30681 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_30648_stored_30656, __G_T_30648_stored_30753, __G_T_30648_stored_30783, __G_T_30648_stored_30813, __G_T_30648_stored_30844, __frontier_30637_alt_30725, _G_T_30648, _G_stored_30653, _G_stored_30737, _G_stored_30767, _G_stored_30797, _G_stored_30828, _frontier_30637, _frontier_alt_30661, _unvisited_alt_30677, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_nnz_count_30681, ) = kernel_473763f80ecf40589b31a71f6a1379bb(paths, _frontier_alt_30661, _unvisited_alt_30677, __G_T_30648_stored_30656, __G_T_30648_stored_30753, __G_T_30648_stored_30783, __G_T_30648_stored_30813, __G_T_30648_stored_30844, __frontier_30637_alt_30725, _G_T_30648, _G_stored_30653, _G_stored_30737, _G_stored_30767, _G_stored_30797, _G_stored_30828, _frontier_30637, G, H, W, bc_update, d, frontier, nS0, upd, unvisited, _unvisited_nnz_count_30681, finch_size(paths, 0), finch_size(paths, 1))
                    _unvisited_use_dense_30682 = glam_release!(_unvisited_use_dense_30682, glam_args)
                    _unvisited_stored_30698 = glam_nnz(unvisited, _unvisited_nnz_count_30681, 0)
                    _unvisited_stored_30699 = glam_nnz(unvisited, _unvisited_nnz_count_30681, 1)
                    _unvisited_size_30700 = glam_size(unvisited, 0)
                    _unvisited_size_30701 = glam_size(unvisited, 1)
                    _unvisited_use_dense_30682 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _unvisited_to_sparse_30702 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_30648_stored_30656, __G_T_30648_stored_30753, __G_T_30648_stored_30783, __G_T_30648_stored_30813, __G_T_30648_stored_30844, __frontier_30637_alt_30725, _G_T_30648, _G_stored_30653, _G_stored_30737, _G_stored_30767, _G_stored_30797, _G_stored_30828, _frontier_30637, _frontier_alt_30661, _unvisited_alt_30677, _unvisited_to_sparse_30702, _unvisited_use_dense_30682, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_ac316c8f73f54f12963d3a4063407a16(_unvisited_stored_30698, _unvisited_stored_30699, _unvisited_size_30700, _unvisited_size_30701, __G_T_30648_stored_30656, __G_T_30648_stored_30753, __G_T_30648_stored_30783, __G_T_30648_stored_30813, __G_T_30648_stored_30844, __frontier_30637_alt_30725, _G_T_30648, _G_stored_30653, _G_stored_30737, _G_stored_30767, _G_stored_30797, _G_stored_30828, _frontier_30637, _frontier_alt_30661, _unvisited_alt_30677, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_use_dense_30682, _unvisited_to_sparse_30702)
                    _unvisited_size_30700 = glam_release!(_unvisited_size_30700, glam_args)
                    _unvisited_size_30701 = glam_release!(_unvisited_size_30701, glam_args)
                    _unvisited_stored_30698 = glam_release!(_unvisited_stored_30698, glam_args)
                    _unvisited_stored_30699 = glam_release!(_unvisited_stored_30699, glam_args)
                    if _unvisited_to_sparse_30702[]
                        _unvisited_to_sparse_30702 = glam_release!(_unvisited_to_sparse_30702, glam_args)
                        _unvisited_alt_30677 = glam_release!(_unvisited_alt_30677, glam_args)
                        _unvisited_alt_30677 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(unvisited, 0), finch_size(unvisited, 1), ))
                        (__G_T_30648_stored_30656, __G_T_30648_stored_30753, __G_T_30648_stored_30783, __G_T_30648_stored_30813, __G_T_30648_stored_30844, __frontier_30637_alt_30725, _G_T_30648, _G_stored_30653, _G_stored_30737, _G_stored_30767, _G_stored_30797, _G_stored_30828, _frontier_30637, _frontier_alt_30661, _unvisited_alt_30677, _unvisited_use_dense_30682, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_2bb8316023394d038333745d08caa9a9(unvisited, __G_T_30648_stored_30656, __G_T_30648_stored_30753, __G_T_30648_stored_30783, __G_T_30648_stored_30813, __G_T_30648_stored_30844, __frontier_30637_alt_30725, _G_T_30648, _G_stored_30653, _G_stored_30737, _G_stored_30767, _G_stored_30797, _G_stored_30828, _frontier_30637, _frontier_alt_30661, _unvisited_use_dense_30682, G, H, W, bc_update, d, frontier, nS0, paths, upd, _unvisited_alt_30677, finch_size(unvisited, 0), finch_size(unvisited, 1))
                    else
                        _unvisited_to_sparse_30702 = glam_release!(_unvisited_to_sparse_30702, glam_args)
                    end
                else
                    (__G_T_30648_stored_30656, __G_T_30648_stored_30753, __G_T_30648_stored_30783, __G_T_30648_stored_30813, __G_T_30648_stored_30844, __frontier_30637_alt_30725, _G_T_30648, _G_stored_30653, _G_stored_30737, _G_stored_30767, _G_stored_30797, _G_stored_30828, _frontier_30637, _frontier_alt_30661, _unvisited_alt_30677, _unvisited_use_dense_30682, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_49dbddde988045bf8c2393dbb281c738(paths, _frontier_alt_30661, _unvisited_alt_30677, __G_T_30648_stored_30656, __G_T_30648_stored_30753, __G_T_30648_stored_30783, __G_T_30648_stored_30813, __G_T_30648_stored_30844, __frontier_30637_alt_30725, _G_T_30648, _G_stored_30653, _G_stored_30737, _G_stored_30767, _G_stored_30797, _G_stored_30828, _frontier_30637, _unvisited_use_dense_30682, G, H, W, bc_update, d, frontier, nS0, unvisited, upd, finch_size(paths, 0), finch_size(paths, 1))
                end
            end
            _unvisited_in_dense_30680 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__G_T_30648_stored_30656, __G_T_30648_stored_30753, __G_T_30648_stored_30783, __G_T_30648_stored_30813, __G_T_30648_stored_30844, __frontier_30637_alt_30725, _G_T_30648, _G_stored_30653, _G_stored_30737, _G_stored_30767, _G_stored_30797, _G_stored_30828, _frontier_30637, _frontier_alt_30661, _unvisited_alt_30677, _unvisited_in_dense_30680, _unvisited_use_dense_30682, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_0ae65714dfa34309ad2e4320e14deba1(_unvisited_use_dense_30682, __G_T_30648_stored_30656, __G_T_30648_stored_30753, __G_T_30648_stored_30783, __G_T_30648_stored_30813, __G_T_30648_stored_30844, __frontier_30637_alt_30725, _G_T_30648, _G_stored_30653, _G_stored_30737, _G_stored_30767, _G_stored_30797, _G_stored_30828, _frontier_30637, _frontier_alt_30661, _unvisited_alt_30677, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_in_dense_30680)
            _frontier_stored_30649 = glam_nnz(_frontier_alt_30661, __frontier_alt_30661_nnz_count_30665, 0)
            if _unvisited_use_dense_30682[]
                _unvisited_use_dense_30682 = glam_release!(_unvisited_use_dense_30682, glam_args)
                _unvisited_stored_30650 = glam_nnz(unvisited, _unvisited_nnz_count_30681, 0)
                _frontier_stored_30651 = glam_nnz(_frontier_alt_30661, __frontier_alt_30661_nnz_count_30665, 1)
                _G_size_30652 = glam_size(G, 0)
                _unvisited_stored_30654 = glam_nnz(unvisited, _unvisited_nnz_count_30681, 1)
                __G_T_30648_size_30655 = glam_size(_G_T_30648, 0)
                _frontier_size_30657 = glam_size(_frontier_alt_30661, 1)
                _push_pull_cost_30658 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _push_pull_cost_30659 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _push_pull_condition_30660 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_30648_stored_30656, __G_T_30648_stored_30753, __G_T_30648_stored_30783, __G_T_30648_stored_30813, __G_T_30648_stored_30844, __frontier_30637_alt_30725, _G_T_30648, _G_stored_30653, _G_stored_30737, _G_stored_30767, _G_stored_30797, _G_stored_30828, _frontier_30637, _frontier_alt_30661, _push_pull_condition_30660, _unvisited_alt_30677, _unvisited_in_dense_30680, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_01b5544f7e4344ab8b3d4cfc740444eb(_frontier_stored_30649, _unvisited_stored_30650, _frontier_stored_30651, _G_size_30652, _G_stored_30653, _unvisited_stored_30654, __G_T_30648_size_30655, __G_T_30648_stored_30656, _frontier_size_30657, __G_T_30648_stored_30753, __G_T_30648_stored_30783, __G_T_30648_stored_30813, __G_T_30648_stored_30844, __frontier_30637_alt_30725, _G_T_30648, _G_stored_30737, _G_stored_30767, _G_stored_30797, _G_stored_30828, _frontier_30637, _frontier_alt_30661, _unvisited_alt_30677, _unvisited_in_dense_30680, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _push_pull_cost_30658, _push_pull_cost_30659, _push_pull_condition_30660)
                __G_T_30648_size_30655 = glam_release!(__G_T_30648_size_30655, glam_args)
                _G_size_30652 = glam_release!(_G_size_30652, glam_args)
                _frontier_size_30657 = glam_release!(_frontier_size_30657, glam_args)
                _frontier_stored_30649 = glam_release!(_frontier_stored_30649, glam_args)
                _frontier_stored_30651 = glam_release!(_frontier_stored_30651, glam_args)
                _push_pull_cost_30658 = glam_release!(_push_pull_cost_30658, glam_args)
                _push_pull_cost_30659 = glam_release!(_push_pull_cost_30659, glam_args)
                _unvisited_stored_30650 = glam_release!(_unvisited_stored_30650, glam_args)
                _unvisited_stored_30654 = glam_release!(_unvisited_stored_30654, glam_args)
                if _push_pull_condition_30660[]
                    _push_pull_condition_30660 = glam_release!(_push_pull_condition_30660, glam_args)
                    ___frontier_30637_alt_30725_size_30731 = glam_size(__frontier_30637_alt_30725, 0)
                    ___frontier_30637_alt_30725_size_30732 = glam_size(__frontier_30637_alt_30725, 1)
                    __frontier_alt_30661_size_30733 = glam_size(_frontier_alt_30661, 0)
                    _unvisited_stored_30734 = glam_nnz(unvisited, _unvisited_nnz_count_30681, 0)
                    __frontier_alt_30661_size_30735 = glam_size(_frontier_alt_30661, 1)
                    _G_size_30736 = glam_size(G, 0)
                    _unvisited_stored_30738 = glam_nnz(unvisited, _unvisited_nnz_count_30681, 1)
                    __frontier_30637_est_30739 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    __frontier_30637_use_dense_30730 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_30648_stored_30656, __G_T_30648_stored_30753, __G_T_30648_stored_30783, __G_T_30648_stored_30813, __G_T_30648_stored_30844, __frontier_30637_alt_30725, __frontier_30637_use_dense_30730, _G_T_30648, _G_stored_30653, _G_stored_30737, _G_stored_30767, _G_stored_30797, _G_stored_30828, _frontier_30637, _frontier_alt_30661, _unvisited_alt_30677, _unvisited_in_dense_30680, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_791d26e6c9334687b124a6cc7bec6edf(__frontier_alt_30661_size_30733, _unvisited_stored_30734, __frontier_alt_30661_size_30735, _G_size_30736, _G_stored_30737, _unvisited_stored_30738, ___frontier_30637_alt_30725_size_30731, ___frontier_30637_alt_30725_size_30732, __G_T_30648_stored_30656, __G_T_30648_stored_30753, __G_T_30648_stored_30783, __G_T_30648_stored_30813, __G_T_30648_stored_30844, __frontier_30637_alt_30725, _G_T_30648, _G_stored_30653, _G_stored_30767, _G_stored_30797, _G_stored_30828, _frontier_30637, _frontier_alt_30661, _unvisited_alt_30677, _unvisited_in_dense_30680, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_30637_est_30739, __frontier_30637_use_dense_30730)
                    ___frontier_30637_alt_30725_size_30731 = glam_release!(___frontier_30637_alt_30725_size_30731, glam_args)
                    ___frontier_30637_alt_30725_size_30732 = glam_release!(___frontier_30637_alt_30725_size_30732, glam_args)
                    __frontier_30637_est_30739 = glam_release!(__frontier_30637_est_30739, glam_args)
                    __frontier_alt_30661_size_30733 = glam_release!(__frontier_alt_30661_size_30733, glam_args)
                    __frontier_alt_30661_size_30735 = glam_release!(__frontier_alt_30661_size_30735, glam_args)
                    _G_size_30736 = glam_release!(_G_size_30736, glam_args)
                    _unvisited_stored_30734 = glam_release!(_unvisited_stored_30734, glam_args)
                    _unvisited_stored_30738 = glam_release!(_unvisited_stored_30738, glam_args)
                    if __frontier_30637_use_dense_30730[]
                        ___frontier_30637_alt_30725_nnz_count_30729 = glam_release!(___frontier_30637_alt_30725_nnz_count_30729, glam_args)
                        __frontier_30637_alt_30725 = glam_release!(__frontier_30637_alt_30725, glam_args)
                        __frontier_30637_alt_30725 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_frontier_alt_30661, 0), finch_size(G, 1), ))
                        ___frontier_30637_alt_30725_nnz_count_30729 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (__G_T_30648_stored_30656, __G_T_30648_stored_30753, __G_T_30648_stored_30783, __G_T_30648_stored_30813, __G_T_30648_stored_30844, __frontier_30637_alt_30725, _G_T_30648, _G_stored_30653, _G_stored_30737, _G_stored_30767, _G_stored_30797, _G_stored_30828, _frontier_30637, _frontier_alt_30661, _unvisited_alt_30677, _unvisited_in_dense_30680, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ___frontier_30637_alt_30725_nnz_count_30729, ) = kernel_4f458bad1cc04278a6a873000bcbcdba(_frontier_alt_30661, G, unvisited, __G_T_30648_stored_30656, __G_T_30648_stored_30753, __G_T_30648_stored_30783, __G_T_30648_stored_30813, __G_T_30648_stored_30844, _G_T_30648, _G_stored_30653, _G_stored_30737, _G_stored_30767, _G_stored_30797, _G_stored_30828, _frontier_30637, _unvisited_alt_30677, _unvisited_in_dense_30680, H, W, bc_update, d, frontier, nS0, paths, upd, __frontier_30637_alt_30725, ___frontier_30637_alt_30725_nnz_count_30729, finch_size(_frontier_alt_30661, 0), finch_size(_frontier_alt_30661, 1), finch_size(G, 1))
                        __frontier_30637_use_dense_30730 = glam_release!(__frontier_30637_use_dense_30730, glam_args)
                        ___frontier_30637_alt_30725_stored_30740 = glam_nnz(__frontier_30637_alt_30725, ___frontier_30637_alt_30725_nnz_count_30729, 0)
                        ___frontier_30637_alt_30725_stored_30741 = glam_nnz(__frontier_30637_alt_30725, ___frontier_30637_alt_30725_nnz_count_30729, 1)
                        ___frontier_30637_alt_30725_size_30742 = glam_size(__frontier_30637_alt_30725, 0)
                        ___frontier_30637_alt_30725_size_30743 = glam_size(__frontier_30637_alt_30725, 1)
                        __frontier_30637_use_dense_30730 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __frontier_30637_to_sparse_30744 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__G_T_30648_stored_30656, __G_T_30648_stored_30753, __G_T_30648_stored_30783, __G_T_30648_stored_30813, __G_T_30648_stored_30844, __frontier_30637_alt_30725, __frontier_30637_to_sparse_30744, __frontier_30637_use_dense_30730, _G_T_30648, _G_stored_30653, _G_stored_30737, _G_stored_30767, _G_stored_30797, _G_stored_30828, _frontier_30637, _frontier_alt_30661, _unvisited_alt_30677, _unvisited_in_dense_30680, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_a4032713d5d746f0bd77336af8827188(___frontier_30637_alt_30725_stored_30740, ___frontier_30637_alt_30725_stored_30741, ___frontier_30637_alt_30725_size_30742, ___frontier_30637_alt_30725_size_30743, __G_T_30648_stored_30656, __G_T_30648_stored_30753, __G_T_30648_stored_30783, __G_T_30648_stored_30813, __G_T_30648_stored_30844, __frontier_30637_alt_30725, _G_T_30648, _G_stored_30653, _G_stored_30737, _G_stored_30767, _G_stored_30797, _G_stored_30828, _frontier_30637, _frontier_alt_30661, _unvisited_alt_30677, _unvisited_in_dense_30680, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_30637_use_dense_30730, __frontier_30637_to_sparse_30744)
                        ___frontier_30637_alt_30725_size_30742 = glam_release!(___frontier_30637_alt_30725_size_30742, glam_args)
                        ___frontier_30637_alt_30725_size_30743 = glam_release!(___frontier_30637_alt_30725_size_30743, glam_args)
                        ___frontier_30637_alt_30725_stored_30740 = glam_release!(___frontier_30637_alt_30725_stored_30740, glam_args)
                        ___frontier_30637_alt_30725_stored_30741 = glam_release!(___frontier_30637_alt_30725_stored_30741, glam_args)
                        if __frontier_30637_to_sparse_30744[]
                            __frontier_30637_to_sparse_30744 = glam_release!(__frontier_30637_to_sparse_30744, glam_args)
                            _frontier_30637 = glam_release!(_frontier_30637, glam_args)
                            _frontier_30637 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_30637_alt_30725, 0), finch_size(__frontier_30637_alt_30725, 1), ))
                            (__G_T_30648_stored_30656, __G_T_30648_stored_30753, __G_T_30648_stored_30783, __G_T_30648_stored_30813, __G_T_30648_stored_30844, __frontier_30637_alt_30725, __frontier_30637_use_dense_30730, _G_T_30648, _G_stored_30653, _G_stored_30737, _G_stored_30767, _G_stored_30797, _G_stored_30828, _frontier_30637, _frontier_alt_30661, _unvisited_alt_30677, _unvisited_in_dense_30680, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_6bed718f9f994368b4315db028886e26(__frontier_30637_alt_30725, __G_T_30648_stored_30656, __G_T_30648_stored_30753, __G_T_30648_stored_30783, __G_T_30648_stored_30813, __G_T_30648_stored_30844, __frontier_30637_use_dense_30730, _G_T_30648, _G_stored_30653, _G_stored_30737, _G_stored_30767, _G_stored_30797, _G_stored_30828, _frontier_alt_30661, _unvisited_alt_30677, _unvisited_in_dense_30680, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_30637, finch_size(__frontier_30637_alt_30725, 0), finch_size(__frontier_30637_alt_30725, 1))
                        else
                            __frontier_30637_to_sparse_30744 = glam_release!(__frontier_30637_to_sparse_30744, glam_args)
                        end
                    else
                        _frontier_30637 = glam_release!(_frontier_30637, glam_args)
                        _frontier_30637 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_frontier_alt_30661, 0), finch_size(G, 1), ))
                        (__G_T_30648_stored_30656, __G_T_30648_stored_30753, __G_T_30648_stored_30783, __G_T_30648_stored_30813, __G_T_30648_stored_30844, __frontier_30637_alt_30725, __frontier_30637_use_dense_30730, _G_T_30648, _G_stored_30653, _G_stored_30737, _G_stored_30767, _G_stored_30797, _G_stored_30828, _frontier_30637, _frontier_alt_30661, _unvisited_alt_30677, _unvisited_in_dense_30680, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_55d27b7b6eaf4a8d856cd47b540d8f19(_frontier_alt_30661, G, unvisited, __G_T_30648_stored_30656, __G_T_30648_stored_30753, __G_T_30648_stored_30783, __G_T_30648_stored_30813, __G_T_30648_stored_30844, __frontier_30637_alt_30725, __frontier_30637_use_dense_30730, _G_T_30648, _G_stored_30653, _G_stored_30737, _G_stored_30767, _G_stored_30797, _G_stored_30828, _unvisited_alt_30677, _unvisited_in_dense_30680, H, W, bc_update, d, frontier, nS0, paths, upd, _frontier_30637, finch_size(_frontier_alt_30661, 0), finch_size(_frontier_alt_30661, 1), finch_size(G, 1))
                    end
                    __frontier_30637_in_dense_30728 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_30648_stored_30656, __G_T_30648_stored_30753, __G_T_30648_stored_30783, __G_T_30648_stored_30813, __G_T_30648_stored_30844, __frontier_30637_alt_30725, __frontier_30637_in_dense_30728, _G_T_30648, _G_stored_30653, _G_stored_30737, _G_stored_30767, _G_stored_30797, _G_stored_30828, _frontier_30637, _frontier_alt_30661, _unvisited_alt_30677, _unvisited_in_dense_30680, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_9a4d84268eaf4034ad0664b56fc70833(__frontier_30637_use_dense_30730, __G_T_30648_stored_30656, __G_T_30648_stored_30753, __G_T_30648_stored_30783, __G_T_30648_stored_30813, __G_T_30648_stored_30844, __frontier_30637_alt_30725, _G_T_30648, _G_stored_30653, _G_stored_30737, _G_stored_30767, _G_stored_30797, _G_stored_30828, _frontier_30637, _frontier_alt_30661, _unvisited_alt_30677, _unvisited_in_dense_30680, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_30637_in_dense_30728)
                    __frontier_30637_use_dense_30730 = glam_release!(__frontier_30637_use_dense_30730, glam_args)
                else
                    _push_pull_condition_30660 = glam_release!(_push_pull_condition_30660, glam_args)
                    ___frontier_30637_alt_30725_size_30746 = glam_size(__frontier_30637_alt_30725, 0)
                    ___frontier_30637_alt_30725_size_30747 = glam_size(__frontier_30637_alt_30725, 1)
                    __frontier_alt_30661_size_30748 = glam_size(_frontier_alt_30661, 0)
                    _unvisited_stored_30749 = glam_nnz(unvisited, _unvisited_nnz_count_30681, 0)
                    __G_T_30648_size_30750 = glam_size(_G_T_30648, 0)
                    _unvisited_stored_30751 = glam_nnz(unvisited, _unvisited_nnz_count_30681, 1)
                    __frontier_alt_30661_size_30752 = glam_size(_frontier_alt_30661, 1)
                    __frontier_30637_est_30754 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    __frontier_30637_use_dense_30745 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_30648_stored_30656, __G_T_30648_stored_30753, __G_T_30648_stored_30783, __G_T_30648_stored_30813, __G_T_30648_stored_30844, __frontier_30637_alt_30725, __frontier_30637_use_dense_30745, _G_T_30648, _G_stored_30653, _G_stored_30737, _G_stored_30767, _G_stored_30797, _G_stored_30828, _frontier_30637, _frontier_alt_30661, _unvisited_alt_30677, _unvisited_in_dense_30680, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_9deebd48c0cb428c95352e9a42e31045(__frontier_alt_30661_size_30748, _unvisited_stored_30749, __G_T_30648_size_30750, _unvisited_stored_30751, __frontier_alt_30661_size_30752, __G_T_30648_stored_30753, ___frontier_30637_alt_30725_size_30746, ___frontier_30637_alt_30725_size_30747, __G_T_30648_stored_30656, __G_T_30648_stored_30783, __G_T_30648_stored_30813, __G_T_30648_stored_30844, __frontier_30637_alt_30725, _G_T_30648, _G_stored_30653, _G_stored_30737, _G_stored_30767, _G_stored_30797, _G_stored_30828, _frontier_30637, _frontier_alt_30661, _unvisited_alt_30677, _unvisited_in_dense_30680, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_30637_est_30754, __frontier_30637_use_dense_30745)
                    ___frontier_30637_alt_30725_size_30746 = glam_release!(___frontier_30637_alt_30725_size_30746, glam_args)
                    ___frontier_30637_alt_30725_size_30747 = glam_release!(___frontier_30637_alt_30725_size_30747, glam_args)
                    __G_T_30648_size_30750 = glam_release!(__G_T_30648_size_30750, glam_args)
                    __frontier_30637_est_30754 = glam_release!(__frontier_30637_est_30754, glam_args)
                    __frontier_alt_30661_size_30748 = glam_release!(__frontier_alt_30661_size_30748, glam_args)
                    __frontier_alt_30661_size_30752 = glam_release!(__frontier_alt_30661_size_30752, glam_args)
                    _unvisited_stored_30749 = glam_release!(_unvisited_stored_30749, glam_args)
                    _unvisited_stored_30751 = glam_release!(_unvisited_stored_30751, glam_args)
                    if __frontier_30637_use_dense_30745[]
                        ___frontier_30637_alt_30725_nnz_count_30729 = glam_release!(___frontier_30637_alt_30725_nnz_count_30729, glam_args)
                        __frontier_30637_alt_30725 = glam_release!(__frontier_30637_alt_30725, glam_args)
                        __frontier_30637_alt_30725 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_frontier_alt_30661, 0), finch_size(_G_T_30648, 0), ))
                        ___frontier_30637_alt_30725_nnz_count_30729 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        _short_circuit_33036 = Finch.ShortCircuitScalar{0.0, Float64}()
                        (__G_T_30648_stored_30656, __G_T_30648_stored_30753, __G_T_30648_stored_30783, __G_T_30648_stored_30813, __G_T_30648_stored_30844, __frontier_30637_alt_30725, _G_T_30648, _G_stored_30653, _G_stored_30737, _G_stored_30767, _G_stored_30797, _G_stored_30828, _frontier_30637, _frontier_alt_30661, _unvisited_alt_30677, _unvisited_in_dense_30680, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ___frontier_30637_alt_30725_nnz_count_30729, ) = kernel_abf9c54e80484c428ff61544b3abbe46(_frontier_alt_30661, _G_T_30648, unvisited, __G_T_30648_stored_30656, __G_T_30648_stored_30753, __G_T_30648_stored_30783, __G_T_30648_stored_30813, __G_T_30648_stored_30844, _G_stored_30653, _G_stored_30737, _G_stored_30767, _G_stored_30797, _G_stored_30828, _frontier_30637, _unvisited_alt_30677, _unvisited_in_dense_30680, G, H, W, bc_update, d, frontier, nS0, paths, upd, __frontier_30637_alt_30725, ___frontier_30637_alt_30725_nnz_count_30729, _short_circuit_33036, finch_size(_frontier_alt_30661, 0), finch_size(_frontier_alt_30661, 1), finch_size(_G_T_30648, 0))
                        __frontier_30637_use_dense_30745 = glam_release!(__frontier_30637_use_dense_30745, glam_args)
                        _short_circuit_33036 = glam_release!(_short_circuit_33036, glam_args)
                        ___frontier_30637_alt_30725_stored_30755 = glam_nnz(__frontier_30637_alt_30725, ___frontier_30637_alt_30725_nnz_count_30729, 0)
                        ___frontier_30637_alt_30725_stored_30756 = glam_nnz(__frontier_30637_alt_30725, ___frontier_30637_alt_30725_nnz_count_30729, 1)
                        ___frontier_30637_alt_30725_size_30757 = glam_size(__frontier_30637_alt_30725, 0)
                        ___frontier_30637_alt_30725_size_30758 = glam_size(__frontier_30637_alt_30725, 1)
                        __frontier_30637_use_dense_30745 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __frontier_30637_to_sparse_30759 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__G_T_30648_stored_30656, __G_T_30648_stored_30753, __G_T_30648_stored_30783, __G_T_30648_stored_30813, __G_T_30648_stored_30844, __frontier_30637_alt_30725, __frontier_30637_to_sparse_30759, __frontier_30637_use_dense_30745, _G_T_30648, _G_stored_30653, _G_stored_30737, _G_stored_30767, _G_stored_30797, _G_stored_30828, _frontier_30637, _frontier_alt_30661, _unvisited_alt_30677, _unvisited_in_dense_30680, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_a4032713d5d746f0bd77336af8827188(___frontier_30637_alt_30725_stored_30755, ___frontier_30637_alt_30725_stored_30756, ___frontier_30637_alt_30725_size_30757, ___frontier_30637_alt_30725_size_30758, __G_T_30648_stored_30656, __G_T_30648_stored_30753, __G_T_30648_stored_30783, __G_T_30648_stored_30813, __G_T_30648_stored_30844, __frontier_30637_alt_30725, _G_T_30648, _G_stored_30653, _G_stored_30737, _G_stored_30767, _G_stored_30797, _G_stored_30828, _frontier_30637, _frontier_alt_30661, _unvisited_alt_30677, _unvisited_in_dense_30680, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_30637_use_dense_30745, __frontier_30637_to_sparse_30759)
                        ___frontier_30637_alt_30725_size_30757 = glam_release!(___frontier_30637_alt_30725_size_30757, glam_args)
                        ___frontier_30637_alt_30725_size_30758 = glam_release!(___frontier_30637_alt_30725_size_30758, glam_args)
                        ___frontier_30637_alt_30725_stored_30755 = glam_release!(___frontier_30637_alt_30725_stored_30755, glam_args)
                        ___frontier_30637_alt_30725_stored_30756 = glam_release!(___frontier_30637_alt_30725_stored_30756, glam_args)
                        if __frontier_30637_to_sparse_30759[]
                            __frontier_30637_to_sparse_30759 = glam_release!(__frontier_30637_to_sparse_30759, glam_args)
                            _frontier_30637 = glam_release!(_frontier_30637, glam_args)
                            _frontier_30637 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_30637_alt_30725, 0), finch_size(__frontier_30637_alt_30725, 1), ))
                            (__G_T_30648_stored_30656, __G_T_30648_stored_30753, __G_T_30648_stored_30783, __G_T_30648_stored_30813, __G_T_30648_stored_30844, __frontier_30637_alt_30725, __frontier_30637_use_dense_30745, _G_T_30648, _G_stored_30653, _G_stored_30737, _G_stored_30767, _G_stored_30797, _G_stored_30828, _frontier_30637, _frontier_alt_30661, _unvisited_alt_30677, _unvisited_in_dense_30680, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_6bed718f9f994368b4315db028886e26(__frontier_30637_alt_30725, __G_T_30648_stored_30656, __G_T_30648_stored_30753, __G_T_30648_stored_30783, __G_T_30648_stored_30813, __G_T_30648_stored_30844, __frontier_30637_use_dense_30745, _G_T_30648, _G_stored_30653, _G_stored_30737, _G_stored_30767, _G_stored_30797, _G_stored_30828, _frontier_alt_30661, _unvisited_alt_30677, _unvisited_in_dense_30680, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_30637, finch_size(__frontier_30637_alt_30725, 0), finch_size(__frontier_30637_alt_30725, 1))
                        else
                            __frontier_30637_to_sparse_30759 = glam_release!(__frontier_30637_to_sparse_30759, glam_args)
                        end
                    else
                        _frontier_30637 = glam_release!(_frontier_30637, glam_args)
                        _frontier_30637 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_frontier_alt_30661, 0), finch_size(_G_T_30648, 0), ))
                        _short_circuit_33123 = Finch.ShortCircuitScalar{0.0, Float64}()
                        (__G_T_30648_stored_30656, __G_T_30648_stored_30753, __G_T_30648_stored_30783, __G_T_30648_stored_30813, __G_T_30648_stored_30844, __frontier_30637_alt_30725, __frontier_30637_use_dense_30745, _G_T_30648, _G_stored_30653, _G_stored_30737, _G_stored_30767, _G_stored_30797, _G_stored_30828, _frontier_30637, _frontier_alt_30661, _unvisited_alt_30677, _unvisited_in_dense_30680, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_506c3acfd5f5412dbd8f9701009f8870(_frontier_alt_30661, _G_T_30648, unvisited, __G_T_30648_stored_30656, __G_T_30648_stored_30753, __G_T_30648_stored_30783, __G_T_30648_stored_30813, __G_T_30648_stored_30844, __frontier_30637_alt_30725, __frontier_30637_use_dense_30745, _G_stored_30653, _G_stored_30737, _G_stored_30767, _G_stored_30797, _G_stored_30828, _unvisited_alt_30677, _unvisited_in_dense_30680, G, H, W, bc_update, d, frontier, nS0, paths, upd, _frontier_30637, _short_circuit_33123, finch_size(_frontier_alt_30661, 0), finch_size(_frontier_alt_30661, 1), finch_size(_G_T_30648, 0))
                        _short_circuit_33123 = glam_release!(_short_circuit_33123, glam_args)
                    end
                    __frontier_30637_in_dense_30728 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_30648_stored_30656, __G_T_30648_stored_30753, __G_T_30648_stored_30783, __G_T_30648_stored_30813, __G_T_30648_stored_30844, __frontier_30637_alt_30725, __frontier_30637_in_dense_30728, _G_T_30648, _G_stored_30653, _G_stored_30737, _G_stored_30767, _G_stored_30797, _G_stored_30828, _frontier_30637, _frontier_alt_30661, _unvisited_alt_30677, _unvisited_in_dense_30680, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_9a4d84268eaf4034ad0664b56fc70833(__frontier_30637_use_dense_30745, __G_T_30648_stored_30656, __G_T_30648_stored_30753, __G_T_30648_stored_30783, __G_T_30648_stored_30813, __G_T_30648_stored_30844, __frontier_30637_alt_30725, _G_T_30648, _G_stored_30653, _G_stored_30737, _G_stored_30767, _G_stored_30797, _G_stored_30828, _frontier_30637, _frontier_alt_30661, _unvisited_alt_30677, _unvisited_in_dense_30680, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_30637_in_dense_30728)
                    __frontier_30637_use_dense_30745 = glam_release!(__frontier_30637_use_dense_30745, glam_args)
                end
            else
                _unvisited_use_dense_30682 = glam_release!(_unvisited_use_dense_30682, glam_args)
                _unvisited_stored_30650 = glam_dimension_size(_unvisited_alt_30677, 0)
                _frontier_stored_30651 = glam_nnz(_frontier_alt_30661, __frontier_alt_30661_nnz_count_30665, 1)
                _G_size_30652 = glam_size(G, 0)
                _unvisited_stored_30654 = glam_dimension_size(_unvisited_alt_30677, 1)
                __G_T_30648_size_30655 = glam_size(_G_T_30648, 0)
                _frontier_size_30657 = glam_size(_frontier_alt_30661, 1)
                _push_pull_cost_30658 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _push_pull_cost_30659 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _push_pull_condition_30660 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_30648_stored_30656, __G_T_30648_stored_30753, __G_T_30648_stored_30783, __G_T_30648_stored_30813, __G_T_30648_stored_30844, __frontier_30637_alt_30725, _G_T_30648, _G_stored_30653, _G_stored_30737, _G_stored_30767, _G_stored_30797, _G_stored_30828, _frontier_30637, _frontier_alt_30661, _push_pull_condition_30660, _unvisited_alt_30677, _unvisited_in_dense_30680, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_01b5544f7e4344ab8b3d4cfc740444eb(_frontier_stored_30649, _unvisited_stored_30650, _frontier_stored_30651, _G_size_30652, _G_stored_30653, _unvisited_stored_30654, __G_T_30648_size_30655, __G_T_30648_stored_30656, _frontier_size_30657, __G_T_30648_stored_30753, __G_T_30648_stored_30783, __G_T_30648_stored_30813, __G_T_30648_stored_30844, __frontier_30637_alt_30725, _G_T_30648, _G_stored_30737, _G_stored_30767, _G_stored_30797, _G_stored_30828, _frontier_30637, _frontier_alt_30661, _unvisited_alt_30677, _unvisited_in_dense_30680, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _push_pull_cost_30658, _push_pull_cost_30659, _push_pull_condition_30660)
                __G_T_30648_size_30655 = glam_release!(__G_T_30648_size_30655, glam_args)
                _G_size_30652 = glam_release!(_G_size_30652, glam_args)
                _frontier_size_30657 = glam_release!(_frontier_size_30657, glam_args)
                _frontier_stored_30649 = glam_release!(_frontier_stored_30649, glam_args)
                _frontier_stored_30651 = glam_release!(_frontier_stored_30651, glam_args)
                _push_pull_cost_30658 = glam_release!(_push_pull_cost_30658, glam_args)
                _push_pull_cost_30659 = glam_release!(_push_pull_cost_30659, glam_args)
                _unvisited_stored_30650 = glam_release!(_unvisited_stored_30650, glam_args)
                _unvisited_stored_30654 = glam_release!(_unvisited_stored_30654, glam_args)
                if _push_pull_condition_30660[]
                    _push_pull_condition_30660 = glam_release!(_push_pull_condition_30660, glam_args)
                    ___frontier_30637_alt_30725_size_30761 = glam_size(__frontier_30637_alt_30725, 0)
                    ___frontier_30637_alt_30725_size_30762 = glam_size(__frontier_30637_alt_30725, 1)
                    __frontier_alt_30661_size_30763 = glam_size(_frontier_alt_30661, 0)
                    __unvisited_alt_30677_size_30764 = glam_size(_unvisited_alt_30677, 0)
                    __frontier_alt_30661_size_30765 = glam_size(_frontier_alt_30661, 1)
                    _G_size_30766 = glam_size(G, 0)
                    __unvisited_alt_30677_stored_30768 = glam_dimension_size(_unvisited_alt_30677, 1)
                    __frontier_30637_est_30769 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    __frontier_30637_use_dense_30760 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_30648_stored_30656, __G_T_30648_stored_30753, __G_T_30648_stored_30783, __G_T_30648_stored_30813, __G_T_30648_stored_30844, __frontier_30637_alt_30725, __frontier_30637_use_dense_30760, _G_T_30648, _G_stored_30653, _G_stored_30737, _G_stored_30767, _G_stored_30797, _G_stored_30828, _frontier_30637, _frontier_alt_30661, _unvisited_alt_30677, _unvisited_in_dense_30680, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_8eb542e5845f420a8840c1467b4e9b90(__frontier_alt_30661_size_30763, __unvisited_alt_30677_size_30764, __frontier_alt_30661_size_30765, _G_size_30766, _G_stored_30767, __unvisited_alt_30677_stored_30768, ___frontier_30637_alt_30725_size_30761, ___frontier_30637_alt_30725_size_30762, __G_T_30648_stored_30656, __G_T_30648_stored_30753, __G_T_30648_stored_30783, __G_T_30648_stored_30813, __G_T_30648_stored_30844, __frontier_30637_alt_30725, _G_T_30648, _G_stored_30653, _G_stored_30737, _G_stored_30797, _G_stored_30828, _frontier_30637, _frontier_alt_30661, _unvisited_alt_30677, _unvisited_in_dense_30680, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_30637_est_30769, __frontier_30637_use_dense_30760)
                    ___frontier_30637_alt_30725_size_30761 = glam_release!(___frontier_30637_alt_30725_size_30761, glam_args)
                    ___frontier_30637_alt_30725_size_30762 = glam_release!(___frontier_30637_alt_30725_size_30762, glam_args)
                    __frontier_30637_est_30769 = glam_release!(__frontier_30637_est_30769, glam_args)
                    __frontier_alt_30661_size_30763 = glam_release!(__frontier_alt_30661_size_30763, glam_args)
                    __frontier_alt_30661_size_30765 = glam_release!(__frontier_alt_30661_size_30765, glam_args)
                    __unvisited_alt_30677_size_30764 = glam_release!(__unvisited_alt_30677_size_30764, glam_args)
                    __unvisited_alt_30677_stored_30768 = glam_release!(__unvisited_alt_30677_stored_30768, glam_args)
                    _G_size_30766 = glam_release!(_G_size_30766, glam_args)
                    if __frontier_30637_use_dense_30760[]
                        ___frontier_30637_alt_30725_nnz_count_30729 = glam_release!(___frontier_30637_alt_30725_nnz_count_30729, glam_args)
                        __frontier_30637_alt_30725 = glam_release!(__frontier_30637_alt_30725, glam_args)
                        __frontier_30637_alt_30725 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_frontier_alt_30661, 0), finch_size(G, 1), ))
                        ___frontier_30637_alt_30725_nnz_count_30729 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (__G_T_30648_stored_30656, __G_T_30648_stored_30753, __G_T_30648_stored_30783, __G_T_30648_stored_30813, __G_T_30648_stored_30844, __frontier_30637_alt_30725, _G_T_30648, _G_stored_30653, _G_stored_30737, _G_stored_30767, _G_stored_30797, _G_stored_30828, _frontier_30637, _frontier_alt_30661, _unvisited_alt_30677, _unvisited_in_dense_30680, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ___frontier_30637_alt_30725_nnz_count_30729, ) = kernel_f81092c2cd3a49918a42b1997eaee788(_frontier_alt_30661, G, _unvisited_alt_30677, __G_T_30648_stored_30656, __G_T_30648_stored_30753, __G_T_30648_stored_30783, __G_T_30648_stored_30813, __G_T_30648_stored_30844, _G_T_30648, _G_stored_30653, _G_stored_30737, _G_stored_30767, _G_stored_30797, _G_stored_30828, _frontier_30637, _unvisited_in_dense_30680, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_30637_alt_30725, ___frontier_30637_alt_30725_nnz_count_30729, finch_size(_frontier_alt_30661, 0), finch_size(_frontier_alt_30661, 1), finch_size(G, 1))
                        __frontier_30637_use_dense_30760 = glam_release!(__frontier_30637_use_dense_30760, glam_args)
                        ___frontier_30637_alt_30725_stored_30770 = glam_nnz(__frontier_30637_alt_30725, ___frontier_30637_alt_30725_nnz_count_30729, 0)
                        ___frontier_30637_alt_30725_stored_30771 = glam_nnz(__frontier_30637_alt_30725, ___frontier_30637_alt_30725_nnz_count_30729, 1)
                        ___frontier_30637_alt_30725_size_30772 = glam_size(__frontier_30637_alt_30725, 0)
                        ___frontier_30637_alt_30725_size_30773 = glam_size(__frontier_30637_alt_30725, 1)
                        __frontier_30637_use_dense_30760 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __frontier_30637_to_sparse_30774 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__G_T_30648_stored_30656, __G_T_30648_stored_30753, __G_T_30648_stored_30783, __G_T_30648_stored_30813, __G_T_30648_stored_30844, __frontier_30637_alt_30725, __frontier_30637_to_sparse_30774, __frontier_30637_use_dense_30760, _G_T_30648, _G_stored_30653, _G_stored_30737, _G_stored_30767, _G_stored_30797, _G_stored_30828, _frontier_30637, _frontier_alt_30661, _unvisited_alt_30677, _unvisited_in_dense_30680, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_a4032713d5d746f0bd77336af8827188(___frontier_30637_alt_30725_stored_30770, ___frontier_30637_alt_30725_stored_30771, ___frontier_30637_alt_30725_size_30772, ___frontier_30637_alt_30725_size_30773, __G_T_30648_stored_30656, __G_T_30648_stored_30753, __G_T_30648_stored_30783, __G_T_30648_stored_30813, __G_T_30648_stored_30844, __frontier_30637_alt_30725, _G_T_30648, _G_stored_30653, _G_stored_30737, _G_stored_30767, _G_stored_30797, _G_stored_30828, _frontier_30637, _frontier_alt_30661, _unvisited_alt_30677, _unvisited_in_dense_30680, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_30637_use_dense_30760, __frontier_30637_to_sparse_30774)
                        ___frontier_30637_alt_30725_size_30772 = glam_release!(___frontier_30637_alt_30725_size_30772, glam_args)
                        ___frontier_30637_alt_30725_size_30773 = glam_release!(___frontier_30637_alt_30725_size_30773, glam_args)
                        ___frontier_30637_alt_30725_stored_30770 = glam_release!(___frontier_30637_alt_30725_stored_30770, glam_args)
                        ___frontier_30637_alt_30725_stored_30771 = glam_release!(___frontier_30637_alt_30725_stored_30771, glam_args)
                        if __frontier_30637_to_sparse_30774[]
                            __frontier_30637_to_sparse_30774 = glam_release!(__frontier_30637_to_sparse_30774, glam_args)
                            _frontier_30637 = glam_release!(_frontier_30637, glam_args)
                            _frontier_30637 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_30637_alt_30725, 0), finch_size(__frontier_30637_alt_30725, 1), ))
                            (__G_T_30648_stored_30656, __G_T_30648_stored_30753, __G_T_30648_stored_30783, __G_T_30648_stored_30813, __G_T_30648_stored_30844, __frontier_30637_alt_30725, __frontier_30637_use_dense_30760, _G_T_30648, _G_stored_30653, _G_stored_30737, _G_stored_30767, _G_stored_30797, _G_stored_30828, _frontier_30637, _frontier_alt_30661, _unvisited_alt_30677, _unvisited_in_dense_30680, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_6bed718f9f994368b4315db028886e26(__frontier_30637_alt_30725, __G_T_30648_stored_30656, __G_T_30648_stored_30753, __G_T_30648_stored_30783, __G_T_30648_stored_30813, __G_T_30648_stored_30844, __frontier_30637_use_dense_30760, _G_T_30648, _G_stored_30653, _G_stored_30737, _G_stored_30767, _G_stored_30797, _G_stored_30828, _frontier_alt_30661, _unvisited_alt_30677, _unvisited_in_dense_30680, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_30637, finch_size(__frontier_30637_alt_30725, 0), finch_size(__frontier_30637_alt_30725, 1))
                        else
                            __frontier_30637_to_sparse_30774 = glam_release!(__frontier_30637_to_sparse_30774, glam_args)
                        end
                    else
                        _frontier_30637 = glam_release!(_frontier_30637, glam_args)
                        _frontier_30637 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_frontier_alt_30661, 0), finch_size(G, 1), ))
                        (__G_T_30648_stored_30656, __G_T_30648_stored_30753, __G_T_30648_stored_30783, __G_T_30648_stored_30813, __G_T_30648_stored_30844, __frontier_30637_alt_30725, __frontier_30637_use_dense_30760, _G_T_30648, _G_stored_30653, _G_stored_30737, _G_stored_30767, _G_stored_30797, _G_stored_30828, _frontier_30637, _frontier_alt_30661, _unvisited_alt_30677, _unvisited_in_dense_30680, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_767e3f7021fc4bec8a3477342ca3bc01(_frontier_alt_30661, G, _unvisited_alt_30677, __G_T_30648_stored_30656, __G_T_30648_stored_30753, __G_T_30648_stored_30783, __G_T_30648_stored_30813, __G_T_30648_stored_30844, __frontier_30637_alt_30725, __frontier_30637_use_dense_30760, _G_T_30648, _G_stored_30653, _G_stored_30737, _G_stored_30767, _G_stored_30797, _G_stored_30828, _unvisited_in_dense_30680, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_30637, finch_size(_frontier_alt_30661, 0), finch_size(_frontier_alt_30661, 1), finch_size(G, 1))
                    end
                    __frontier_30637_in_dense_30728 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_30648_stored_30656, __G_T_30648_stored_30753, __G_T_30648_stored_30783, __G_T_30648_stored_30813, __G_T_30648_stored_30844, __frontier_30637_alt_30725, __frontier_30637_in_dense_30728, _G_T_30648, _G_stored_30653, _G_stored_30737, _G_stored_30767, _G_stored_30797, _G_stored_30828, _frontier_30637, _frontier_alt_30661, _unvisited_alt_30677, _unvisited_in_dense_30680, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_9a4d84268eaf4034ad0664b56fc70833(__frontier_30637_use_dense_30760, __G_T_30648_stored_30656, __G_T_30648_stored_30753, __G_T_30648_stored_30783, __G_T_30648_stored_30813, __G_T_30648_stored_30844, __frontier_30637_alt_30725, _G_T_30648, _G_stored_30653, _G_stored_30737, _G_stored_30767, _G_stored_30797, _G_stored_30828, _frontier_30637, _frontier_alt_30661, _unvisited_alt_30677, _unvisited_in_dense_30680, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_30637_in_dense_30728)
                    __frontier_30637_use_dense_30760 = glam_release!(__frontier_30637_use_dense_30760, glam_args)
                else
                    _push_pull_condition_30660 = glam_release!(_push_pull_condition_30660, glam_args)
                    ___frontier_30637_alt_30725_size_30776 = glam_size(__frontier_30637_alt_30725, 0)
                    ___frontier_30637_alt_30725_size_30777 = glam_size(__frontier_30637_alt_30725, 1)
                    __frontier_alt_30661_size_30778 = glam_size(_frontier_alt_30661, 0)
                    __unvisited_alt_30677_size_30779 = glam_size(_unvisited_alt_30677, 0)
                    __G_T_30648_size_30780 = glam_size(_G_T_30648, 0)
                    __unvisited_alt_30677_stored_30781 = glam_dimension_size(_unvisited_alt_30677, 1)
                    __frontier_alt_30661_size_30782 = glam_size(_frontier_alt_30661, 1)
                    __frontier_30637_est_30784 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    __frontier_30637_use_dense_30775 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_30648_stored_30656, __G_T_30648_stored_30753, __G_T_30648_stored_30783, __G_T_30648_stored_30813, __G_T_30648_stored_30844, __frontier_30637_alt_30725, __frontier_30637_use_dense_30775, _G_T_30648, _G_stored_30653, _G_stored_30737, _G_stored_30767, _G_stored_30797, _G_stored_30828, _frontier_30637, _frontier_alt_30661, _unvisited_alt_30677, _unvisited_in_dense_30680, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_810d148355164740836fd76814a24699(__frontier_alt_30661_size_30778, __unvisited_alt_30677_size_30779, __G_T_30648_size_30780, __unvisited_alt_30677_stored_30781, __frontier_alt_30661_size_30782, __G_T_30648_stored_30783, ___frontier_30637_alt_30725_size_30776, ___frontier_30637_alt_30725_size_30777, __G_T_30648_stored_30656, __G_T_30648_stored_30753, __G_T_30648_stored_30813, __G_T_30648_stored_30844, __frontier_30637_alt_30725, _G_T_30648, _G_stored_30653, _G_stored_30737, _G_stored_30767, _G_stored_30797, _G_stored_30828, _frontier_30637, _frontier_alt_30661, _unvisited_alt_30677, _unvisited_in_dense_30680, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_30637_est_30784, __frontier_30637_use_dense_30775)
                    ___frontier_30637_alt_30725_size_30776 = glam_release!(___frontier_30637_alt_30725_size_30776, glam_args)
                    ___frontier_30637_alt_30725_size_30777 = glam_release!(___frontier_30637_alt_30725_size_30777, glam_args)
                    __G_T_30648_size_30780 = glam_release!(__G_T_30648_size_30780, glam_args)
                    __frontier_30637_est_30784 = glam_release!(__frontier_30637_est_30784, glam_args)
                    __frontier_alt_30661_size_30778 = glam_release!(__frontier_alt_30661_size_30778, glam_args)
                    __frontier_alt_30661_size_30782 = glam_release!(__frontier_alt_30661_size_30782, glam_args)
                    __unvisited_alt_30677_size_30779 = glam_release!(__unvisited_alt_30677_size_30779, glam_args)
                    __unvisited_alt_30677_stored_30781 = glam_release!(__unvisited_alt_30677_stored_30781, glam_args)
                    if __frontier_30637_use_dense_30775[]
                        ___frontier_30637_alt_30725_nnz_count_30729 = glam_release!(___frontier_30637_alt_30725_nnz_count_30729, glam_args)
                        __frontier_30637_alt_30725 = glam_release!(__frontier_30637_alt_30725, glam_args)
                        __frontier_30637_alt_30725 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_frontier_alt_30661, 0), finch_size(_G_T_30648, 0), ))
                        ___frontier_30637_alt_30725_nnz_count_30729 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        _short_circuit_34187 = Finch.ShortCircuitScalar{0.0, Float64}()
                        (__G_T_30648_stored_30656, __G_T_30648_stored_30753, __G_T_30648_stored_30783, __G_T_30648_stored_30813, __G_T_30648_stored_30844, __frontier_30637_alt_30725, _G_T_30648, _G_stored_30653, _G_stored_30737, _G_stored_30767, _G_stored_30797, _G_stored_30828, _frontier_30637, _frontier_alt_30661, _unvisited_alt_30677, _unvisited_in_dense_30680, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ___frontier_30637_alt_30725_nnz_count_30729, ) = kernel_b97cc2d73ff14b3ca85f61bff7d45c78(_frontier_alt_30661, _G_T_30648, _unvisited_alt_30677, __G_T_30648_stored_30656, __G_T_30648_stored_30753, __G_T_30648_stored_30783, __G_T_30648_stored_30813, __G_T_30648_stored_30844, _G_stored_30653, _G_stored_30737, _G_stored_30767, _G_stored_30797, _G_stored_30828, _frontier_30637, _unvisited_in_dense_30680, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_30637_alt_30725, ___frontier_30637_alt_30725_nnz_count_30729, _short_circuit_34187, finch_size(_frontier_alt_30661, 0), finch_size(_frontier_alt_30661, 1), finch_size(_G_T_30648, 0))
                        __frontier_30637_use_dense_30775 = glam_release!(__frontier_30637_use_dense_30775, glam_args)
                        _short_circuit_34187 = glam_release!(_short_circuit_34187, glam_args)
                        ___frontier_30637_alt_30725_stored_30785 = glam_nnz(__frontier_30637_alt_30725, ___frontier_30637_alt_30725_nnz_count_30729, 0)
                        ___frontier_30637_alt_30725_stored_30786 = glam_nnz(__frontier_30637_alt_30725, ___frontier_30637_alt_30725_nnz_count_30729, 1)
                        ___frontier_30637_alt_30725_size_30787 = glam_size(__frontier_30637_alt_30725, 0)
                        ___frontier_30637_alt_30725_size_30788 = glam_size(__frontier_30637_alt_30725, 1)
                        __frontier_30637_use_dense_30775 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __frontier_30637_to_sparse_30789 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__G_T_30648_stored_30656, __G_T_30648_stored_30753, __G_T_30648_stored_30783, __G_T_30648_stored_30813, __G_T_30648_stored_30844, __frontier_30637_alt_30725, __frontier_30637_to_sparse_30789, __frontier_30637_use_dense_30775, _G_T_30648, _G_stored_30653, _G_stored_30737, _G_stored_30767, _G_stored_30797, _G_stored_30828, _frontier_30637, _frontier_alt_30661, _unvisited_alt_30677, _unvisited_in_dense_30680, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_a4032713d5d746f0bd77336af8827188(___frontier_30637_alt_30725_stored_30785, ___frontier_30637_alt_30725_stored_30786, ___frontier_30637_alt_30725_size_30787, ___frontier_30637_alt_30725_size_30788, __G_T_30648_stored_30656, __G_T_30648_stored_30753, __G_T_30648_stored_30783, __G_T_30648_stored_30813, __G_T_30648_stored_30844, __frontier_30637_alt_30725, _G_T_30648, _G_stored_30653, _G_stored_30737, _G_stored_30767, _G_stored_30797, _G_stored_30828, _frontier_30637, _frontier_alt_30661, _unvisited_alt_30677, _unvisited_in_dense_30680, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_30637_use_dense_30775, __frontier_30637_to_sparse_30789)
                        ___frontier_30637_alt_30725_size_30787 = glam_release!(___frontier_30637_alt_30725_size_30787, glam_args)
                        ___frontier_30637_alt_30725_size_30788 = glam_release!(___frontier_30637_alt_30725_size_30788, glam_args)
                        ___frontier_30637_alt_30725_stored_30785 = glam_release!(___frontier_30637_alt_30725_stored_30785, glam_args)
                        ___frontier_30637_alt_30725_stored_30786 = glam_release!(___frontier_30637_alt_30725_stored_30786, glam_args)
                        if __frontier_30637_to_sparse_30789[]
                            __frontier_30637_to_sparse_30789 = glam_release!(__frontier_30637_to_sparse_30789, glam_args)
                            _frontier_30637 = glam_release!(_frontier_30637, glam_args)
                            _frontier_30637 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_30637_alt_30725, 0), finch_size(__frontier_30637_alt_30725, 1), ))
                            (__G_T_30648_stored_30656, __G_T_30648_stored_30753, __G_T_30648_stored_30783, __G_T_30648_stored_30813, __G_T_30648_stored_30844, __frontier_30637_alt_30725, __frontier_30637_use_dense_30775, _G_T_30648, _G_stored_30653, _G_stored_30737, _G_stored_30767, _G_stored_30797, _G_stored_30828, _frontier_30637, _frontier_alt_30661, _unvisited_alt_30677, _unvisited_in_dense_30680, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_6bed718f9f994368b4315db028886e26(__frontier_30637_alt_30725, __G_T_30648_stored_30656, __G_T_30648_stored_30753, __G_T_30648_stored_30783, __G_T_30648_stored_30813, __G_T_30648_stored_30844, __frontier_30637_use_dense_30775, _G_T_30648, _G_stored_30653, _G_stored_30737, _G_stored_30767, _G_stored_30797, _G_stored_30828, _frontier_alt_30661, _unvisited_alt_30677, _unvisited_in_dense_30680, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_30637, finch_size(__frontier_30637_alt_30725, 0), finch_size(__frontier_30637_alt_30725, 1))
                        else
                            __frontier_30637_to_sparse_30789 = glam_release!(__frontier_30637_to_sparse_30789, glam_args)
                        end
                    else
                        _frontier_30637 = glam_release!(_frontier_30637, glam_args)
                        _frontier_30637 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_frontier_alt_30661, 0), finch_size(_G_T_30648, 0), ))
                        _short_circuit_34274 = Finch.ShortCircuitScalar{0.0, Float64}()
                        (__G_T_30648_stored_30656, __G_T_30648_stored_30753, __G_T_30648_stored_30783, __G_T_30648_stored_30813, __G_T_30648_stored_30844, __frontier_30637_alt_30725, __frontier_30637_use_dense_30775, _G_T_30648, _G_stored_30653, _G_stored_30737, _G_stored_30767, _G_stored_30797, _G_stored_30828, _frontier_30637, _frontier_alt_30661, _unvisited_alt_30677, _unvisited_in_dense_30680, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_ebfb343770cc4f68b6be61a6be47d10f(_frontier_alt_30661, _G_T_30648, _unvisited_alt_30677, __G_T_30648_stored_30656, __G_T_30648_stored_30753, __G_T_30648_stored_30783, __G_T_30648_stored_30813, __G_T_30648_stored_30844, __frontier_30637_alt_30725, __frontier_30637_use_dense_30775, _G_stored_30653, _G_stored_30737, _G_stored_30767, _G_stored_30797, _G_stored_30828, _unvisited_in_dense_30680, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_30637, _short_circuit_34274, finch_size(_frontier_alt_30661, 0), finch_size(_frontier_alt_30661, 1), finch_size(_G_T_30648, 0))
                        _short_circuit_34274 = glam_release!(_short_circuit_34274, glam_args)
                    end
                    __frontier_30637_in_dense_30728 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_30648_stored_30656, __G_T_30648_stored_30753, __G_T_30648_stored_30783, __G_T_30648_stored_30813, __G_T_30648_stored_30844, __frontier_30637_alt_30725, __frontier_30637_in_dense_30728, _G_T_30648, _G_stored_30653, _G_stored_30737, _G_stored_30767, _G_stored_30797, _G_stored_30828, _frontier_30637, _frontier_alt_30661, _unvisited_alt_30677, _unvisited_in_dense_30680, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_9a4d84268eaf4034ad0664b56fc70833(__frontier_30637_use_dense_30775, __G_T_30648_stored_30656, __G_T_30648_stored_30753, __G_T_30648_stored_30783, __G_T_30648_stored_30813, __G_T_30648_stored_30844, __frontier_30637_alt_30725, _G_T_30648, _G_stored_30653, _G_stored_30737, _G_stored_30767, _G_stored_30797, _G_stored_30828, _frontier_30637, _frontier_alt_30661, _unvisited_alt_30677, _unvisited_in_dense_30680, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_30637_in_dense_30728)
                    __frontier_30637_use_dense_30775 = glam_release!(__frontier_30637_use_dense_30775, glam_args)
                end
            end
        else
            _frontier_in_dense_30664 = glam_release!(_frontier_in_dense_30664, glam_args)
            _init_arg_30644 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (__G_T_30648_stored_30656, __G_T_30648_stored_30753, __G_T_30648_stored_30783, __G_T_30648_stored_30813, __G_T_30648_stored_30844, __frontier_30637_alt_30725, _G_T_30648, _G_stored_30653, _G_stored_30737, _G_stored_30767, _G_stored_30797, _G_stored_30828, _frontier_30637, _frontier_alt_30661, _unvisited_alt_30677, _unvisited_in_dense_30680, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_dd8c6b42637e4edfa668123c6e40fb48(d, H, frontier, __G_T_30648_stored_30656, __G_T_30648_stored_30753, __G_T_30648_stored_30783, __G_T_30648_stored_30813, __G_T_30648_stored_30844, __frontier_30637_alt_30725, _G_T_30648, _G_stored_30653, _G_stored_30737, _G_stored_30767, _G_stored_30797, _G_stored_30828, _frontier_30637, _frontier_alt_30661, _unvisited_alt_30677, _unvisited_in_dense_30680, G, W, bc_update, nS0, paths, unvisited, upd, _init_arg_30644, finch_size(frontier, 0), finch_size(frontier, 1))
            _init_arg_30644 = glam_release!(_init_arg_30644, glam_args)
            if _unvisited_in_dense_30680[]
                _unvisited_in_dense_30680 = glam_release!(_unvisited_in_dense_30680, glam_args)
                _unvisited_size_30704 = glam_size(unvisited, 0)
                _unvisited_size_30705 = glam_size(unvisited, 1)
                _unvisited_stored_30706 = glam_nnz(unvisited, _unvisited_nnz_count_30681, 0)
                _unvisited_stored_30707 = glam_nnz(unvisited, _unvisited_nnz_count_30681, 1)
                _unvisited_est_30708 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _unvisited_use_dense_30703 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_30648_stored_30656, __G_T_30648_stored_30753, __G_T_30648_stored_30783, __G_T_30648_stored_30813, __G_T_30648_stored_30844, __frontier_30637_alt_30725, _G_T_30648, _G_stored_30653, _G_stored_30737, _G_stored_30767, _G_stored_30797, _G_stored_30828, _frontier_30637, _frontier_alt_30661, _unvisited_alt_30677, _unvisited_use_dense_30703, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_4c884e50ae804959a654aa1a6632baad(_unvisited_stored_30706, _unvisited_stored_30707, _unvisited_size_30704, _unvisited_size_30705, __G_T_30648_stored_30656, __G_T_30648_stored_30753, __G_T_30648_stored_30783, __G_T_30648_stored_30813, __G_T_30648_stored_30844, __frontier_30637_alt_30725, _G_T_30648, _G_stored_30653, _G_stored_30737, _G_stored_30767, _G_stored_30797, _G_stored_30828, _frontier_30637, _frontier_alt_30661, _unvisited_alt_30677, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_est_30708, _unvisited_use_dense_30703)
                _unvisited_est_30708 = glam_release!(_unvisited_est_30708, glam_args)
                _unvisited_size_30704 = glam_release!(_unvisited_size_30704, glam_args)
                _unvisited_size_30705 = glam_release!(_unvisited_size_30705, glam_args)
                _unvisited_stored_30706 = glam_release!(_unvisited_stored_30706, glam_args)
                _unvisited_stored_30707 = glam_release!(_unvisited_stored_30707, glam_args)
                if _unvisited_use_dense_30703[]
                    _unvisited_nnz_delta_34788 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_30648_stored_30656, __G_T_30648_stored_30753, __G_T_30648_stored_30783, __G_T_30648_stored_30813, __G_T_30648_stored_30844, __frontier_30637_alt_30725, _G_T_30648, _G_stored_30653, _G_stored_30737, _G_stored_30767, _G_stored_30797, _G_stored_30828, _frontier_30637, _frontier_alt_30661, _unvisited_alt_30677, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_nnz_count_30681, ) = kernel_8172e36f45a942e48d932256d695e01d(paths, frontier, unvisited, __G_T_30648_stored_30656, __G_T_30648_stored_30753, __G_T_30648_stored_30783, __G_T_30648_stored_30813, __G_T_30648_stored_30844, __frontier_30637_alt_30725, _G_T_30648, _G_stored_30653, _G_stored_30737, _G_stored_30767, _G_stored_30797, _G_stored_30828, _frontier_30637, _frontier_alt_30661, _unvisited_alt_30677, G, H, W, bc_update, d, nS0, upd, _unvisited_nnz_count_30681, _unvisited_nnz_delta_34788, finch_size(paths, 0), finch_size(paths, 1))
                    _unvisited_nnz_delta_34788 = glam_release!(_unvisited_nnz_delta_34788, glam_args)
                    _unvisited_use_dense_30703 = glam_release!(_unvisited_use_dense_30703, glam_args)
                    _unvisited_stored_30709 = glam_nnz(unvisited, _unvisited_nnz_count_30681, 0)
                    _unvisited_stored_30710 = glam_nnz(unvisited, _unvisited_nnz_count_30681, 1)
                    _unvisited_size_30711 = glam_size(unvisited, 0)
                    _unvisited_size_30712 = glam_size(unvisited, 1)
                    _unvisited_use_dense_30703 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _unvisited_to_sparse_30713 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_30648_stored_30656, __G_T_30648_stored_30753, __G_T_30648_stored_30783, __G_T_30648_stored_30813, __G_T_30648_stored_30844, __frontier_30637_alt_30725, _G_T_30648, _G_stored_30653, _G_stored_30737, _G_stored_30767, _G_stored_30797, _G_stored_30828, _frontier_30637, _frontier_alt_30661, _unvisited_alt_30677, _unvisited_to_sparse_30713, _unvisited_use_dense_30703, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_ac316c8f73f54f12963d3a4063407a16(_unvisited_stored_30709, _unvisited_stored_30710, _unvisited_size_30711, _unvisited_size_30712, __G_T_30648_stored_30656, __G_T_30648_stored_30753, __G_T_30648_stored_30783, __G_T_30648_stored_30813, __G_T_30648_stored_30844, __frontier_30637_alt_30725, _G_T_30648, _G_stored_30653, _G_stored_30737, _G_stored_30767, _G_stored_30797, _G_stored_30828, _frontier_30637, _frontier_alt_30661, _unvisited_alt_30677, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_use_dense_30703, _unvisited_to_sparse_30713)
                    _unvisited_size_30711 = glam_release!(_unvisited_size_30711, glam_args)
                    _unvisited_size_30712 = glam_release!(_unvisited_size_30712, glam_args)
                    _unvisited_stored_30709 = glam_release!(_unvisited_stored_30709, glam_args)
                    _unvisited_stored_30710 = glam_release!(_unvisited_stored_30710, glam_args)
                    if _unvisited_to_sparse_30713[]
                        _unvisited_to_sparse_30713 = glam_release!(_unvisited_to_sparse_30713, glam_args)
                        _unvisited_alt_30677 = glam_release!(_unvisited_alt_30677, glam_args)
                        _unvisited_alt_30677 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(unvisited, 0), finch_size(unvisited, 1), ))
                        (__G_T_30648_stored_30656, __G_T_30648_stored_30753, __G_T_30648_stored_30783, __G_T_30648_stored_30813, __G_T_30648_stored_30844, __frontier_30637_alt_30725, _G_T_30648, _G_stored_30653, _G_stored_30737, _G_stored_30767, _G_stored_30797, _G_stored_30828, _frontier_30637, _frontier_alt_30661, _unvisited_alt_30677, _unvisited_use_dense_30703, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_2bb8316023394d038333745d08caa9a9(unvisited, __G_T_30648_stored_30656, __G_T_30648_stored_30753, __G_T_30648_stored_30783, __G_T_30648_stored_30813, __G_T_30648_stored_30844, __frontier_30637_alt_30725, _G_T_30648, _G_stored_30653, _G_stored_30737, _G_stored_30767, _G_stored_30797, _G_stored_30828, _frontier_30637, _frontier_alt_30661, _unvisited_use_dense_30703, G, H, W, bc_update, d, frontier, nS0, paths, upd, _unvisited_alt_30677, finch_size(unvisited, 0), finch_size(unvisited, 1))
                    else
                        _unvisited_to_sparse_30713 = glam_release!(_unvisited_to_sparse_30713, glam_args)
                    end
                else
                    _unvisited_alt_30677 = glam_release!(_unvisited_alt_30677, glam_args)
                    _unvisited_alt_30677 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(paths, 0), finch_size(paths, 1), ))
                    (__G_T_30648_stored_30656, __G_T_30648_stored_30753, __G_T_30648_stored_30783, __G_T_30648_stored_30813, __G_T_30648_stored_30844, __frontier_30637_alt_30725, _G_T_30648, _G_stored_30653, _G_stored_30737, _G_stored_30767, _G_stored_30797, _G_stored_30828, _frontier_30637, _frontier_alt_30661, _unvisited_alt_30677, _unvisited_use_dense_30703, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_e213b7ea243949628cc453ebe8d5b8f8(paths, frontier, unvisited, __G_T_30648_stored_30656, __G_T_30648_stored_30753, __G_T_30648_stored_30783, __G_T_30648_stored_30813, __G_T_30648_stored_30844, __frontier_30637_alt_30725, _G_T_30648, _G_stored_30653, _G_stored_30737, _G_stored_30767, _G_stored_30797, _G_stored_30828, _frontier_30637, _frontier_alt_30661, _unvisited_use_dense_30703, G, H, W, bc_update, d, nS0, upd, _unvisited_alt_30677, finch_size(paths, 0), finch_size(paths, 1))
                end
            else
                _unvisited_in_dense_30680 = glam_release!(_unvisited_in_dense_30680, glam_args)
                _unvisited_size_30714 = glam_size(unvisited, 0)
                _unvisited_size_30715 = glam_size(unvisited, 1)
                __unvisited_alt_30677_stored_30716 = glam_dimension_size(_unvisited_alt_30677, 0)
                __unvisited_alt_30677_stored_30717 = glam_dimension_size(_unvisited_alt_30677, 1)
                _unvisited_est_30718 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _unvisited_use_dense_30703 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_30648_stored_30656, __G_T_30648_stored_30753, __G_T_30648_stored_30783, __G_T_30648_stored_30813, __G_T_30648_stored_30844, __frontier_30637_alt_30725, _G_T_30648, _G_stored_30653, _G_stored_30737, _G_stored_30767, _G_stored_30797, _G_stored_30828, _frontier_30637, _frontier_alt_30661, _unvisited_alt_30677, _unvisited_use_dense_30703, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_4c884e50ae804959a654aa1a6632baad(__unvisited_alt_30677_stored_30716, __unvisited_alt_30677_stored_30717, _unvisited_size_30714, _unvisited_size_30715, __G_T_30648_stored_30656, __G_T_30648_stored_30753, __G_T_30648_stored_30783, __G_T_30648_stored_30813, __G_T_30648_stored_30844, __frontier_30637_alt_30725, _G_T_30648, _G_stored_30653, _G_stored_30737, _G_stored_30767, _G_stored_30797, _G_stored_30828, _frontier_30637, _frontier_alt_30661, _unvisited_alt_30677, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_est_30718, _unvisited_use_dense_30703)
                __unvisited_alt_30677_stored_30716 = glam_release!(__unvisited_alt_30677_stored_30716, glam_args)
                __unvisited_alt_30677_stored_30717 = glam_release!(__unvisited_alt_30677_stored_30717, glam_args)
                _unvisited_est_30718 = glam_release!(_unvisited_est_30718, glam_args)
                _unvisited_size_30714 = glam_release!(_unvisited_size_30714, glam_args)
                _unvisited_size_30715 = glam_release!(_unvisited_size_30715, glam_args)
                if _unvisited_use_dense_30703[]
                    _unvisited_nnz_count_30681 = glam_release!(_unvisited_nnz_count_30681, glam_args)
                    unvisited = glam_release!(unvisited, glam_args)
                    unvisited = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(paths, 0), finch_size(paths, 1), ))
                    _unvisited_nnz_count_30681 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_30648_stored_30656, __G_T_30648_stored_30753, __G_T_30648_stored_30783, __G_T_30648_stored_30813, __G_T_30648_stored_30844, __frontier_30637_alt_30725, _G_T_30648, _G_stored_30653, _G_stored_30737, _G_stored_30767, _G_stored_30797, _G_stored_30828, _frontier_30637, _frontier_alt_30661, _unvisited_alt_30677, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_nnz_count_30681, ) = kernel_0cfc82af4a944fffb1fb8e70b9bb2310(paths, frontier, _unvisited_alt_30677, __G_T_30648_stored_30656, __G_T_30648_stored_30753, __G_T_30648_stored_30783, __G_T_30648_stored_30813, __G_T_30648_stored_30844, __frontier_30637_alt_30725, _G_T_30648, _G_stored_30653, _G_stored_30737, _G_stored_30767, _G_stored_30797, _G_stored_30828, _frontier_30637, _frontier_alt_30661, G, H, W, bc_update, d, nS0, upd, unvisited, _unvisited_nnz_count_30681, finch_size(paths, 0), finch_size(paths, 1))
                    _unvisited_use_dense_30703 = glam_release!(_unvisited_use_dense_30703, glam_args)
                    _unvisited_stored_30719 = glam_nnz(unvisited, _unvisited_nnz_count_30681, 0)
                    _unvisited_stored_30720 = glam_nnz(unvisited, _unvisited_nnz_count_30681, 1)
                    _unvisited_size_30721 = glam_size(unvisited, 0)
                    _unvisited_size_30722 = glam_size(unvisited, 1)
                    _unvisited_use_dense_30703 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _unvisited_to_sparse_30723 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_30648_stored_30656, __G_T_30648_stored_30753, __G_T_30648_stored_30783, __G_T_30648_stored_30813, __G_T_30648_stored_30844, __frontier_30637_alt_30725, _G_T_30648, _G_stored_30653, _G_stored_30737, _G_stored_30767, _G_stored_30797, _G_stored_30828, _frontier_30637, _frontier_alt_30661, _unvisited_alt_30677, _unvisited_to_sparse_30723, _unvisited_use_dense_30703, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_ac316c8f73f54f12963d3a4063407a16(_unvisited_stored_30719, _unvisited_stored_30720, _unvisited_size_30721, _unvisited_size_30722, __G_T_30648_stored_30656, __G_T_30648_stored_30753, __G_T_30648_stored_30783, __G_T_30648_stored_30813, __G_T_30648_stored_30844, __frontier_30637_alt_30725, _G_T_30648, _G_stored_30653, _G_stored_30737, _G_stored_30767, _G_stored_30797, _G_stored_30828, _frontier_30637, _frontier_alt_30661, _unvisited_alt_30677, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_use_dense_30703, _unvisited_to_sparse_30723)
                    _unvisited_size_30721 = glam_release!(_unvisited_size_30721, glam_args)
                    _unvisited_size_30722 = glam_release!(_unvisited_size_30722, glam_args)
                    _unvisited_stored_30719 = glam_release!(_unvisited_stored_30719, glam_args)
                    _unvisited_stored_30720 = glam_release!(_unvisited_stored_30720, glam_args)
                    if _unvisited_to_sparse_30723[]
                        _unvisited_to_sparse_30723 = glam_release!(_unvisited_to_sparse_30723, glam_args)
                        _unvisited_alt_30677 = glam_release!(_unvisited_alt_30677, glam_args)
                        _unvisited_alt_30677 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(unvisited, 0), finch_size(unvisited, 1), ))
                        (__G_T_30648_stored_30656, __G_T_30648_stored_30753, __G_T_30648_stored_30783, __G_T_30648_stored_30813, __G_T_30648_stored_30844, __frontier_30637_alt_30725, _G_T_30648, _G_stored_30653, _G_stored_30737, _G_stored_30767, _G_stored_30797, _G_stored_30828, _frontier_30637, _frontier_alt_30661, _unvisited_alt_30677, _unvisited_use_dense_30703, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_2bb8316023394d038333745d08caa9a9(unvisited, __G_T_30648_stored_30656, __G_T_30648_stored_30753, __G_T_30648_stored_30783, __G_T_30648_stored_30813, __G_T_30648_stored_30844, __frontier_30637_alt_30725, _G_T_30648, _G_stored_30653, _G_stored_30737, _G_stored_30767, _G_stored_30797, _G_stored_30828, _frontier_30637, _frontier_alt_30661, _unvisited_use_dense_30703, G, H, W, bc_update, d, frontier, nS0, paths, upd, _unvisited_alt_30677, finch_size(unvisited, 0), finch_size(unvisited, 1))
                    else
                        _unvisited_to_sparse_30723 = glam_release!(_unvisited_to_sparse_30723, glam_args)
                    end
                else
                    (__G_T_30648_stored_30656, __G_T_30648_stored_30753, __G_T_30648_stored_30783, __G_T_30648_stored_30813, __G_T_30648_stored_30844, __frontier_30637_alt_30725, _G_T_30648, _G_stored_30653, _G_stored_30737, _G_stored_30767, _G_stored_30797, _G_stored_30828, _frontier_30637, _frontier_alt_30661, _unvisited_alt_30677, _unvisited_use_dense_30703, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_b41eae221c264e87adc3c7f31c0d05a3(paths, frontier, _unvisited_alt_30677, __G_T_30648_stored_30656, __G_T_30648_stored_30753, __G_T_30648_stored_30783, __G_T_30648_stored_30813, __G_T_30648_stored_30844, __frontier_30637_alt_30725, _G_T_30648, _G_stored_30653, _G_stored_30737, _G_stored_30767, _G_stored_30797, _G_stored_30828, _frontier_30637, _frontier_alt_30661, _unvisited_use_dense_30703, G, H, W, bc_update, d, nS0, unvisited, upd, finch_size(paths, 0), finch_size(paths, 1))
                end
            end
            _unvisited_in_dense_30680 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__G_T_30648_stored_30656, __G_T_30648_stored_30753, __G_T_30648_stored_30783, __G_T_30648_stored_30813, __G_T_30648_stored_30844, __frontier_30637_alt_30725, _G_T_30648, _G_stored_30653, _G_stored_30737, _G_stored_30767, _G_stored_30797, _G_stored_30828, _frontier_30637, _frontier_alt_30661, _unvisited_alt_30677, _unvisited_in_dense_30680, _unvisited_use_dense_30703, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_0ae65714dfa34309ad2e4320e14deba1(_unvisited_use_dense_30703, __G_T_30648_stored_30656, __G_T_30648_stored_30753, __G_T_30648_stored_30783, __G_T_30648_stored_30813, __G_T_30648_stored_30844, __frontier_30637_alt_30725, _G_T_30648, _G_stored_30653, _G_stored_30737, _G_stored_30767, _G_stored_30797, _G_stored_30828, _frontier_30637, _frontier_alt_30661, _unvisited_alt_30677, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_in_dense_30680)
            _frontier_stored_30649 = glam_dimension_size(frontier, 0)
            if _unvisited_use_dense_30703[]
                _unvisited_use_dense_30703 = glam_release!(_unvisited_use_dense_30703, glam_args)
                _unvisited_stored_30650 = glam_nnz(unvisited, _unvisited_nnz_count_30681, 0)
                _frontier_stored_30651 = glam_dimension_size(frontier, 1)
                _G_size_30652 = glam_size(G, 0)
                _unvisited_stored_30654 = glam_nnz(unvisited, _unvisited_nnz_count_30681, 1)
                __G_T_30648_size_30655 = glam_size(_G_T_30648, 0)
                _frontier_size_30657 = glam_size(frontier, 1)
                _push_pull_cost_30658 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _push_pull_cost_30659 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _push_pull_condition_30660 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_30648_stored_30656, __G_T_30648_stored_30753, __G_T_30648_stored_30783, __G_T_30648_stored_30813, __G_T_30648_stored_30844, __frontier_30637_alt_30725, _G_T_30648, _G_stored_30653, _G_stored_30737, _G_stored_30767, _G_stored_30797, _G_stored_30828, _frontier_30637, _frontier_alt_30661, _push_pull_condition_30660, _unvisited_alt_30677, _unvisited_in_dense_30680, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_01b5544f7e4344ab8b3d4cfc740444eb(_frontier_stored_30649, _unvisited_stored_30650, _frontier_stored_30651, _G_size_30652, _G_stored_30653, _unvisited_stored_30654, __G_T_30648_size_30655, __G_T_30648_stored_30656, _frontier_size_30657, __G_T_30648_stored_30753, __G_T_30648_stored_30783, __G_T_30648_stored_30813, __G_T_30648_stored_30844, __frontier_30637_alt_30725, _G_T_30648, _G_stored_30737, _G_stored_30767, _G_stored_30797, _G_stored_30828, _frontier_30637, _frontier_alt_30661, _unvisited_alt_30677, _unvisited_in_dense_30680, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _push_pull_cost_30658, _push_pull_cost_30659, _push_pull_condition_30660)
                __G_T_30648_size_30655 = glam_release!(__G_T_30648_size_30655, glam_args)
                _G_size_30652 = glam_release!(_G_size_30652, glam_args)
                _frontier_size_30657 = glam_release!(_frontier_size_30657, glam_args)
                _frontier_stored_30649 = glam_release!(_frontier_stored_30649, glam_args)
                _frontier_stored_30651 = glam_release!(_frontier_stored_30651, glam_args)
                _push_pull_cost_30658 = glam_release!(_push_pull_cost_30658, glam_args)
                _push_pull_cost_30659 = glam_release!(_push_pull_cost_30659, glam_args)
                _unvisited_stored_30650 = glam_release!(_unvisited_stored_30650, glam_args)
                _unvisited_stored_30654 = glam_release!(_unvisited_stored_30654, glam_args)
                if _push_pull_condition_30660[]
                    _push_pull_condition_30660 = glam_release!(_push_pull_condition_30660, glam_args)
                    ___frontier_30637_alt_30725_size_30791 = glam_size(__frontier_30637_alt_30725, 0)
                    ___frontier_30637_alt_30725_size_30792 = glam_size(__frontier_30637_alt_30725, 1)
                    _frontier_stored_30793 = glam_dimension_size(frontier, 0)
                    _unvisited_stored_30794 = glam_nnz(unvisited, _unvisited_nnz_count_30681, 0)
                    _frontier_stored_30795 = glam_dimension_size(frontier, 1)
                    _G_size_30796 = glam_size(G, 0)
                    _unvisited_stored_30798 = glam_nnz(unvisited, _unvisited_nnz_count_30681, 1)
                    __frontier_30637_est_30799 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    __frontier_30637_use_dense_30790 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_30648_stored_30656, __G_T_30648_stored_30753, __G_T_30648_stored_30783, __G_T_30648_stored_30813, __G_T_30648_stored_30844, __frontier_30637_alt_30725, __frontier_30637_use_dense_30790, _G_T_30648, _G_stored_30653, _G_stored_30737, _G_stored_30767, _G_stored_30797, _G_stored_30828, _frontier_30637, _frontier_alt_30661, _unvisited_alt_30677, _unvisited_in_dense_30680, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_dc25d735146043cb9aae7edc1056c7fc(_frontier_stored_30793, _unvisited_stored_30794, _frontier_stored_30795, _G_size_30796, _G_stored_30797, _unvisited_stored_30798, ___frontier_30637_alt_30725_size_30791, ___frontier_30637_alt_30725_size_30792, __G_T_30648_stored_30656, __G_T_30648_stored_30753, __G_T_30648_stored_30783, __G_T_30648_stored_30813, __G_T_30648_stored_30844, __frontier_30637_alt_30725, _G_T_30648, _G_stored_30653, _G_stored_30737, _G_stored_30767, _G_stored_30828, _frontier_30637, _frontier_alt_30661, _unvisited_alt_30677, _unvisited_in_dense_30680, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_30637_est_30799, __frontier_30637_use_dense_30790)
                    ___frontier_30637_alt_30725_size_30791 = glam_release!(___frontier_30637_alt_30725_size_30791, glam_args)
                    ___frontier_30637_alt_30725_size_30792 = glam_release!(___frontier_30637_alt_30725_size_30792, glam_args)
                    __frontier_30637_est_30799 = glam_release!(__frontier_30637_est_30799, glam_args)
                    _G_size_30796 = glam_release!(_G_size_30796, glam_args)
                    _frontier_stored_30793 = glam_release!(_frontier_stored_30793, glam_args)
                    _frontier_stored_30795 = glam_release!(_frontier_stored_30795, glam_args)
                    _unvisited_stored_30794 = glam_release!(_unvisited_stored_30794, glam_args)
                    _unvisited_stored_30798 = glam_release!(_unvisited_stored_30798, glam_args)
                    if __frontier_30637_use_dense_30790[]
                        ___frontier_30637_alt_30725_nnz_count_30729 = glam_release!(___frontier_30637_alt_30725_nnz_count_30729, glam_args)
                        __frontier_30637_alt_30725 = glam_release!(__frontier_30637_alt_30725, glam_args)
                        __frontier_30637_alt_30725 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(frontier, 0), finch_size(G, 1), ))
                        ___frontier_30637_alt_30725_nnz_count_30729 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (__G_T_30648_stored_30656, __G_T_30648_stored_30753, __G_T_30648_stored_30783, __G_T_30648_stored_30813, __G_T_30648_stored_30844, __frontier_30637_alt_30725, _G_T_30648, _G_stored_30653, _G_stored_30737, _G_stored_30767, _G_stored_30797, _G_stored_30828, _frontier_30637, _frontier_alt_30661, _unvisited_alt_30677, _unvisited_in_dense_30680, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ___frontier_30637_alt_30725_nnz_count_30729, ) = kernel_83be09b5c8eb4ee3957263af2716e297(frontier, G, unvisited, __G_T_30648_stored_30656, __G_T_30648_stored_30753, __G_T_30648_stored_30783, __G_T_30648_stored_30813, __G_T_30648_stored_30844, _G_T_30648, _G_stored_30653, _G_stored_30737, _G_stored_30767, _G_stored_30797, _G_stored_30828, _frontier_30637, _frontier_alt_30661, _unvisited_alt_30677, _unvisited_in_dense_30680, H, W, bc_update, d, nS0, paths, upd, __frontier_30637_alt_30725, ___frontier_30637_alt_30725_nnz_count_30729, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(G, 1))
                        __frontier_30637_use_dense_30790 = glam_release!(__frontier_30637_use_dense_30790, glam_args)
                        ___frontier_30637_alt_30725_stored_30800 = glam_nnz(__frontier_30637_alt_30725, ___frontier_30637_alt_30725_nnz_count_30729, 0)
                        ___frontier_30637_alt_30725_stored_30801 = glam_nnz(__frontier_30637_alt_30725, ___frontier_30637_alt_30725_nnz_count_30729, 1)
                        ___frontier_30637_alt_30725_size_30802 = glam_size(__frontier_30637_alt_30725, 0)
                        ___frontier_30637_alt_30725_size_30803 = glam_size(__frontier_30637_alt_30725, 1)
                        __frontier_30637_use_dense_30790 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __frontier_30637_to_sparse_30804 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__G_T_30648_stored_30656, __G_T_30648_stored_30753, __G_T_30648_stored_30783, __G_T_30648_stored_30813, __G_T_30648_stored_30844, __frontier_30637_alt_30725, __frontier_30637_to_sparse_30804, __frontier_30637_use_dense_30790, _G_T_30648, _G_stored_30653, _G_stored_30737, _G_stored_30767, _G_stored_30797, _G_stored_30828, _frontier_30637, _frontier_alt_30661, _unvisited_alt_30677, _unvisited_in_dense_30680, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_a4032713d5d746f0bd77336af8827188(___frontier_30637_alt_30725_stored_30800, ___frontier_30637_alt_30725_stored_30801, ___frontier_30637_alt_30725_size_30802, ___frontier_30637_alt_30725_size_30803, __G_T_30648_stored_30656, __G_T_30648_stored_30753, __G_T_30648_stored_30783, __G_T_30648_stored_30813, __G_T_30648_stored_30844, __frontier_30637_alt_30725, _G_T_30648, _G_stored_30653, _G_stored_30737, _G_stored_30767, _G_stored_30797, _G_stored_30828, _frontier_30637, _frontier_alt_30661, _unvisited_alt_30677, _unvisited_in_dense_30680, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_30637_use_dense_30790, __frontier_30637_to_sparse_30804)
                        ___frontier_30637_alt_30725_size_30802 = glam_release!(___frontier_30637_alt_30725_size_30802, glam_args)
                        ___frontier_30637_alt_30725_size_30803 = glam_release!(___frontier_30637_alt_30725_size_30803, glam_args)
                        ___frontier_30637_alt_30725_stored_30800 = glam_release!(___frontier_30637_alt_30725_stored_30800, glam_args)
                        ___frontier_30637_alt_30725_stored_30801 = glam_release!(___frontier_30637_alt_30725_stored_30801, glam_args)
                        if __frontier_30637_to_sparse_30804[]
                            __frontier_30637_to_sparse_30804 = glam_release!(__frontier_30637_to_sparse_30804, glam_args)
                            _frontier_30637 = glam_release!(_frontier_30637, glam_args)
                            _frontier_30637 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_30637_alt_30725, 0), finch_size(__frontier_30637_alt_30725, 1), ))
                            (__G_T_30648_stored_30656, __G_T_30648_stored_30753, __G_T_30648_stored_30783, __G_T_30648_stored_30813, __G_T_30648_stored_30844, __frontier_30637_alt_30725, __frontier_30637_use_dense_30790, _G_T_30648, _G_stored_30653, _G_stored_30737, _G_stored_30767, _G_stored_30797, _G_stored_30828, _frontier_30637, _frontier_alt_30661, _unvisited_alt_30677, _unvisited_in_dense_30680, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_6bed718f9f994368b4315db028886e26(__frontier_30637_alt_30725, __G_T_30648_stored_30656, __G_T_30648_stored_30753, __G_T_30648_stored_30783, __G_T_30648_stored_30813, __G_T_30648_stored_30844, __frontier_30637_use_dense_30790, _G_T_30648, _G_stored_30653, _G_stored_30737, _G_stored_30767, _G_stored_30797, _G_stored_30828, _frontier_alt_30661, _unvisited_alt_30677, _unvisited_in_dense_30680, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_30637, finch_size(__frontier_30637_alt_30725, 0), finch_size(__frontier_30637_alt_30725, 1))
                        else
                            __frontier_30637_to_sparse_30804 = glam_release!(__frontier_30637_to_sparse_30804, glam_args)
                        end
                    else
                        _frontier_30637 = glam_release!(_frontier_30637, glam_args)
                        _frontier_30637 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(frontier, 0), finch_size(G, 1), ))
                        (__G_T_30648_stored_30656, __G_T_30648_stored_30753, __G_T_30648_stored_30783, __G_T_30648_stored_30813, __G_T_30648_stored_30844, __frontier_30637_alt_30725, __frontier_30637_use_dense_30790, _G_T_30648, _G_stored_30653, _G_stored_30737, _G_stored_30767, _G_stored_30797, _G_stored_30828, _frontier_30637, _frontier_alt_30661, _unvisited_alt_30677, _unvisited_in_dense_30680, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_49e33a5ac0524b399a2ea13fb7680d66(frontier, G, unvisited, __G_T_30648_stored_30656, __G_T_30648_stored_30753, __G_T_30648_stored_30783, __G_T_30648_stored_30813, __G_T_30648_stored_30844, __frontier_30637_alt_30725, __frontier_30637_use_dense_30790, _G_T_30648, _G_stored_30653, _G_stored_30737, _G_stored_30767, _G_stored_30797, _G_stored_30828, _frontier_alt_30661, _unvisited_alt_30677, _unvisited_in_dense_30680, H, W, bc_update, d, nS0, paths, upd, _frontier_30637, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(G, 1))
                    end
                    __frontier_30637_in_dense_30728 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_30648_stored_30656, __G_T_30648_stored_30753, __G_T_30648_stored_30783, __G_T_30648_stored_30813, __G_T_30648_stored_30844, __frontier_30637_alt_30725, __frontier_30637_in_dense_30728, _G_T_30648, _G_stored_30653, _G_stored_30737, _G_stored_30767, _G_stored_30797, _G_stored_30828, _frontier_30637, _frontier_alt_30661, _unvisited_alt_30677, _unvisited_in_dense_30680, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_9a4d84268eaf4034ad0664b56fc70833(__frontier_30637_use_dense_30790, __G_T_30648_stored_30656, __G_T_30648_stored_30753, __G_T_30648_stored_30783, __G_T_30648_stored_30813, __G_T_30648_stored_30844, __frontier_30637_alt_30725, _G_T_30648, _G_stored_30653, _G_stored_30737, _G_stored_30767, _G_stored_30797, _G_stored_30828, _frontier_30637, _frontier_alt_30661, _unvisited_alt_30677, _unvisited_in_dense_30680, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_30637_in_dense_30728)
                    __frontier_30637_use_dense_30790 = glam_release!(__frontier_30637_use_dense_30790, glam_args)
                else
                    _push_pull_condition_30660 = glam_release!(_push_pull_condition_30660, glam_args)
                    ___frontier_30637_alt_30725_size_30806 = glam_size(__frontier_30637_alt_30725, 0)
                    ___frontier_30637_alt_30725_size_30807 = glam_size(__frontier_30637_alt_30725, 1)
                    _frontier_stored_30808 = glam_dimension_size(frontier, 0)
                    _unvisited_stored_30809 = glam_nnz(unvisited, _unvisited_nnz_count_30681, 0)
                    __G_T_30648_size_30810 = glam_size(_G_T_30648, 0)
                    _unvisited_stored_30811 = glam_nnz(unvisited, _unvisited_nnz_count_30681, 1)
                    _frontier_stored_30812 = glam_dimension_size(frontier, 1)
                    _frontier_size_30814 = glam_size(frontier, 1)
                    __frontier_30637_est_30815 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    __frontier_30637_use_dense_30805 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_30648_stored_30656, __G_T_30648_stored_30753, __G_T_30648_stored_30783, __G_T_30648_stored_30813, __G_T_30648_stored_30844, __frontier_30637_alt_30725, __frontier_30637_use_dense_30805, _G_T_30648, _G_stored_30653, _G_stored_30737, _G_stored_30767, _G_stored_30797, _G_stored_30828, _frontier_30637, _frontier_alt_30661, _unvisited_alt_30677, _unvisited_in_dense_30680, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_c137b9639faf4fa49829a2e73f9a8a1d(_frontier_stored_30808, _unvisited_stored_30809, __G_T_30648_size_30810, _unvisited_stored_30811, _frontier_stored_30812, __G_T_30648_stored_30813, _frontier_size_30814, ___frontier_30637_alt_30725_size_30806, ___frontier_30637_alt_30725_size_30807, __G_T_30648_stored_30656, __G_T_30648_stored_30753, __G_T_30648_stored_30783, __G_T_30648_stored_30844, __frontier_30637_alt_30725, _G_T_30648, _G_stored_30653, _G_stored_30737, _G_stored_30767, _G_stored_30797, _G_stored_30828, _frontier_30637, _frontier_alt_30661, _unvisited_alt_30677, _unvisited_in_dense_30680, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_30637_est_30815, __frontier_30637_use_dense_30805)
                    ___frontier_30637_alt_30725_size_30806 = glam_release!(___frontier_30637_alt_30725_size_30806, glam_args)
                    ___frontier_30637_alt_30725_size_30807 = glam_release!(___frontier_30637_alt_30725_size_30807, glam_args)
                    __G_T_30648_size_30810 = glam_release!(__G_T_30648_size_30810, glam_args)
                    __frontier_30637_est_30815 = glam_release!(__frontier_30637_est_30815, glam_args)
                    _frontier_size_30814 = glam_release!(_frontier_size_30814, glam_args)
                    _frontier_stored_30808 = glam_release!(_frontier_stored_30808, glam_args)
                    _frontier_stored_30812 = glam_release!(_frontier_stored_30812, glam_args)
                    _unvisited_stored_30809 = glam_release!(_unvisited_stored_30809, glam_args)
                    _unvisited_stored_30811 = glam_release!(_unvisited_stored_30811, glam_args)
                    if __frontier_30637_use_dense_30805[]
                        ___frontier_30637_alt_30725_nnz_count_30729 = glam_release!(___frontier_30637_alt_30725_nnz_count_30729, glam_args)
                        __frontier_30637_alt_30725 = glam_release!(__frontier_30637_alt_30725, glam_args)
                        __frontier_30637_alt_30725 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(frontier, 0), finch_size(_G_T_30648, 0), ))
                        ___frontier_30637_alt_30725_nnz_count_30729 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        _short_circuit_36276 = Finch.ShortCircuitScalar{0.0, Float64}()
                        (__G_T_30648_stored_30656, __G_T_30648_stored_30753, __G_T_30648_stored_30783, __G_T_30648_stored_30813, __G_T_30648_stored_30844, __frontier_30637_alt_30725, _G_T_30648, _G_stored_30653, _G_stored_30737, _G_stored_30767, _G_stored_30797, _G_stored_30828, _frontier_30637, _frontier_alt_30661, _unvisited_alt_30677, _unvisited_in_dense_30680, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ___frontier_30637_alt_30725_nnz_count_30729, ) = kernel_d7fcbc71e0ce46e99fd54721d7c97a47(frontier, _G_T_30648, unvisited, __G_T_30648_stored_30656, __G_T_30648_stored_30753, __G_T_30648_stored_30783, __G_T_30648_stored_30813, __G_T_30648_stored_30844, _G_stored_30653, _G_stored_30737, _G_stored_30767, _G_stored_30797, _G_stored_30828, _frontier_30637, _frontier_alt_30661, _unvisited_alt_30677, _unvisited_in_dense_30680, G, H, W, bc_update, d, nS0, paths, upd, __frontier_30637_alt_30725, ___frontier_30637_alt_30725_nnz_count_30729, _short_circuit_36276, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(_G_T_30648, 0))
                        __frontier_30637_use_dense_30805 = glam_release!(__frontier_30637_use_dense_30805, glam_args)
                        _short_circuit_36276 = glam_release!(_short_circuit_36276, glam_args)
                        ___frontier_30637_alt_30725_stored_30816 = glam_nnz(__frontier_30637_alt_30725, ___frontier_30637_alt_30725_nnz_count_30729, 0)
                        ___frontier_30637_alt_30725_stored_30817 = glam_nnz(__frontier_30637_alt_30725, ___frontier_30637_alt_30725_nnz_count_30729, 1)
                        ___frontier_30637_alt_30725_size_30818 = glam_size(__frontier_30637_alt_30725, 0)
                        ___frontier_30637_alt_30725_size_30819 = glam_size(__frontier_30637_alt_30725, 1)
                        __frontier_30637_use_dense_30805 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __frontier_30637_to_sparse_30820 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__G_T_30648_stored_30656, __G_T_30648_stored_30753, __G_T_30648_stored_30783, __G_T_30648_stored_30813, __G_T_30648_stored_30844, __frontier_30637_alt_30725, __frontier_30637_to_sparse_30820, __frontier_30637_use_dense_30805, _G_T_30648, _G_stored_30653, _G_stored_30737, _G_stored_30767, _G_stored_30797, _G_stored_30828, _frontier_30637, _frontier_alt_30661, _unvisited_alt_30677, _unvisited_in_dense_30680, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_a4032713d5d746f0bd77336af8827188(___frontier_30637_alt_30725_stored_30816, ___frontier_30637_alt_30725_stored_30817, ___frontier_30637_alt_30725_size_30818, ___frontier_30637_alt_30725_size_30819, __G_T_30648_stored_30656, __G_T_30648_stored_30753, __G_T_30648_stored_30783, __G_T_30648_stored_30813, __G_T_30648_stored_30844, __frontier_30637_alt_30725, _G_T_30648, _G_stored_30653, _G_stored_30737, _G_stored_30767, _G_stored_30797, _G_stored_30828, _frontier_30637, _frontier_alt_30661, _unvisited_alt_30677, _unvisited_in_dense_30680, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_30637_use_dense_30805, __frontier_30637_to_sparse_30820)
                        ___frontier_30637_alt_30725_size_30818 = glam_release!(___frontier_30637_alt_30725_size_30818, glam_args)
                        ___frontier_30637_alt_30725_size_30819 = glam_release!(___frontier_30637_alt_30725_size_30819, glam_args)
                        ___frontier_30637_alt_30725_stored_30816 = glam_release!(___frontier_30637_alt_30725_stored_30816, glam_args)
                        ___frontier_30637_alt_30725_stored_30817 = glam_release!(___frontier_30637_alt_30725_stored_30817, glam_args)
                        if __frontier_30637_to_sparse_30820[]
                            __frontier_30637_to_sparse_30820 = glam_release!(__frontier_30637_to_sparse_30820, glam_args)
                            _frontier_30637 = glam_release!(_frontier_30637, glam_args)
                            _frontier_30637 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_30637_alt_30725, 0), finch_size(__frontier_30637_alt_30725, 1), ))
                            (__G_T_30648_stored_30656, __G_T_30648_stored_30753, __G_T_30648_stored_30783, __G_T_30648_stored_30813, __G_T_30648_stored_30844, __frontier_30637_alt_30725, __frontier_30637_use_dense_30805, _G_T_30648, _G_stored_30653, _G_stored_30737, _G_stored_30767, _G_stored_30797, _G_stored_30828, _frontier_30637, _frontier_alt_30661, _unvisited_alt_30677, _unvisited_in_dense_30680, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_6bed718f9f994368b4315db028886e26(__frontier_30637_alt_30725, __G_T_30648_stored_30656, __G_T_30648_stored_30753, __G_T_30648_stored_30783, __G_T_30648_stored_30813, __G_T_30648_stored_30844, __frontier_30637_use_dense_30805, _G_T_30648, _G_stored_30653, _G_stored_30737, _G_stored_30767, _G_stored_30797, _G_stored_30828, _frontier_alt_30661, _unvisited_alt_30677, _unvisited_in_dense_30680, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_30637, finch_size(__frontier_30637_alt_30725, 0), finch_size(__frontier_30637_alt_30725, 1))
                        else
                            __frontier_30637_to_sparse_30820 = glam_release!(__frontier_30637_to_sparse_30820, glam_args)
                        end
                    else
                        _frontier_30637 = glam_release!(_frontier_30637, glam_args)
                        _frontier_30637 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(frontier, 0), finch_size(_G_T_30648, 0), ))
                        _short_circuit_36363 = Finch.ShortCircuitScalar{0.0, Float64}()
                        (__G_T_30648_stored_30656, __G_T_30648_stored_30753, __G_T_30648_stored_30783, __G_T_30648_stored_30813, __G_T_30648_stored_30844, __frontier_30637_alt_30725, __frontier_30637_use_dense_30805, _G_T_30648, _G_stored_30653, _G_stored_30737, _G_stored_30767, _G_stored_30797, _G_stored_30828, _frontier_30637, _frontier_alt_30661, _unvisited_alt_30677, _unvisited_in_dense_30680, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_139e1209ca5748eebd660f1c8e6915bd(frontier, _G_T_30648, unvisited, __G_T_30648_stored_30656, __G_T_30648_stored_30753, __G_T_30648_stored_30783, __G_T_30648_stored_30813, __G_T_30648_stored_30844, __frontier_30637_alt_30725, __frontier_30637_use_dense_30805, _G_stored_30653, _G_stored_30737, _G_stored_30767, _G_stored_30797, _G_stored_30828, _frontier_alt_30661, _unvisited_alt_30677, _unvisited_in_dense_30680, G, H, W, bc_update, d, nS0, paths, upd, _frontier_30637, _short_circuit_36363, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(_G_T_30648, 0))
                        _short_circuit_36363 = glam_release!(_short_circuit_36363, glam_args)
                    end
                    __frontier_30637_in_dense_30728 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_30648_stored_30656, __G_T_30648_stored_30753, __G_T_30648_stored_30783, __G_T_30648_stored_30813, __G_T_30648_stored_30844, __frontier_30637_alt_30725, __frontier_30637_in_dense_30728, _G_T_30648, _G_stored_30653, _G_stored_30737, _G_stored_30767, _G_stored_30797, _G_stored_30828, _frontier_30637, _frontier_alt_30661, _unvisited_alt_30677, _unvisited_in_dense_30680, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_9a4d84268eaf4034ad0664b56fc70833(__frontier_30637_use_dense_30805, __G_T_30648_stored_30656, __G_T_30648_stored_30753, __G_T_30648_stored_30783, __G_T_30648_stored_30813, __G_T_30648_stored_30844, __frontier_30637_alt_30725, _G_T_30648, _G_stored_30653, _G_stored_30737, _G_stored_30767, _G_stored_30797, _G_stored_30828, _frontier_30637, _frontier_alt_30661, _unvisited_alt_30677, _unvisited_in_dense_30680, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_30637_in_dense_30728)
                    __frontier_30637_use_dense_30805 = glam_release!(__frontier_30637_use_dense_30805, glam_args)
                end
            else
                _unvisited_use_dense_30703 = glam_release!(_unvisited_use_dense_30703, glam_args)
                _unvisited_stored_30650 = glam_dimension_size(_unvisited_alt_30677, 0)
                _frontier_stored_30651 = glam_dimension_size(frontier, 1)
                _G_size_30652 = glam_size(G, 0)
                _unvisited_stored_30654 = glam_dimension_size(_unvisited_alt_30677, 1)
                __G_T_30648_size_30655 = glam_size(_G_T_30648, 0)
                _frontier_size_30657 = glam_size(frontier, 1)
                _push_pull_cost_30658 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _push_pull_cost_30659 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _push_pull_condition_30660 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_30648_stored_30656, __G_T_30648_stored_30753, __G_T_30648_stored_30783, __G_T_30648_stored_30813, __G_T_30648_stored_30844, __frontier_30637_alt_30725, _G_T_30648, _G_stored_30653, _G_stored_30737, _G_stored_30767, _G_stored_30797, _G_stored_30828, _frontier_30637, _frontier_alt_30661, _push_pull_condition_30660, _unvisited_alt_30677, _unvisited_in_dense_30680, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_01b5544f7e4344ab8b3d4cfc740444eb(_frontier_stored_30649, _unvisited_stored_30650, _frontier_stored_30651, _G_size_30652, _G_stored_30653, _unvisited_stored_30654, __G_T_30648_size_30655, __G_T_30648_stored_30656, _frontier_size_30657, __G_T_30648_stored_30753, __G_T_30648_stored_30783, __G_T_30648_stored_30813, __G_T_30648_stored_30844, __frontier_30637_alt_30725, _G_T_30648, _G_stored_30737, _G_stored_30767, _G_stored_30797, _G_stored_30828, _frontier_30637, _frontier_alt_30661, _unvisited_alt_30677, _unvisited_in_dense_30680, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _push_pull_cost_30658, _push_pull_cost_30659, _push_pull_condition_30660)
                __G_T_30648_size_30655 = glam_release!(__G_T_30648_size_30655, glam_args)
                _G_size_30652 = glam_release!(_G_size_30652, glam_args)
                _frontier_size_30657 = glam_release!(_frontier_size_30657, glam_args)
                _frontier_stored_30649 = glam_release!(_frontier_stored_30649, glam_args)
                _frontier_stored_30651 = glam_release!(_frontier_stored_30651, glam_args)
                _push_pull_cost_30658 = glam_release!(_push_pull_cost_30658, glam_args)
                _push_pull_cost_30659 = glam_release!(_push_pull_cost_30659, glam_args)
                _unvisited_stored_30650 = glam_release!(_unvisited_stored_30650, glam_args)
                _unvisited_stored_30654 = glam_release!(_unvisited_stored_30654, glam_args)
                if _push_pull_condition_30660[]
                    _push_pull_condition_30660 = glam_release!(_push_pull_condition_30660, glam_args)
                    ___frontier_30637_alt_30725_size_30822 = glam_size(__frontier_30637_alt_30725, 0)
                    ___frontier_30637_alt_30725_size_30823 = glam_size(__frontier_30637_alt_30725, 1)
                    _frontier_stored_30824 = glam_dimension_size(frontier, 0)
                    __unvisited_alt_30677_size_30825 = glam_size(_unvisited_alt_30677, 0)
                    _frontier_stored_30826 = glam_dimension_size(frontier, 1)
                    _G_size_30827 = glam_size(G, 0)
                    __unvisited_alt_30677_stored_30829 = glam_dimension_size(_unvisited_alt_30677, 1)
                    __frontier_30637_est_30830 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    __frontier_30637_use_dense_30821 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_30648_stored_30656, __G_T_30648_stored_30753, __G_T_30648_stored_30783, __G_T_30648_stored_30813, __G_T_30648_stored_30844, __frontier_30637_alt_30725, __frontier_30637_use_dense_30821, _G_T_30648, _G_stored_30653, _G_stored_30737, _G_stored_30767, _G_stored_30797, _G_stored_30828, _frontier_30637, _frontier_alt_30661, _unvisited_alt_30677, _unvisited_in_dense_30680, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_ff61a84ae1024c74b98b68b981690ab9(_frontier_stored_30824, __unvisited_alt_30677_size_30825, _frontier_stored_30826, _G_size_30827, _G_stored_30828, __unvisited_alt_30677_stored_30829, ___frontier_30637_alt_30725_size_30822, ___frontier_30637_alt_30725_size_30823, __G_T_30648_stored_30656, __G_T_30648_stored_30753, __G_T_30648_stored_30783, __G_T_30648_stored_30813, __G_T_30648_stored_30844, __frontier_30637_alt_30725, _G_T_30648, _G_stored_30653, _G_stored_30737, _G_stored_30767, _G_stored_30797, _frontier_30637, _frontier_alt_30661, _unvisited_alt_30677, _unvisited_in_dense_30680, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_30637_est_30830, __frontier_30637_use_dense_30821)
                    ___frontier_30637_alt_30725_size_30822 = glam_release!(___frontier_30637_alt_30725_size_30822, glam_args)
                    ___frontier_30637_alt_30725_size_30823 = glam_release!(___frontier_30637_alt_30725_size_30823, glam_args)
                    __frontier_30637_est_30830 = glam_release!(__frontier_30637_est_30830, glam_args)
                    __unvisited_alt_30677_size_30825 = glam_release!(__unvisited_alt_30677_size_30825, glam_args)
                    __unvisited_alt_30677_stored_30829 = glam_release!(__unvisited_alt_30677_stored_30829, glam_args)
                    _G_size_30827 = glam_release!(_G_size_30827, glam_args)
                    _frontier_stored_30824 = glam_release!(_frontier_stored_30824, glam_args)
                    _frontier_stored_30826 = glam_release!(_frontier_stored_30826, glam_args)
                    if __frontier_30637_use_dense_30821[]
                        ___frontier_30637_alt_30725_nnz_count_30729 = glam_release!(___frontier_30637_alt_30725_nnz_count_30729, glam_args)
                        __frontier_30637_alt_30725 = glam_release!(__frontier_30637_alt_30725, glam_args)
                        __frontier_30637_alt_30725 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(frontier, 0), finch_size(G, 1), ))
                        ___frontier_30637_alt_30725_nnz_count_30729 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (__G_T_30648_stored_30656, __G_T_30648_stored_30753, __G_T_30648_stored_30783, __G_T_30648_stored_30813, __G_T_30648_stored_30844, __frontier_30637_alt_30725, _G_T_30648, _G_stored_30653, _G_stored_30737, _G_stored_30767, _G_stored_30797, _G_stored_30828, _frontier_30637, _frontier_alt_30661, _unvisited_alt_30677, _unvisited_in_dense_30680, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ___frontier_30637_alt_30725_nnz_count_30729, ) = kernel_899ff1cea0064e8ba84775146bf66c2b(frontier, G, _unvisited_alt_30677, __G_T_30648_stored_30656, __G_T_30648_stored_30753, __G_T_30648_stored_30783, __G_T_30648_stored_30813, __G_T_30648_stored_30844, _G_T_30648, _G_stored_30653, _G_stored_30737, _G_stored_30767, _G_stored_30797, _G_stored_30828, _frontier_30637, _frontier_alt_30661, _unvisited_in_dense_30680, H, W, bc_update, d, nS0, paths, unvisited, upd, __frontier_30637_alt_30725, ___frontier_30637_alt_30725_nnz_count_30729, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(G, 1))
                        __frontier_30637_use_dense_30821 = glam_release!(__frontier_30637_use_dense_30821, glam_args)
                        ___frontier_30637_alt_30725_stored_30831 = glam_nnz(__frontier_30637_alt_30725, ___frontier_30637_alt_30725_nnz_count_30729, 0)
                        ___frontier_30637_alt_30725_stored_30832 = glam_nnz(__frontier_30637_alt_30725, ___frontier_30637_alt_30725_nnz_count_30729, 1)
                        ___frontier_30637_alt_30725_size_30833 = glam_size(__frontier_30637_alt_30725, 0)
                        ___frontier_30637_alt_30725_size_30834 = glam_size(__frontier_30637_alt_30725, 1)
                        __frontier_30637_use_dense_30821 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __frontier_30637_to_sparse_30835 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__G_T_30648_stored_30656, __G_T_30648_stored_30753, __G_T_30648_stored_30783, __G_T_30648_stored_30813, __G_T_30648_stored_30844, __frontier_30637_alt_30725, __frontier_30637_to_sparse_30835, __frontier_30637_use_dense_30821, _G_T_30648, _G_stored_30653, _G_stored_30737, _G_stored_30767, _G_stored_30797, _G_stored_30828, _frontier_30637, _frontier_alt_30661, _unvisited_alt_30677, _unvisited_in_dense_30680, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_a4032713d5d746f0bd77336af8827188(___frontier_30637_alt_30725_stored_30831, ___frontier_30637_alt_30725_stored_30832, ___frontier_30637_alt_30725_size_30833, ___frontier_30637_alt_30725_size_30834, __G_T_30648_stored_30656, __G_T_30648_stored_30753, __G_T_30648_stored_30783, __G_T_30648_stored_30813, __G_T_30648_stored_30844, __frontier_30637_alt_30725, _G_T_30648, _G_stored_30653, _G_stored_30737, _G_stored_30767, _G_stored_30797, _G_stored_30828, _frontier_30637, _frontier_alt_30661, _unvisited_alt_30677, _unvisited_in_dense_30680, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_30637_use_dense_30821, __frontier_30637_to_sparse_30835)
                        ___frontier_30637_alt_30725_size_30833 = glam_release!(___frontier_30637_alt_30725_size_30833, glam_args)
                        ___frontier_30637_alt_30725_size_30834 = glam_release!(___frontier_30637_alt_30725_size_30834, glam_args)
                        ___frontier_30637_alt_30725_stored_30831 = glam_release!(___frontier_30637_alt_30725_stored_30831, glam_args)
                        ___frontier_30637_alt_30725_stored_30832 = glam_release!(___frontier_30637_alt_30725_stored_30832, glam_args)
                        if __frontier_30637_to_sparse_30835[]
                            __frontier_30637_to_sparse_30835 = glam_release!(__frontier_30637_to_sparse_30835, glam_args)
                            _frontier_30637 = glam_release!(_frontier_30637, glam_args)
                            _frontier_30637 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_30637_alt_30725, 0), finch_size(__frontier_30637_alt_30725, 1), ))
                            (__G_T_30648_stored_30656, __G_T_30648_stored_30753, __G_T_30648_stored_30783, __G_T_30648_stored_30813, __G_T_30648_stored_30844, __frontier_30637_alt_30725, __frontier_30637_use_dense_30821, _G_T_30648, _G_stored_30653, _G_stored_30737, _G_stored_30767, _G_stored_30797, _G_stored_30828, _frontier_30637, _frontier_alt_30661, _unvisited_alt_30677, _unvisited_in_dense_30680, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_6bed718f9f994368b4315db028886e26(__frontier_30637_alt_30725, __G_T_30648_stored_30656, __G_T_30648_stored_30753, __G_T_30648_stored_30783, __G_T_30648_stored_30813, __G_T_30648_stored_30844, __frontier_30637_use_dense_30821, _G_T_30648, _G_stored_30653, _G_stored_30737, _G_stored_30767, _G_stored_30797, _G_stored_30828, _frontier_alt_30661, _unvisited_alt_30677, _unvisited_in_dense_30680, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_30637, finch_size(__frontier_30637_alt_30725, 0), finch_size(__frontier_30637_alt_30725, 1))
                        else
                            __frontier_30637_to_sparse_30835 = glam_release!(__frontier_30637_to_sparse_30835, glam_args)
                        end
                    else
                        _frontier_30637 = glam_release!(_frontier_30637, glam_args)
                        _frontier_30637 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(frontier, 0), finch_size(G, 1), ))
                        (__G_T_30648_stored_30656, __G_T_30648_stored_30753, __G_T_30648_stored_30783, __G_T_30648_stored_30813, __G_T_30648_stored_30844, __frontier_30637_alt_30725, __frontier_30637_use_dense_30821, _G_T_30648, _G_stored_30653, _G_stored_30737, _G_stored_30767, _G_stored_30797, _G_stored_30828, _frontier_30637, _frontier_alt_30661, _unvisited_alt_30677, _unvisited_in_dense_30680, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_412892b37f094df89051329ea4111fba(frontier, G, _unvisited_alt_30677, __G_T_30648_stored_30656, __G_T_30648_stored_30753, __G_T_30648_stored_30783, __G_T_30648_stored_30813, __G_T_30648_stored_30844, __frontier_30637_alt_30725, __frontier_30637_use_dense_30821, _G_T_30648, _G_stored_30653, _G_stored_30737, _G_stored_30767, _G_stored_30797, _G_stored_30828, _frontier_alt_30661, _unvisited_in_dense_30680, H, W, bc_update, d, nS0, paths, unvisited, upd, _frontier_30637, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(G, 1))
                    end
                    __frontier_30637_in_dense_30728 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_30648_stored_30656, __G_T_30648_stored_30753, __G_T_30648_stored_30783, __G_T_30648_stored_30813, __G_T_30648_stored_30844, __frontier_30637_alt_30725, __frontier_30637_in_dense_30728, _G_T_30648, _G_stored_30653, _G_stored_30737, _G_stored_30767, _G_stored_30797, _G_stored_30828, _frontier_30637, _frontier_alt_30661, _unvisited_alt_30677, _unvisited_in_dense_30680, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_9a4d84268eaf4034ad0664b56fc70833(__frontier_30637_use_dense_30821, __G_T_30648_stored_30656, __G_T_30648_stored_30753, __G_T_30648_stored_30783, __G_T_30648_stored_30813, __G_T_30648_stored_30844, __frontier_30637_alt_30725, _G_T_30648, _G_stored_30653, _G_stored_30737, _G_stored_30767, _G_stored_30797, _G_stored_30828, _frontier_30637, _frontier_alt_30661, _unvisited_alt_30677, _unvisited_in_dense_30680, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_30637_in_dense_30728)
                    __frontier_30637_use_dense_30821 = glam_release!(__frontier_30637_use_dense_30821, glam_args)
                else
                    _push_pull_condition_30660 = glam_release!(_push_pull_condition_30660, glam_args)
                    ___frontier_30637_alt_30725_size_30837 = glam_size(__frontier_30637_alt_30725, 0)
                    ___frontier_30637_alt_30725_size_30838 = glam_size(__frontier_30637_alt_30725, 1)
                    _frontier_stored_30839 = glam_dimension_size(frontier, 0)
                    __unvisited_alt_30677_size_30840 = glam_size(_unvisited_alt_30677, 0)
                    __G_T_30648_size_30841 = glam_size(_G_T_30648, 0)
                    __unvisited_alt_30677_stored_30842 = glam_dimension_size(_unvisited_alt_30677, 1)
                    _frontier_stored_30843 = glam_dimension_size(frontier, 1)
                    _frontier_size_30845 = glam_size(frontier, 1)
                    __frontier_30637_est_30846 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    __frontier_30637_use_dense_30836 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_30648_stored_30656, __G_T_30648_stored_30753, __G_T_30648_stored_30783, __G_T_30648_stored_30813, __G_T_30648_stored_30844, __frontier_30637_alt_30725, __frontier_30637_use_dense_30836, _G_T_30648, _G_stored_30653, _G_stored_30737, _G_stored_30767, _G_stored_30797, _G_stored_30828, _frontier_30637, _frontier_alt_30661, _unvisited_alt_30677, _unvisited_in_dense_30680, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_7e9ff03615ef4352a71e21732ecfa6b0(_frontier_stored_30839, __unvisited_alt_30677_size_30840, __G_T_30648_size_30841, __unvisited_alt_30677_stored_30842, _frontier_stored_30843, __G_T_30648_stored_30844, _frontier_size_30845, ___frontier_30637_alt_30725_size_30837, ___frontier_30637_alt_30725_size_30838, __G_T_30648_stored_30656, __G_T_30648_stored_30753, __G_T_30648_stored_30783, __G_T_30648_stored_30813, __frontier_30637_alt_30725, _G_T_30648, _G_stored_30653, _G_stored_30737, _G_stored_30767, _G_stored_30797, _G_stored_30828, _frontier_30637, _frontier_alt_30661, _unvisited_alt_30677, _unvisited_in_dense_30680, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_30637_est_30846, __frontier_30637_use_dense_30836)
                    ___frontier_30637_alt_30725_size_30837 = glam_release!(___frontier_30637_alt_30725_size_30837, glam_args)
                    ___frontier_30637_alt_30725_size_30838 = glam_release!(___frontier_30637_alt_30725_size_30838, glam_args)
                    __G_T_30648_size_30841 = glam_release!(__G_T_30648_size_30841, glam_args)
                    __frontier_30637_est_30846 = glam_release!(__frontier_30637_est_30846, glam_args)
                    __unvisited_alt_30677_size_30840 = glam_release!(__unvisited_alt_30677_size_30840, glam_args)
                    __unvisited_alt_30677_stored_30842 = glam_release!(__unvisited_alt_30677_stored_30842, glam_args)
                    _frontier_size_30845 = glam_release!(_frontier_size_30845, glam_args)
                    _frontier_stored_30839 = glam_release!(_frontier_stored_30839, glam_args)
                    _frontier_stored_30843 = glam_release!(_frontier_stored_30843, glam_args)
                    if __frontier_30637_use_dense_30836[]
                        ___frontier_30637_alt_30725_nnz_count_30729 = glam_release!(___frontier_30637_alt_30725_nnz_count_30729, glam_args)
                        __frontier_30637_alt_30725 = glam_release!(__frontier_30637_alt_30725, glam_args)
                        __frontier_30637_alt_30725 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(frontier, 0), finch_size(_G_T_30648, 0), ))
                        ___frontier_30637_alt_30725_nnz_count_30729 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        _short_circuit_37429 = Finch.ShortCircuitScalar{0.0, Float64}()
                        (__G_T_30648_stored_30656, __G_T_30648_stored_30753, __G_T_30648_stored_30783, __G_T_30648_stored_30813, __G_T_30648_stored_30844, __frontier_30637_alt_30725, _G_T_30648, _G_stored_30653, _G_stored_30737, _G_stored_30767, _G_stored_30797, _G_stored_30828, _frontier_30637, _frontier_alt_30661, _unvisited_alt_30677, _unvisited_in_dense_30680, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ___frontier_30637_alt_30725_nnz_count_30729, ) = kernel_ff0b73d5842045858add644f7181fccc(frontier, _G_T_30648, _unvisited_alt_30677, __G_T_30648_stored_30656, __G_T_30648_stored_30753, __G_T_30648_stored_30783, __G_T_30648_stored_30813, __G_T_30648_stored_30844, _G_stored_30653, _G_stored_30737, _G_stored_30767, _G_stored_30797, _G_stored_30828, _frontier_30637, _frontier_alt_30661, _unvisited_in_dense_30680, G, H, W, bc_update, d, nS0, paths, unvisited, upd, __frontier_30637_alt_30725, ___frontier_30637_alt_30725_nnz_count_30729, _short_circuit_37429, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(_G_T_30648, 0))
                        __frontier_30637_use_dense_30836 = glam_release!(__frontier_30637_use_dense_30836, glam_args)
                        _short_circuit_37429 = glam_release!(_short_circuit_37429, glam_args)
                        ___frontier_30637_alt_30725_stored_30847 = glam_nnz(__frontier_30637_alt_30725, ___frontier_30637_alt_30725_nnz_count_30729, 0)
                        ___frontier_30637_alt_30725_stored_30848 = glam_nnz(__frontier_30637_alt_30725, ___frontier_30637_alt_30725_nnz_count_30729, 1)
                        ___frontier_30637_alt_30725_size_30849 = glam_size(__frontier_30637_alt_30725, 0)
                        ___frontier_30637_alt_30725_size_30850 = glam_size(__frontier_30637_alt_30725, 1)
                        __frontier_30637_use_dense_30836 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __frontier_30637_to_sparse_30851 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__G_T_30648_stored_30656, __G_T_30648_stored_30753, __G_T_30648_stored_30783, __G_T_30648_stored_30813, __G_T_30648_stored_30844, __frontier_30637_alt_30725, __frontier_30637_to_sparse_30851, __frontier_30637_use_dense_30836, _G_T_30648, _G_stored_30653, _G_stored_30737, _G_stored_30767, _G_stored_30797, _G_stored_30828, _frontier_30637, _frontier_alt_30661, _unvisited_alt_30677, _unvisited_in_dense_30680, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_a4032713d5d746f0bd77336af8827188(___frontier_30637_alt_30725_stored_30847, ___frontier_30637_alt_30725_stored_30848, ___frontier_30637_alt_30725_size_30849, ___frontier_30637_alt_30725_size_30850, __G_T_30648_stored_30656, __G_T_30648_stored_30753, __G_T_30648_stored_30783, __G_T_30648_stored_30813, __G_T_30648_stored_30844, __frontier_30637_alt_30725, _G_T_30648, _G_stored_30653, _G_stored_30737, _G_stored_30767, _G_stored_30797, _G_stored_30828, _frontier_30637, _frontier_alt_30661, _unvisited_alt_30677, _unvisited_in_dense_30680, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_30637_use_dense_30836, __frontier_30637_to_sparse_30851)
                        ___frontier_30637_alt_30725_size_30849 = glam_release!(___frontier_30637_alt_30725_size_30849, glam_args)
                        ___frontier_30637_alt_30725_size_30850 = glam_release!(___frontier_30637_alt_30725_size_30850, glam_args)
                        ___frontier_30637_alt_30725_stored_30847 = glam_release!(___frontier_30637_alt_30725_stored_30847, glam_args)
                        ___frontier_30637_alt_30725_stored_30848 = glam_release!(___frontier_30637_alt_30725_stored_30848, glam_args)
                        if __frontier_30637_to_sparse_30851[]
                            __frontier_30637_to_sparse_30851 = glam_release!(__frontier_30637_to_sparse_30851, glam_args)
                            _frontier_30637 = glam_release!(_frontier_30637, glam_args)
                            _frontier_30637 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_30637_alt_30725, 0), finch_size(__frontier_30637_alt_30725, 1), ))
                            (__G_T_30648_stored_30656, __G_T_30648_stored_30753, __G_T_30648_stored_30783, __G_T_30648_stored_30813, __G_T_30648_stored_30844, __frontier_30637_alt_30725, __frontier_30637_use_dense_30836, _G_T_30648, _G_stored_30653, _G_stored_30737, _G_stored_30767, _G_stored_30797, _G_stored_30828, _frontier_30637, _frontier_alt_30661, _unvisited_alt_30677, _unvisited_in_dense_30680, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_6bed718f9f994368b4315db028886e26(__frontier_30637_alt_30725, __G_T_30648_stored_30656, __G_T_30648_stored_30753, __G_T_30648_stored_30783, __G_T_30648_stored_30813, __G_T_30648_stored_30844, __frontier_30637_use_dense_30836, _G_T_30648, _G_stored_30653, _G_stored_30737, _G_stored_30767, _G_stored_30797, _G_stored_30828, _frontier_alt_30661, _unvisited_alt_30677, _unvisited_in_dense_30680, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_30637, finch_size(__frontier_30637_alt_30725, 0), finch_size(__frontier_30637_alt_30725, 1))
                        else
                            __frontier_30637_to_sparse_30851 = glam_release!(__frontier_30637_to_sparse_30851, glam_args)
                        end
                    else
                        _frontier_30637 = glam_release!(_frontier_30637, glam_args)
                        _frontier_30637 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(frontier, 0), finch_size(_G_T_30648, 0), ))
                        _short_circuit_37516 = Finch.ShortCircuitScalar{0.0, Float64}()
                        (__G_T_30648_stored_30656, __G_T_30648_stored_30753, __G_T_30648_stored_30783, __G_T_30648_stored_30813, __G_T_30648_stored_30844, __frontier_30637_alt_30725, __frontier_30637_use_dense_30836, _G_T_30648, _G_stored_30653, _G_stored_30737, _G_stored_30767, _G_stored_30797, _G_stored_30828, _frontier_30637, _frontier_alt_30661, _unvisited_alt_30677, _unvisited_in_dense_30680, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_6cef693d3fb4452080a0efec5a587f5d(frontier, _G_T_30648, _unvisited_alt_30677, __G_T_30648_stored_30656, __G_T_30648_stored_30753, __G_T_30648_stored_30783, __G_T_30648_stored_30813, __G_T_30648_stored_30844, __frontier_30637_alt_30725, __frontier_30637_use_dense_30836, _G_stored_30653, _G_stored_30737, _G_stored_30767, _G_stored_30797, _G_stored_30828, _frontier_alt_30661, _unvisited_in_dense_30680, G, H, W, bc_update, d, nS0, paths, unvisited, upd, _frontier_30637, _short_circuit_37516, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(_G_T_30648, 0))
                        _short_circuit_37516 = glam_release!(_short_circuit_37516, glam_args)
                    end
                    __frontier_30637_in_dense_30728 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_30648_stored_30656, __G_T_30648_stored_30753, __G_T_30648_stored_30783, __G_T_30648_stored_30813, __G_T_30648_stored_30844, __frontier_30637_alt_30725, __frontier_30637_in_dense_30728, _G_T_30648, _G_stored_30653, _G_stored_30737, _G_stored_30767, _G_stored_30797, _G_stored_30828, _frontier_30637, _frontier_alt_30661, _unvisited_alt_30677, _unvisited_in_dense_30680, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_9a4d84268eaf4034ad0664b56fc70833(__frontier_30637_use_dense_30836, __G_T_30648_stored_30656, __G_T_30648_stored_30753, __G_T_30648_stored_30783, __G_T_30648_stored_30813, __G_T_30648_stored_30844, __frontier_30637_alt_30725, _G_T_30648, _G_stored_30653, _G_stored_30737, _G_stored_30767, _G_stored_30797, _G_stored_30828, _frontier_30637, _frontier_alt_30661, _unvisited_alt_30677, _unvisited_in_dense_30680, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_30637_in_dense_30728)
                    __frontier_30637_use_dense_30836 = glam_release!(__frontier_30637_use_dense_30836, glam_args)
                end
            end
        end
        __frontier_alt_30661_size_30667 = glam_size(_frontier_alt_30661, 0)
        __frontier_alt_30661_size_30668 = glam_size(_frontier_alt_30661, 1)
        if __frontier_30637_in_dense_30728[]
            __frontier_30637_stored_30669 = glam_nnz(__frontier_30637_alt_30725, ___frontier_30637_alt_30725_nnz_count_30729, 0)
            __frontier_30637_stored_30670 = glam_nnz(__frontier_30637_alt_30725, ___frontier_30637_alt_30725_nnz_count_30729, 1)
            _frontier_est_30671 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _frontier_use_dense_30666 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__G_T_30648_stored_30656, __G_T_30648_stored_30753, __G_T_30648_stored_30783, __G_T_30648_stored_30813, __G_T_30648_stored_30844, __frontier_30637_alt_30725, __frontier_30637_in_dense_30728, _G_T_30648, _G_stored_30653, _G_stored_30737, _G_stored_30767, _G_stored_30797, _G_stored_30828, _frontier_30637, _frontier_alt_30661, _frontier_use_dense_30666, _unvisited_alt_30677, _unvisited_in_dense_30680, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_f81c133e1b9e4068bc9645f42e1a87d1(__frontier_30637_stored_30669, __frontier_30637_stored_30670, __frontier_alt_30661_size_30667, __frontier_alt_30661_size_30668, __G_T_30648_stored_30656, __G_T_30648_stored_30753, __G_T_30648_stored_30783, __G_T_30648_stored_30813, __G_T_30648_stored_30844, __frontier_30637_alt_30725, __frontier_30637_in_dense_30728, _G_T_30648, _G_stored_30653, _G_stored_30737, _G_stored_30767, _G_stored_30797, _G_stored_30828, _frontier_30637, _frontier_alt_30661, _unvisited_alt_30677, _unvisited_in_dense_30680, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_est_30671, _frontier_use_dense_30666)
            __frontier_30637_stored_30669 = glam_release!(__frontier_30637_stored_30669, glam_args)
            __frontier_30637_stored_30670 = glam_release!(__frontier_30637_stored_30670, glam_args)
            __frontier_alt_30661_size_30667 = glam_release!(__frontier_alt_30661_size_30667, glam_args)
            __frontier_alt_30661_size_30668 = glam_release!(__frontier_alt_30661_size_30668, glam_args)
            _frontier_est_30671 = glam_release!(_frontier_est_30671, glam_args)
            if _frontier_use_dense_30666[]
                __frontier_alt_30661_nnz_count_30665 = glam_release!(__frontier_alt_30661_nnz_count_30665, glam_args)
                _frontier_alt_30661 = glam_release!(_frontier_alt_30661, glam_args)
                _frontier_alt_30661 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__frontier_30637_alt_30725, 0), finch_size(__frontier_30637_alt_30725, 1), ))
                __frontier_alt_30661_nnz_count_30665 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__G_T_30648_stored_30656, __G_T_30648_stored_30753, __G_T_30648_stored_30783, __G_T_30648_stored_30813, __G_T_30648_stored_30844, __frontier_30637_alt_30725, __frontier_30637_in_dense_30728, _G_T_30648, _G_stored_30653, _G_stored_30737, _G_stored_30767, _G_stored_30797, _G_stored_30828, _frontier_30637, _frontier_alt_30661, _unvisited_alt_30677, _unvisited_in_dense_30680, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_alt_30661_nnz_count_30665, ) = kernel_d061b9fa985e4022b0b91ab3937eda62(__frontier_30637_alt_30725, __G_T_30648_stored_30656, __G_T_30648_stored_30753, __G_T_30648_stored_30783, __G_T_30648_stored_30813, __G_T_30648_stored_30844, __frontier_30637_in_dense_30728, _G_T_30648, _G_stored_30653, _G_stored_30737, _G_stored_30767, _G_stored_30797, _G_stored_30828, _frontier_30637, _unvisited_alt_30677, _unvisited_in_dense_30680, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_alt_30661, __frontier_alt_30661_nnz_count_30665, finch_size(__frontier_30637_alt_30725, 0), finch_size(__frontier_30637_alt_30725, 1))
                _frontier_use_dense_30666 = glam_release!(_frontier_use_dense_30666, glam_args)
                __frontier_alt_30661_stored_30672 = glam_nnz(_frontier_alt_30661, __frontier_alt_30661_nnz_count_30665, 0)
                __frontier_alt_30661_stored_30673 = glam_nnz(_frontier_alt_30661, __frontier_alt_30661_nnz_count_30665, 1)
                __frontier_alt_30661_size_30674 = glam_size(_frontier_alt_30661, 0)
                __frontier_alt_30661_size_30675 = glam_size(_frontier_alt_30661, 1)
                _frontier_use_dense_30666 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _frontier_to_sparse_30676 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_30648_stored_30656, __G_T_30648_stored_30753, __G_T_30648_stored_30783, __G_T_30648_stored_30813, __G_T_30648_stored_30844, __frontier_30637_alt_30725, __frontier_30637_in_dense_30728, _G_T_30648, _G_stored_30653, _G_stored_30737, _G_stored_30767, _G_stored_30797, _G_stored_30828, _frontier_30637, _frontier_alt_30661, _frontier_to_sparse_30676, _frontier_use_dense_30666, _unvisited_alt_30677, _unvisited_in_dense_30680, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_a922359bd5064955a5e6fc3a060f3c8d(__frontier_alt_30661_stored_30672, __frontier_alt_30661_stored_30673, __frontier_alt_30661_size_30674, __frontier_alt_30661_size_30675, __G_T_30648_stored_30656, __G_T_30648_stored_30753, __G_T_30648_stored_30783, __G_T_30648_stored_30813, __G_T_30648_stored_30844, __frontier_30637_alt_30725, __frontier_30637_in_dense_30728, _G_T_30648, _G_stored_30653, _G_stored_30737, _G_stored_30767, _G_stored_30797, _G_stored_30828, _frontier_30637, _frontier_alt_30661, _unvisited_alt_30677, _unvisited_in_dense_30680, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_use_dense_30666, _frontier_to_sparse_30676)
                __frontier_alt_30661_size_30674 = glam_release!(__frontier_alt_30661_size_30674, glam_args)
                __frontier_alt_30661_size_30675 = glam_release!(__frontier_alt_30661_size_30675, glam_args)
                __frontier_alt_30661_stored_30672 = glam_release!(__frontier_alt_30661_stored_30672, glam_args)
                __frontier_alt_30661_stored_30673 = glam_release!(__frontier_alt_30661_stored_30673, glam_args)
                if _frontier_to_sparse_30676[]
                    _frontier_to_sparse_30676 = glam_release!(_frontier_to_sparse_30676, glam_args)
                    frontier = glam_release!(frontier, glam_args)
                    frontier = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_30637_alt_30725, 0), finch_size(__frontier_30637_alt_30725, 1), ))
                    (__G_T_30648_stored_30656, __G_T_30648_stored_30753, __G_T_30648_stored_30783, __G_T_30648_stored_30813, __G_T_30648_stored_30844, __frontier_30637_alt_30725, __frontier_30637_in_dense_30728, _G_T_30648, _G_stored_30653, _G_stored_30737, _G_stored_30767, _G_stored_30797, _G_stored_30828, _frontier_30637, _frontier_alt_30661, _frontier_use_dense_30666, _unvisited_alt_30677, _unvisited_in_dense_30680, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_df8d7d23db0949d49735d7c1de0b609e(__frontier_30637_alt_30725, __G_T_30648_stored_30656, __G_T_30648_stored_30753, __G_T_30648_stored_30783, __G_T_30648_stored_30813, __G_T_30648_stored_30844, __frontier_30637_in_dense_30728, _G_T_30648, _G_stored_30653, _G_stored_30737, _G_stored_30767, _G_stored_30797, _G_stored_30828, _frontier_30637, _frontier_alt_30661, _frontier_use_dense_30666, _unvisited_alt_30677, _unvisited_in_dense_30680, G, H, W, bc_update, d, nS0, paths, unvisited, upd, frontier, finch_size(__frontier_30637_alt_30725, 0), finch_size(__frontier_30637_alt_30725, 1))
                else
                    _frontier_to_sparse_30676 = glam_release!(_frontier_to_sparse_30676, glam_args)
                end
            else
                frontier = glam_release!(frontier, glam_args)
                frontier = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_30637_alt_30725, 0), finch_size(__frontier_30637_alt_30725, 1), ))
                (__G_T_30648_stored_30656, __G_T_30648_stored_30753, __G_T_30648_stored_30783, __G_T_30648_stored_30813, __G_T_30648_stored_30844, __frontier_30637_alt_30725, __frontier_30637_in_dense_30728, _G_T_30648, _G_stored_30653, _G_stored_30737, _G_stored_30767, _G_stored_30797, _G_stored_30828, _frontier_30637, _frontier_alt_30661, _frontier_use_dense_30666, _unvisited_alt_30677, _unvisited_in_dense_30680, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_df8d7d23db0949d49735d7c1de0b609e(__frontier_30637_alt_30725, __G_T_30648_stored_30656, __G_T_30648_stored_30753, __G_T_30648_stored_30783, __G_T_30648_stored_30813, __G_T_30648_stored_30844, __frontier_30637_in_dense_30728, _G_T_30648, _G_stored_30653, _G_stored_30737, _G_stored_30767, _G_stored_30797, _G_stored_30828, _frontier_30637, _frontier_alt_30661, _frontier_use_dense_30666, _unvisited_alt_30677, _unvisited_in_dense_30680, G, H, W, bc_update, d, nS0, paths, unvisited, upd, frontier, finch_size(__frontier_30637_alt_30725, 0), finch_size(__frontier_30637_alt_30725, 1))
            end
        else
            __frontier_30637_stored_30669 = glam_dimension_size(_frontier_30637, 0)
            __frontier_30637_stored_30670 = glam_dimension_size(_frontier_30637, 1)
            _frontier_est_30671 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _frontier_use_dense_30666 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__G_T_30648_stored_30656, __G_T_30648_stored_30753, __G_T_30648_stored_30783, __G_T_30648_stored_30813, __G_T_30648_stored_30844, __frontier_30637_alt_30725, __frontier_30637_in_dense_30728, _G_T_30648, _G_stored_30653, _G_stored_30737, _G_stored_30767, _G_stored_30797, _G_stored_30828, _frontier_30637, _frontier_alt_30661, _frontier_use_dense_30666, _unvisited_alt_30677, _unvisited_in_dense_30680, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_f81c133e1b9e4068bc9645f42e1a87d1(__frontier_30637_stored_30669, __frontier_30637_stored_30670, __frontier_alt_30661_size_30667, __frontier_alt_30661_size_30668, __G_T_30648_stored_30656, __G_T_30648_stored_30753, __G_T_30648_stored_30783, __G_T_30648_stored_30813, __G_T_30648_stored_30844, __frontier_30637_alt_30725, __frontier_30637_in_dense_30728, _G_T_30648, _G_stored_30653, _G_stored_30737, _G_stored_30767, _G_stored_30797, _G_stored_30828, _frontier_30637, _frontier_alt_30661, _unvisited_alt_30677, _unvisited_in_dense_30680, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_est_30671, _frontier_use_dense_30666)
            __frontier_30637_stored_30669 = glam_release!(__frontier_30637_stored_30669, glam_args)
            __frontier_30637_stored_30670 = glam_release!(__frontier_30637_stored_30670, glam_args)
            __frontier_alt_30661_size_30667 = glam_release!(__frontier_alt_30661_size_30667, glam_args)
            __frontier_alt_30661_size_30668 = glam_release!(__frontier_alt_30661_size_30668, glam_args)
            _frontier_est_30671 = glam_release!(_frontier_est_30671, glam_args)
            if _frontier_use_dense_30666[]
                __frontier_alt_30661_nnz_count_30665 = glam_release!(__frontier_alt_30661_nnz_count_30665, glam_args)
                _frontier_alt_30661 = glam_release!(_frontier_alt_30661, glam_args)
                _frontier_alt_30661 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_frontier_30637, 0), finch_size(_frontier_30637, 1), ))
                __frontier_alt_30661_nnz_count_30665 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__G_T_30648_stored_30656, __G_T_30648_stored_30753, __G_T_30648_stored_30783, __G_T_30648_stored_30813, __G_T_30648_stored_30844, __frontier_30637_alt_30725, __frontier_30637_in_dense_30728, _G_T_30648, _G_stored_30653, _G_stored_30737, _G_stored_30767, _G_stored_30797, _G_stored_30828, _frontier_30637, _frontier_alt_30661, _unvisited_alt_30677, _unvisited_in_dense_30680, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_alt_30661_nnz_count_30665, ) = kernel_89265350856c44f1bc3a30fe24d21e03(_frontier_30637, __G_T_30648_stored_30656, __G_T_30648_stored_30753, __G_T_30648_stored_30783, __G_T_30648_stored_30813, __G_T_30648_stored_30844, __frontier_30637_alt_30725, __frontier_30637_in_dense_30728, _G_T_30648, _G_stored_30653, _G_stored_30737, _G_stored_30767, _G_stored_30797, _G_stored_30828, _unvisited_alt_30677, _unvisited_in_dense_30680, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_alt_30661, __frontier_alt_30661_nnz_count_30665, finch_size(_frontier_30637, 0), finch_size(_frontier_30637, 1))
                _frontier_use_dense_30666 = glam_release!(_frontier_use_dense_30666, glam_args)
                __frontier_alt_30661_stored_30672 = glam_nnz(_frontier_alt_30661, __frontier_alt_30661_nnz_count_30665, 0)
                __frontier_alt_30661_stored_30673 = glam_nnz(_frontier_alt_30661, __frontier_alt_30661_nnz_count_30665, 1)
                __frontier_alt_30661_size_30674 = glam_size(_frontier_alt_30661, 0)
                __frontier_alt_30661_size_30675 = glam_size(_frontier_alt_30661, 1)
                _frontier_use_dense_30666 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _frontier_to_sparse_30676 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_30648_stored_30656, __G_T_30648_stored_30753, __G_T_30648_stored_30783, __G_T_30648_stored_30813, __G_T_30648_stored_30844, __frontier_30637_alt_30725, __frontier_30637_in_dense_30728, _G_T_30648, _G_stored_30653, _G_stored_30737, _G_stored_30767, _G_stored_30797, _G_stored_30828, _frontier_30637, _frontier_alt_30661, _frontier_to_sparse_30676, _frontier_use_dense_30666, _unvisited_alt_30677, _unvisited_in_dense_30680, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_a922359bd5064955a5e6fc3a060f3c8d(__frontier_alt_30661_stored_30672, __frontier_alt_30661_stored_30673, __frontier_alt_30661_size_30674, __frontier_alt_30661_size_30675, __G_T_30648_stored_30656, __G_T_30648_stored_30753, __G_T_30648_stored_30783, __G_T_30648_stored_30813, __G_T_30648_stored_30844, __frontier_30637_alt_30725, __frontier_30637_in_dense_30728, _G_T_30648, _G_stored_30653, _G_stored_30737, _G_stored_30767, _G_stored_30797, _G_stored_30828, _frontier_30637, _frontier_alt_30661, _unvisited_alt_30677, _unvisited_in_dense_30680, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_use_dense_30666, _frontier_to_sparse_30676)
                __frontier_alt_30661_size_30674 = glam_release!(__frontier_alt_30661_size_30674, glam_args)
                __frontier_alt_30661_size_30675 = glam_release!(__frontier_alt_30661_size_30675, glam_args)
                __frontier_alt_30661_stored_30672 = glam_release!(__frontier_alt_30661_stored_30672, glam_args)
                __frontier_alt_30661_stored_30673 = glam_release!(__frontier_alt_30661_stored_30673, glam_args)
                if _frontier_to_sparse_30676[]
                    _frontier_to_sparse_30676 = glam_release!(_frontier_to_sparse_30676, glam_args)
                    frontier = glam_release!(frontier, glam_args)
                    frontier = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_frontier_alt_30661, 0), finch_size(_frontier_alt_30661, 1), ))
                    (__G_T_30648_stored_30656, __G_T_30648_stored_30753, __G_T_30648_stored_30783, __G_T_30648_stored_30813, __G_T_30648_stored_30844, __frontier_30637_alt_30725, __frontier_30637_in_dense_30728, _G_T_30648, _G_stored_30653, _G_stored_30737, _G_stored_30767, _G_stored_30797, _G_stored_30828, _frontier_30637, _frontier_alt_30661, _frontier_use_dense_30666, _unvisited_alt_30677, _unvisited_in_dense_30680, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_1ae825c5bdaa4449a9475ef2aa59838b(_frontier_alt_30661, __G_T_30648_stored_30656, __G_T_30648_stored_30753, __G_T_30648_stored_30783, __G_T_30648_stored_30813, __G_T_30648_stored_30844, __frontier_30637_alt_30725, __frontier_30637_in_dense_30728, _G_T_30648, _G_stored_30653, _G_stored_30737, _G_stored_30767, _G_stored_30797, _G_stored_30828, _frontier_30637, _frontier_use_dense_30666, _unvisited_alt_30677, _unvisited_in_dense_30680, G, H, W, bc_update, d, nS0, paths, unvisited, upd, frontier, finch_size(_frontier_alt_30661, 0), finch_size(_frontier_alt_30661, 1))
                else
                    _frontier_to_sparse_30676 = glam_release!(_frontier_to_sparse_30676, glam_args)
                end
            else
                frontier = glam_release!(frontier, glam_args)
                frontier = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_frontier_30637, 0), finch_size(_frontier_30637, 1), ))
                (__G_T_30648_stored_30656, __G_T_30648_stored_30753, __G_T_30648_stored_30783, __G_T_30648_stored_30813, __G_T_30648_stored_30844, __frontier_30637_alt_30725, __frontier_30637_in_dense_30728, _G_T_30648, _G_stored_30653, _G_stored_30737, _G_stored_30767, _G_stored_30797, _G_stored_30828, _frontier_30637, _frontier_alt_30661, _frontier_use_dense_30666, _unvisited_alt_30677, _unvisited_in_dense_30680, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_ec69446649a042ceb30097a6f85cc704(_frontier_30637, __G_T_30648_stored_30656, __G_T_30648_stored_30753, __G_T_30648_stored_30783, __G_T_30648_stored_30813, __G_T_30648_stored_30844, __frontier_30637_alt_30725, __frontier_30637_in_dense_30728, _G_T_30648, _G_stored_30653, _G_stored_30737, _G_stored_30767, _G_stored_30797, _G_stored_30828, _frontier_alt_30661, _frontier_use_dense_30666, _unvisited_alt_30677, _unvisited_in_dense_30680, G, H, W, bc_update, d, nS0, paths, unvisited, upd, frontier, finch_size(_frontier_30637, 0), finch_size(_frontier_30637, 1))
            end
        end
        _frontier_in_dense_30664 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (__G_T_30648_stored_30656, __G_T_30648_stored_30753, __G_T_30648_stored_30783, __G_T_30648_stored_30813, __G_T_30648_stored_30844, __frontier_30637_alt_30725, __frontier_30637_in_dense_30728, _G_T_30648, _G_stored_30653, _G_stored_30737, _G_stored_30767, _G_stored_30797, _G_stored_30828, _frontier_30637, _frontier_alt_30661, _frontier_in_dense_30664, _frontier_use_dense_30666, _unvisited_alt_30677, _unvisited_in_dense_30680, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_2140d20036c44e16a817d924b9437f53(_frontier_use_dense_30666, __G_T_30648_stored_30656, __G_T_30648_stored_30753, __G_T_30648_stored_30783, __G_T_30648_stored_30813, __G_T_30648_stored_30844, __frontier_30637_alt_30725, __frontier_30637_in_dense_30728, _G_T_30648, _G_stored_30653, _G_stored_30737, _G_stored_30767, _G_stored_30797, _G_stored_30828, _frontier_30637, _frontier_alt_30661, _unvisited_alt_30677, _unvisited_in_dense_30680, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_in_dense_30664)
        if _frontier_use_dense_30666[]
            _frontier_use_dense_30666 = glam_release!(_frontier_use_dense_30666, glam_args)
            nonempty = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__G_T_30648_stored_30656, __G_T_30648_stored_30753, __G_T_30648_stored_30783, __G_T_30648_stored_30813, __G_T_30648_stored_30844, __frontier_30637_alt_30725, __frontier_30637_in_dense_30728, _G_T_30648, _G_stored_30653, _G_stored_30737, _G_stored_30767, _G_stored_30797, _G_stored_30828, _frontier_30637, _frontier_alt_30661, _frontier_in_dense_30664, _unvisited_alt_30677, _unvisited_in_dense_30680, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, ) = kernel_43e5d043d13741d78d761a84c0ebfc1a(_frontier_alt_30661, __G_T_30648_stored_30656, __G_T_30648_stored_30753, __G_T_30648_stored_30783, __G_T_30648_stored_30813, __G_T_30648_stored_30844, __frontier_30637_alt_30725, __frontier_30637_in_dense_30728, _G_T_30648, _G_stored_30653, _G_stored_30737, _G_stored_30767, _G_stored_30797, _G_stored_30828, _frontier_30637, _frontier_in_dense_30664, _unvisited_alt_30677, _unvisited_in_dense_30680, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, nonempty, finch_size(_frontier_alt_30661, 0), finch_size(_frontier_alt_30661, 1))
        else
            _frontier_use_dense_30666 = glam_release!(_frontier_use_dense_30666, glam_args)
            nonempty = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__G_T_30648_stored_30656, __G_T_30648_stored_30753, __G_T_30648_stored_30783, __G_T_30648_stored_30813, __G_T_30648_stored_30844, __frontier_30637_alt_30725, __frontier_30637_in_dense_30728, _G_T_30648, _G_stored_30653, _G_stored_30737, _G_stored_30767, _G_stored_30797, _G_stored_30828, _frontier_30637, _frontier_alt_30661, _frontier_in_dense_30664, _unvisited_alt_30677, _unvisited_in_dense_30680, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, ) = kernel_ebba3420fab94888a1b9a1d298d45211(frontier, __G_T_30648_stored_30656, __G_T_30648_stored_30753, __G_T_30648_stored_30783, __G_T_30648_stored_30813, __G_T_30648_stored_30844, __frontier_30637_alt_30725, __frontier_30637_in_dense_30728, _G_T_30648, _G_stored_30653, _G_stored_30737, _G_stored_30767, _G_stored_30797, _G_stored_30828, _frontier_30637, _frontier_alt_30661, _frontier_in_dense_30664, _unvisited_alt_30677, _unvisited_in_dense_30680, G, H, W, bc_update, d, nS0, paths, unvisited, upd, nonempty, finch_size(frontier, 0), finch_size(frontier, 1))
        end
    end
    nonempty = glam_release!(nonempty, glam_args)
    ___frontier_30637_alt_30725_nnz_count_30729 = glam_release!(___frontier_30637_alt_30725_nnz_count_30729, glam_args)
    __G_T_30648_stored_30656 = glam_release!(__G_T_30648_stored_30656, glam_args)
    __G_T_30648_stored_30753 = glam_release!(__G_T_30648_stored_30753, glam_args)
    __G_T_30648_stored_30783 = glam_release!(__G_T_30648_stored_30783, glam_args)
    __G_T_30648_stored_30813 = glam_release!(__G_T_30648_stored_30813, glam_args)
    __G_T_30648_stored_30844 = glam_release!(__G_T_30648_stored_30844, glam_args)
    __frontier_30637_alt_30725 = glam_release!(__frontier_30637_alt_30725, glam_args)
    __frontier_alt_30661_nnz_count_30665 = glam_release!(__frontier_alt_30661_nnz_count_30665, glam_args)
    _G_T_30648 = glam_release!(_G_T_30648, glam_args)
    _G_stored_30653 = glam_release!(_G_stored_30653, glam_args)
    _G_stored_30737 = glam_release!(_G_stored_30737, glam_args)
    _G_stored_30767 = glam_release!(_G_stored_30767, glam_args)
    _G_stored_30797 = glam_release!(_G_stored_30797, glam_args)
    _G_stored_30828 = glam_release!(_G_stored_30828, glam_args)
    _frontier_30637 = glam_release!(_frontier_30637, glam_args)
    _frontier_alt_30661 = glam_release!(_frontier_alt_30661, glam_args)
    _unvisited_alt_30677 = glam_release!(_unvisited_alt_30677, glam_args)
    _unvisited_nnz_count_30681 = glam_release!(_unvisited_nnz_count_30681, glam_args)
    frontier = glam_release!(frontier, glam_args)
    unvisited = glam_release!(unvisited, glam_args)
    if _frontier_in_dense_30664[]
        _frontier_in_dense_30664 = glam_release!(_frontier_in_dense_30664, glam_args)
    else
        _frontier_in_dense_30664 = glam_release!(_frontier_in_dense_30664, glam_args)
    end
    _unvisited_in_alt_30724 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (__frontier_30637_in_dense_30728, _unvisited_in_alt_30724, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_d2955e5e4a934888b252d05596746e16(_unvisited_in_dense_30680, __frontier_30637_in_dense_30728, G, H, W, bc_update, d, nS0, paths, upd, _unvisited_in_alt_30724)
    _unvisited_in_dense_30680 = glam_release!(_unvisited_in_dense_30680, glam_args)
    if _unvisited_in_alt_30724[]
        _unvisited_in_alt_30724 = glam_release!(_unvisited_in_alt_30724, glam_args)
    else
        _unvisited_in_alt_30724 = glam_release!(_unvisited_in_alt_30724, glam_args)
    end
    if __frontier_30637_in_dense_30728[]
        __frontier_30637_in_dense_30728 = glam_release!(__frontier_30637_in_dense_30728, glam_args)
    else
        __frontier_30637_in_dense_30728 = glam_release!(__frontier_30637_in_dense_30728, glam_args)
    end
    _condition_30645 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (_condition_30645, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_99b208abf5414340a89f7d85e4311917(bc_update, d, G, H, W, nS0, paths, upd, _condition_30645, finch_size(bc_update, 0), finch_size(bc_update, 1))
    _init_arg_30853 = glam_size(W, 0)
    _init_arg_30854 = glam_size(W, 1)
    _W_alt_30852 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(_init_arg_30853[]) * Int(_init_arg_30854[]))), Int(_init_arg_30854[])), Int(_init_arg_30853[])))
    _init_arg_30853 = glam_release!(_init_arg_30853, glam_args)
    _init_arg_30854 = glam_release!(_init_arg_30854, glam_args)
    __W_alt_30852_nnz_count_30856 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
    __W_alt_30852_nnz_count_30856 = glam_release!(__W_alt_30852_nnz_count_30856, glam_args)
    _W_in_dense_30855 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (_W_alt_30852, _W_in_dense_30855, _condition_30645, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_c65cf526e73148a1a1673dbd058a4069(_W_alt_30852, _condition_30645, G, H, W, bc_update, d, nS0, paths, upd, _W_in_dense_30855)
    _init_arg_30869 = glam_size(upd, 0)
    _init_arg_30870 = glam_size(upd, 1)
    _upd_alt_30868 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(_init_arg_30869[]) * Int(_init_arg_30870[]))), Int(_init_arg_30870[])), Int(_init_arg_30869[])))
    _init_arg_30869 = glam_release!(_init_arg_30869, glam_args)
    _init_arg_30870 = glam_release!(_init_arg_30870, glam_args)
    __upd_alt_30868_nnz_count_30872 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
    __upd_alt_30868_nnz_count_30872 = glam_release!(__upd_alt_30868_nnz_count_30872, glam_args)
    _upd_in_dense_30871 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (_W_alt_30852, _W_in_dense_30855, _condition_30645, _upd_alt_30868, _upd_in_dense_30871, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_b5a3bda5432a4554a236b5f6d335f050(_W_alt_30852, _W_in_dense_30855, _condition_30645, _upd_alt_30868, G, H, W, bc_update, d, nS0, paths, upd, _upd_in_dense_30871)
    while _condition_30645[]
        _condition_30645 = glam_release!(_condition_30645, glam_args)
        _H_size_30632 = glam_size(H, 1)
        _W_in_dense_30855 = glam_release!(_W_in_dense_30855, glam_args)
        _upd_in_dense_30871 = glam_release!(_upd_in_dense_30871, glam_args)
        _H_size_30633 = glam_size(H, 2)
        _H_slice_30631 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, fill(Bool(false), 0)), Int(_H_size_30633[]), Finch.PlusOneVector(zeros(Int64, Int(_H_size_30632[]) + 1)), Finch.PlusOneVector(Int64[])), Int(_H_size_30632[])))
        _init_arg_30646 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        (_H_size_30632, _H_size_30633, _H_slice_30631, _W_alt_30852, _upd_alt_30868, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_24fcc7072b914a698a5199c1f533d88f(d, _H_slice_30631, H, _H_size_30632, _H_size_30633, _W_alt_30852, _upd_alt_30868, G, W, bc_update, nS0, paths, upd, _init_arg_30646, finch_size(H, 1), finch_size(H, 2))
        _init_arg_30646 = glam_release!(_init_arg_30646, glam_args)
        __W_alt_30852_size_30858 = glam_size(_W_alt_30852, 0)
        __W_alt_30852_size_30859 = glam_size(_W_alt_30852, 1)
        __H_slice_30631_stored_30860 = glam_dimension_size(_H_slice_30631, 0)
        __H_slice_30631_stored_30861 = glam_dimension_size(_H_slice_30631, 1)
        _W_est_30862 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        _W_use_dense_30857 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (_H_size_30632, _H_size_30633, _H_slice_30631, _W_alt_30852, _W_use_dense_30857, _upd_alt_30868, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_0160bf0d690f49f6b4a364eecb8f8656(__H_slice_30631_stored_30860, __H_slice_30631_stored_30861, __W_alt_30852_size_30858, __W_alt_30852_size_30859, _H_size_30632, _H_size_30633, _H_slice_30631, _W_alt_30852, _upd_alt_30868, G, H, W, bc_update, d, nS0, paths, upd, _W_est_30862, _W_use_dense_30857)
        __H_slice_30631_stored_30860 = glam_release!(__H_slice_30631_stored_30860, glam_args)
        __H_slice_30631_stored_30861 = glam_release!(__H_slice_30631_stored_30861, glam_args)
        __W_alt_30852_size_30858 = glam_release!(__W_alt_30852_size_30858, glam_args)
        __W_alt_30852_size_30859 = glam_release!(__W_alt_30852_size_30859, glam_args)
        _W_est_30862 = glam_release!(_W_est_30862, glam_args)
        if _W_use_dense_30857[]
            _W_alt_30852 = glam_release!(_W_alt_30852, glam_args)
            _W_alt_30852 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_H_slice_30631, 0), finch_size(_H_slice_30631, 1), ))
            __W_alt_30852_nnz_count_30856 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (_H_size_30632, _H_size_30633, _W_alt_30852, _upd_alt_30868, G, H, W, bc_update, d, nS0, paths, upd, __W_alt_30852_nnz_count_30856, ) = kernel_c35450a1afd54ddd9865919af3476d4a(_H_slice_30631, bc_update, paths, _H_size_30632, _H_size_30633, _upd_alt_30868, G, H, W, d, nS0, upd, _W_alt_30852, __W_alt_30852_nnz_count_30856, finch_size(_H_slice_30631, 0), finch_size(_H_slice_30631, 1))
            _H_slice_30631 = glam_release!(_H_slice_30631, glam_args)
            _W_use_dense_30857 = glam_release!(_W_use_dense_30857, glam_args)
            __W_alt_30852_stored_30863 = glam_nnz(_W_alt_30852, __W_alt_30852_nnz_count_30856, 0)
            __W_alt_30852_stored_30864 = glam_nnz(_W_alt_30852, __W_alt_30852_nnz_count_30856, 1)
            __W_alt_30852_nnz_count_30856 = glam_release!(__W_alt_30852_nnz_count_30856, glam_args)
            __W_alt_30852_size_30865 = glam_size(_W_alt_30852, 0)
            __W_alt_30852_size_30866 = glam_size(_W_alt_30852, 1)
            _W_use_dense_30857 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            _W_to_sparse_30867 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_H_size_30632, _H_size_30633, _W_alt_30852, _W_to_sparse_30867, _W_use_dense_30857, _upd_alt_30868, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_46a8c20f996e4c9dad0436e14408b40e(__W_alt_30852_stored_30863, __W_alt_30852_stored_30864, __W_alt_30852_size_30865, __W_alt_30852_size_30866, _H_size_30632, _H_size_30633, _W_alt_30852, _upd_alt_30868, G, H, W, bc_update, d, nS0, paths, upd, _W_use_dense_30857, _W_to_sparse_30867)
            __W_alt_30852_size_30865 = glam_release!(__W_alt_30852_size_30865, glam_args)
            __W_alt_30852_size_30866 = glam_release!(__W_alt_30852_size_30866, glam_args)
            __W_alt_30852_stored_30863 = glam_release!(__W_alt_30852_stored_30863, glam_args)
            __W_alt_30852_stored_30864 = glam_release!(__W_alt_30852_stored_30864, glam_args)
            if _W_to_sparse_30867[]
                _W_to_sparse_30867 = glam_release!(_W_to_sparse_30867, glam_args)
                W = glam_release!(W, glam_args)
                W = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_W_alt_30852, 0), finch_size(_W_alt_30852, 1), ))
                (_H_size_30632, _H_size_30633, _W_alt_30852, _W_use_dense_30857, _upd_alt_30868, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_84b734e09b824f9e98e997c8dbfe23a5(_W_alt_30852, _H_size_30632, _H_size_30633, _W_use_dense_30857, _upd_alt_30868, G, H, bc_update, d, nS0, paths, upd, W, finch_size(_W_alt_30852, 0), finch_size(_W_alt_30852, 1))
            else
                _W_to_sparse_30867 = glam_release!(_W_to_sparse_30867, glam_args)
            end
        else
            W = glam_release!(W, glam_args)
            W = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_H_slice_30631, 0), finch_size(_H_slice_30631, 1), ))
            (_H_size_30632, _H_size_30633, _W_alt_30852, _W_use_dense_30857, _upd_alt_30868, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_ded9977da00e4bd98182e5f948c86d05(_H_slice_30631, bc_update, paths, _H_size_30632, _H_size_30633, _W_alt_30852, _W_use_dense_30857, _upd_alt_30868, G, H, d, nS0, upd, W, finch_size(_H_slice_30631, 0), finch_size(_H_slice_30631, 1))
            _H_slice_30631 = glam_release!(_H_slice_30631, glam_args)
        end
        _W_in_dense_30855 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (_H_size_30632, _H_size_30633, _W_alt_30852, _W_in_dense_30855, _W_use_dense_30857, _upd_alt_30868, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_b0d16769aab94e55b0daa28d31f9a751(_W_use_dense_30857, _H_size_30632, _H_size_30633, _W_alt_30852, _upd_alt_30868, G, H, W, bc_update, d, nS0, paths, upd, _W_in_dense_30855)
        _H_slice_30634 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, fill(Bool(false), 0)), Int(_H_size_30633[]), Finch.PlusOneVector(zeros(Int64, Int(_H_size_30632[]) + 1)), Finch.PlusOneVector(Int64[])), Int(_H_size_30632[])))
        _H_size_30632 = glam_release!(_H_size_30632, glam_args)
        _H_size_30633 = glam_release!(_H_size_30633, glam_args)
        _init_arg_30647 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        (_H_slice_30634, _W_alt_30852, _W_in_dense_30855, _W_use_dense_30857, _upd_alt_30868, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_3ab2a2cc2c4f444b95324ec522c5a5bf(d, _H_slice_30634, H, _W_alt_30852, _W_in_dense_30855, _W_use_dense_30857, _upd_alt_30868, G, W, bc_update, nS0, paths, upd, _init_arg_30647, finch_size(H, 1), finch_size(H, 2))
        _init_arg_30647 = glam_release!(_init_arg_30647, glam_args)
        if _W_use_dense_30857[]
            _W_use_dense_30857 = glam_release!(_W_use_dense_30857, glam_args)
            __upd_alt_30868_size_30874 = glam_size(_upd_alt_30868, 0)
            __upd_alt_30868_size_30875 = glam_size(_upd_alt_30868, 1)
            __H_slice_30634_stored_30876 = glam_dimension_size(_H_slice_30634, 0)
            __H_slice_30634_stored_30877 = glam_dimension_size(_H_slice_30634, 1)
            _upd_est_30878 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _upd_use_dense_30873 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_H_slice_30634, _W_alt_30852, _W_in_dense_30855, _upd_alt_30868, _upd_use_dense_30873, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_a732e0068d504d19b28880edb347d716(__H_slice_30634_stored_30876, __H_slice_30634_stored_30877, __upd_alt_30868_size_30874, __upd_alt_30868_size_30875, _H_slice_30634, _W_alt_30852, _W_in_dense_30855, _upd_alt_30868, G, H, W, bc_update, d, nS0, paths, upd, _upd_est_30878, _upd_use_dense_30873)
            __H_slice_30634_stored_30876 = glam_release!(__H_slice_30634_stored_30876, glam_args)
            __H_slice_30634_stored_30877 = glam_release!(__H_slice_30634_stored_30877, glam_args)
            __upd_alt_30868_size_30874 = glam_release!(__upd_alt_30868_size_30874, glam_args)
            __upd_alt_30868_size_30875 = glam_release!(__upd_alt_30868_size_30875, glam_args)
            _upd_est_30878 = glam_release!(_upd_est_30878, glam_args)
            if _upd_use_dense_30873[]
                _upd_alt_30868 = glam_release!(_upd_alt_30868, glam_args)
                _upd_alt_30868 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_H_slice_30634, 0), finch_size(_H_slice_30634, 1), ))
                __upd_alt_30868_nnz_count_30872 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (_W_alt_30852, _W_in_dense_30855, _upd_alt_30868, G, H, W, bc_update, d, nS0, paths, upd, __upd_alt_30868_nnz_count_30872, ) = kernel_cb514b019e954d2789a7d04afbbbc71d(_H_slice_30634, G, _W_alt_30852, _W_in_dense_30855, H, W, bc_update, d, nS0, paths, upd, _upd_alt_30868, __upd_alt_30868_nnz_count_30872, finch_size(_H_slice_30634, 0), finch_size(_H_slice_30634, 1), finch_size(G, 1))
                _H_slice_30634 = glam_release!(_H_slice_30634, glam_args)
                _upd_use_dense_30873 = glam_release!(_upd_use_dense_30873, glam_args)
                __upd_alt_30868_stored_30879 = glam_nnz(_upd_alt_30868, __upd_alt_30868_nnz_count_30872, 0)
                __upd_alt_30868_stored_30880 = glam_nnz(_upd_alt_30868, __upd_alt_30868_nnz_count_30872, 1)
                __upd_alt_30868_nnz_count_30872 = glam_release!(__upd_alt_30868_nnz_count_30872, glam_args)
                __upd_alt_30868_size_30881 = glam_size(_upd_alt_30868, 0)
                __upd_alt_30868_size_30882 = glam_size(_upd_alt_30868, 1)
                _upd_use_dense_30873 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _upd_to_sparse_30883 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_W_alt_30852, _W_in_dense_30855, _upd_alt_30868, _upd_to_sparse_30883, _upd_use_dense_30873, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_3bed564bd0c94f6d9b179417044cf332(__upd_alt_30868_stored_30879, __upd_alt_30868_stored_30880, __upd_alt_30868_size_30881, __upd_alt_30868_size_30882, _W_alt_30852, _W_in_dense_30855, _upd_alt_30868, G, H, W, bc_update, d, nS0, paths, upd, _upd_use_dense_30873, _upd_to_sparse_30883)
                __upd_alt_30868_size_30881 = glam_release!(__upd_alt_30868_size_30881, glam_args)
                __upd_alt_30868_size_30882 = glam_release!(__upd_alt_30868_size_30882, glam_args)
                __upd_alt_30868_stored_30879 = glam_release!(__upd_alt_30868_stored_30879, glam_args)
                __upd_alt_30868_stored_30880 = glam_release!(__upd_alt_30868_stored_30880, glam_args)
                if _upd_to_sparse_30883[]
                    _upd_to_sparse_30883 = glam_release!(_upd_to_sparse_30883, glam_args)
                    upd = glam_release!(upd, glam_args)
                    upd = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_upd_alt_30868, 0), finch_size(_upd_alt_30868, 1), ))
                    (_W_alt_30852, _W_in_dense_30855, _upd_alt_30868, _upd_use_dense_30873, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_a50f680c50d4428d9a5b33551572eb1e(_upd_alt_30868, _W_alt_30852, _W_in_dense_30855, _upd_use_dense_30873, G, H, W, bc_update, d, nS0, paths, upd, finch_size(_upd_alt_30868, 0), finch_size(_upd_alt_30868, 1))
                else
                    _upd_to_sparse_30883 = glam_release!(_upd_to_sparse_30883, glam_args)
                end
            else
                upd = glam_release!(upd, glam_args)
                upd = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_H_slice_30634, 0), finch_size(_H_slice_30634, 1), ))
                (_W_alt_30852, _W_in_dense_30855, _upd_alt_30868, _upd_use_dense_30873, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_0e57837860be4aef9024dbae29de27ac(_H_slice_30634, G, _W_alt_30852, _W_in_dense_30855, _upd_alt_30868, _upd_use_dense_30873, H, W, bc_update, d, nS0, paths, upd, finch_size(_H_slice_30634, 0), finch_size(_H_slice_30634, 1), finch_size(G, 1))
                _H_slice_30634 = glam_release!(_H_slice_30634, glam_args)
            end
            _upd_in_dense_30871 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_W_alt_30852, _W_in_dense_30855, _upd_alt_30868, _upd_in_dense_30871, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_1af574a0945f46758397369f80eaba99(_upd_use_dense_30873, _W_alt_30852, _W_in_dense_30855, _upd_alt_30868, G, H, W, bc_update, d, nS0, paths, upd, _upd_in_dense_30871)
            _upd_use_dense_30873 = glam_release!(_upd_use_dense_30873, glam_args)
        else
            _W_use_dense_30857 = glam_release!(_W_use_dense_30857, glam_args)
            __upd_alt_30868_size_30885 = glam_size(_upd_alt_30868, 0)
            __upd_alt_30868_size_30886 = glam_size(_upd_alt_30868, 1)
            __H_slice_30634_stored_30887 = glam_dimension_size(_H_slice_30634, 0)
            __H_slice_30634_stored_30888 = glam_dimension_size(_H_slice_30634, 1)
            _upd_est_30889 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _upd_use_dense_30884 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_H_slice_30634, _W_alt_30852, _W_in_dense_30855, _upd_alt_30868, _upd_use_dense_30884, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_a732e0068d504d19b28880edb347d716(__H_slice_30634_stored_30887, __H_slice_30634_stored_30888, __upd_alt_30868_size_30885, __upd_alt_30868_size_30886, _H_slice_30634, _W_alt_30852, _W_in_dense_30855, _upd_alt_30868, G, H, W, bc_update, d, nS0, paths, upd, _upd_est_30889, _upd_use_dense_30884)
            __H_slice_30634_stored_30887 = glam_release!(__H_slice_30634_stored_30887, glam_args)
            __H_slice_30634_stored_30888 = glam_release!(__H_slice_30634_stored_30888, glam_args)
            __upd_alt_30868_size_30885 = glam_release!(__upd_alt_30868_size_30885, glam_args)
            __upd_alt_30868_size_30886 = glam_release!(__upd_alt_30868_size_30886, glam_args)
            _upd_est_30889 = glam_release!(_upd_est_30889, glam_args)
            if _upd_use_dense_30884[]
                _upd_alt_30868 = glam_release!(_upd_alt_30868, glam_args)
                _upd_alt_30868 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_H_slice_30634, 0), finch_size(_H_slice_30634, 1), ))
                __upd_alt_30868_nnz_count_30872 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (_W_alt_30852, _W_in_dense_30855, _upd_alt_30868, G, H, W, bc_update, d, nS0, paths, upd, __upd_alt_30868_nnz_count_30872, ) = kernel_1a5861c2f9124dee9736c6b61ec4bbaa(_H_slice_30634, G, W, _W_alt_30852, _W_in_dense_30855, H, bc_update, d, nS0, paths, upd, _upd_alt_30868, __upd_alt_30868_nnz_count_30872, finch_size(_H_slice_30634, 0), finch_size(_H_slice_30634, 1), finch_size(G, 1))
                _H_slice_30634 = glam_release!(_H_slice_30634, glam_args)
                _upd_use_dense_30884 = glam_release!(_upd_use_dense_30884, glam_args)
                __upd_alt_30868_stored_30890 = glam_nnz(_upd_alt_30868, __upd_alt_30868_nnz_count_30872, 0)
                __upd_alt_30868_stored_30891 = glam_nnz(_upd_alt_30868, __upd_alt_30868_nnz_count_30872, 1)
                __upd_alt_30868_nnz_count_30872 = glam_release!(__upd_alt_30868_nnz_count_30872, glam_args)
                __upd_alt_30868_size_30892 = glam_size(_upd_alt_30868, 0)
                __upd_alt_30868_size_30893 = glam_size(_upd_alt_30868, 1)
                _upd_use_dense_30884 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _upd_to_sparse_30894 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_W_alt_30852, _W_in_dense_30855, _upd_alt_30868, _upd_to_sparse_30894, _upd_use_dense_30884, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_3bed564bd0c94f6d9b179417044cf332(__upd_alt_30868_stored_30890, __upd_alt_30868_stored_30891, __upd_alt_30868_size_30892, __upd_alt_30868_size_30893, _W_alt_30852, _W_in_dense_30855, _upd_alt_30868, G, H, W, bc_update, d, nS0, paths, upd, _upd_use_dense_30884, _upd_to_sparse_30894)
                __upd_alt_30868_size_30892 = glam_release!(__upd_alt_30868_size_30892, glam_args)
                __upd_alt_30868_size_30893 = glam_release!(__upd_alt_30868_size_30893, glam_args)
                __upd_alt_30868_stored_30890 = glam_release!(__upd_alt_30868_stored_30890, glam_args)
                __upd_alt_30868_stored_30891 = glam_release!(__upd_alt_30868_stored_30891, glam_args)
                if _upd_to_sparse_30894[]
                    _upd_to_sparse_30894 = glam_release!(_upd_to_sparse_30894, glam_args)
                    upd = glam_release!(upd, glam_args)
                    upd = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_upd_alt_30868, 0), finch_size(_upd_alt_30868, 1), ))
                    (_W_alt_30852, _W_in_dense_30855, _upd_alt_30868, _upd_use_dense_30884, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_a50f680c50d4428d9a5b33551572eb1e(_upd_alt_30868, _W_alt_30852, _W_in_dense_30855, _upd_use_dense_30884, G, H, W, bc_update, d, nS0, paths, upd, finch_size(_upd_alt_30868, 0), finch_size(_upd_alt_30868, 1))
                else
                    _upd_to_sparse_30894 = glam_release!(_upd_to_sparse_30894, glam_args)
                end
            else
                upd = glam_release!(upd, glam_args)
                upd = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_H_slice_30634, 0), finch_size(_H_slice_30634, 1), ))
                (_W_alt_30852, _W_in_dense_30855, _upd_alt_30868, _upd_use_dense_30884, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_97b4e8f6f4d544858f9c77f12bca4f01(_H_slice_30634, G, W, _W_alt_30852, _W_in_dense_30855, _upd_alt_30868, _upd_use_dense_30884, H, bc_update, d, nS0, paths, upd, finch_size(_H_slice_30634, 0), finch_size(_H_slice_30634, 1), finch_size(G, 1))
                _H_slice_30634 = glam_release!(_H_slice_30634, glam_args)
            end
            _upd_in_dense_30871 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_W_alt_30852, _W_in_dense_30855, _upd_alt_30868, _upd_in_dense_30871, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_1af574a0945f46758397369f80eaba99(_upd_use_dense_30884, _W_alt_30852, _W_in_dense_30855, _upd_alt_30868, G, H, W, bc_update, d, nS0, paths, upd, _upd_in_dense_30871)
            _upd_use_dense_30884 = glam_release!(_upd_use_dense_30884, glam_args)
        end
        if _upd_in_dense_30871[]
            (_W_alt_30852, _W_in_dense_30855, _upd_alt_30868, _upd_in_dense_30871, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_ac16f3b0f50c4f10bd0263d155d0e746(bc_update, _upd_alt_30868, paths, _W_alt_30852, _W_in_dense_30855, _upd_in_dense_30871, G, H, W, d, nS0, upd, finch_size(bc_update, 0), finch_size(bc_update, 1))
        else
            (_W_alt_30852, _W_in_dense_30855, _upd_alt_30868, _upd_in_dense_30871, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_e9fabe70a8ed4d5f810c541210a2c117(bc_update, upd, paths, _W_alt_30852, _W_in_dense_30855, _upd_alt_30868, _upd_in_dense_30871, G, H, W, d, nS0, finch_size(bc_update, 0), finch_size(bc_update, 1))
        end
        _d_30642 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        _condition_30645 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        glam_release!(d, glam_args)
        (_W_alt_30852, _W_in_dense_30855, _condition_30645, _upd_alt_30868, _upd_in_dense_30871, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_2f2aec13aed441959a3b7d99fff855a5(d, _W_alt_30852, _W_in_dense_30855, _upd_alt_30868, _upd_in_dense_30871, G, H, W, bc_update, nS0, paths, upd, _d_30642, _condition_30645)
    end
    _condition_30645 = glam_release!(_condition_30645, glam_args)
    _W_alt_30852 = glam_release!(_W_alt_30852, glam_args)
    _upd_alt_30868 = glam_release!(_upd_alt_30868, glam_args)
    H = glam_release!(H, glam_args)
    W = glam_release!(W, glam_args)
    d = glam_release!(d, glam_args)
    paths = glam_release!(paths, glam_args)
    upd = glam_release!(upd, glam_args)
    if _W_in_dense_30855[]
        _W_in_dense_30855 = glam_release!(_W_in_dense_30855, glam_args)
    else
        _W_in_dense_30855 = glam_release!(_W_in_dense_30855, glam_args)
    end
    if _upd_in_dense_30871[]
        _upd_in_dense_30871 = glam_release!(_upd_in_dense_30871, glam_args)
    else
        _upd_in_dense_30871 = glam_release!(_upd_in_dense_30871, glam_args)
    end
    centrality = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(bc_update, 1), ))
    _centrality_30640 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(bc_update, 1), ))
    glam_release!(centrality, glam_args)
    (centrality, ) = kernel_caf878ef9b9e490388059018cbd8f528(bc_update, nS0, centrality, _centrality_30640, finch_size(bc_update, 0), finch_size(bc_update, 1))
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
