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
# arguments: S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_nnz_count#6151 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, #unvisited_nnz_count#6151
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
    Finch.@finch_kernel function kernel_4dfdefbe415942878916f309e5be27ea_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v17,v18)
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

function kernel_4dfdefbe415942878916f309e5be27ea(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v17, v18)
    glam_s_v7 = Finch.Scalar{0, Int64}(glam_scalar_value(v7))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_results = kernel_4dfdefbe415942878916f309e5be27ea_scalars(v0, v1, v2, v3, v4, v5, v6, glam_s_v7, v8, v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, v17, v18)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    return map(x -> x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v7 ? v7 : x, glam_results)
end

# block kernel 1
# arguments: ##G_T#6118_stored#6126 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#6118 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#6123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#6107 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#6131 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_in_dense#6134 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#6118_stored#6126, #G_T#6118, #G_stored#6123, #frontier#6107, #frontier_alt#6131, #frontier_in_dense#6134, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_b9bcea0acc1d47d9a98b78deb7e2e21e_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v16[] := false
        return v0,v1,v2,v3,v4,v16,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

function kernel_b9bcea0acc1d47d9a98b78deb7e2e21e(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{false, Bool}(glam_scalar_value(v12))
    glam_s_v16 = Finch.Scalar{false, Bool}(glam_scalar_value(v16))
    glam_results = kernel_b9bcea0acc1d47d9a98b78deb7e2e21e_scalars(glam_s_v0, v1, glam_s_v2, v3, v4, v5, v6, v7, v8, glam_s_v9, v10, glam_s_v11, glam_s_v12, v13, v14, v15, glam_s_v16)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v16, glam_s_v16)
    return map(x -> x === glam_s_v16 ? v16 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v9 ? v9 : x === glam_s_v2 ? v2 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 2
# arguments: ##G_T#6118_stored#6126 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#6118 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#6123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#6107 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#6131 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_in_dense#6134 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#6147 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_dense#6150 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#6118_stored#6126, #G_T#6118, #G_stored#6123, #frontier#6107, #frontier_alt#6131, #frontier_in_dense#6134, #unvisited_alt#6147, #unvisited_in_dense#6150, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_3bb3ae4400a5427aac6818d87b5c7bdf_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v18[] := true
        return v0,v1,v2,v3,v4,v5,v6,v18,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17
    end
end)

function kernel_3bb3ae4400a5427aac6818d87b5c7bdf(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{false, Bool}(glam_scalar_value(v14))
    glam_s_v18 = Finch.Scalar{false, Bool}(glam_scalar_value(v18))
    glam_results = kernel_3bb3ae4400a5427aac6818d87b5c7bdf_scalars(glam_s_v0, v1, glam_s_v2, v3, v4, glam_s_v5, v6, v7, v8, v9, v10, glam_s_v11, v12, glam_s_v13, glam_s_v14, v15, v16, v17, glam_s_v18)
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
# arguments: ##G_T#6118_stored#6126 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#6107_alt#6195 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#6118 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#6123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#6107 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#6131 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_in_dense#6134 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#6147 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#6150 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#6107_in_dense#6198 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#6118_stored#6126, ##frontier#6107_alt#6195, ##frontier#6107_in_dense#6198, #G_T#6118, #G_stored#6123, #frontier#6107, #frontier_alt#6131, #frontier_in_dense#6134, #unvisited_alt#6147, #unvisited_in_dense#6150, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_1f238112ff344f72bb7bedf20c172d3c_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v20[] := false
        return v0,v1,v20,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19
    end
end)

function kernel_1f238112ff344f72bb7bedf20c172d3c(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v8 = Finch.Scalar{false, Bool}(glam_scalar_value(v8))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_s_v15 = Finch.Scalar{0, Int64}(glam_scalar_value(v15))
    glam_s_v16 = Finch.Scalar{false, Bool}(glam_scalar_value(v16))
    glam_s_v20 = Finch.Scalar{false, Bool}(glam_scalar_value(v20))
    glam_results = kernel_1f238112ff344f72bb7bedf20c172d3c_scalars(glam_s_v0, v1, v2, glam_s_v3, v4, v5, glam_s_v6, v7, glam_s_v8, v9, v10, v11, v12, glam_s_v13, v14, glam_s_v15, glam_s_v16, v17, v18, v19, glam_s_v20)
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
# arguments: d :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#6118_stored#6126 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6223 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6253 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6283 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6314 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#6107_alt#6195 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#6118 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#6123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6207 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6237 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6267 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6298 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#6107 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#6131 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_in_dense#6134 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#6147 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#6150 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#6118_stored#6126, ##G_T#6118_stored#6223, ##G_T#6118_stored#6253, ##G_T#6118_stored#6283, ##G_T#6118_stored#6314, ##frontier#6107_alt#6195, #G_T#6118, #G_stored#6123, #G_stored#6207, #G_stored#6237, #G_stored#6267, #G_stored#6298, #frontier#6107, #frontier_alt#6131, #frontier_in_dense#6134, #unvisited_alt#6147, #unvisited_in_dense#6150, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_590e735ecadb4fb7a682213f367edb7a_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26)
        v0[] += 1
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v0,v22,v23,v24,v25,v26
    end
end)

function kernel_590e735ecadb4fb7a682213f367edb7a(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26)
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
    glam_results = kernel_590e735ecadb4fb7a682213f367edb7a_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, glam_s_v15, v16, glam_s_v17, v18, v19, v20, v21, v22, glam_s_v23, v24, v25, v26)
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
# arguments: d :: FiberTensorFType(ElementLevelFType(fv=0)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), #frontier_alt#6131 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#6118_stored#6126 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6223 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6253 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6283 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6314 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#6107_alt#6195 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#6118 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#6123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6207 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6237 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6267 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6298 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#6107 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#6147 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#6150 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #init_arg#6114 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#6118_stored#6126, ##G_T#6118_stored#6223, ##G_T#6118_stored#6253, ##G_T#6118_stored#6283, ##G_T#6118_stored#6314, ##frontier#6107_alt#6195, #G_T#6118, #G_stored#6123, #G_stored#6207, #G_stored#6237, #G_stored#6267, #G_stored#6298, #frontier#6107, #frontier_alt#6131, #unvisited_alt#6147, #unvisited_in_dense#6150, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_6f1287a00e2e4b09b71856c0771252d1_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v30,v31)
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

function kernel_6f1287a00e2e4b09b71856c0771252d1(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v30, v31)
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
    glam_results = kernel_6f1287a00e2e4b09b71856c0771252d1_scalars(glam_s_v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, v16, glam_s_v17, v18, v19, v20, v21, glam_s_v22, v23, v24, v25, glam_s_v26, v30, v31)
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
# arguments: #unvisited_stored#6155 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#6156 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#6153 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#6154 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#6118_stored#6126 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6223 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6253 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6283 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6314 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#6107_alt#6195 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#6118 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#6123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6207 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6237 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6267 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6298 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#6107 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#6131 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#6147 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_est#6157 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_use_dense#6152 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#6118_stored#6126, ##G_T#6118_stored#6223, ##G_T#6118_stored#6253, ##G_T#6118_stored#6283, ##G_T#6118_stored#6314, ##frontier#6107_alt#6195, #G_T#6118, #G_stored#6123, #G_stored#6207, #G_stored#6237, #G_stored#6267, #G_stored#6298, #frontier#6107, #frontier_alt#6131, #unvisited_alt#6147, #unvisited_use_dense#6152, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_5a76077f2e7f4a5eb3750e51d2da2e3a_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30)
        v29[] := min((v0[] * v1[]),(v2[] * v3[]))
        v30[] := (v29[] > (0.04 * (v2[] * v3[])))
        return v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v30,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28
    end
end)

function kernel_5a76077f2e7f4a5eb3750e51d2da2e3a(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v29, v30)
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
    glam_results = kernel_5a76077f2e7f4a5eb3750e51d2da2e3a_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, v9, v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, v16, v17, v18, v19, v20, v21, v22, glam_s_v23, v24, glam_s_v25, v26, v27, v28, glam_s_v29, glam_s_v30)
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
# arguments: paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#6131 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#6118_stored#6126 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6223 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6253 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6283 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6314 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#6107_alt#6195 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#6118 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#6123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6207 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6237 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6267 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6298 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#6107 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#6147 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_nnz_count#6151 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_nnz_delta#7020 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#6118_stored#6126, ##G_T#6118_stored#6223, ##G_T#6118_stored#6253, ##G_T#6118_stored#6283, ##G_T#6118_stored#6314, ##frontier#6107_alt#6195, #G_T#6118, #G_stored#6123, #G_stored#6207, #G_stored#6237, #G_stored#6267, #G_stored#6298, #frontier#6107, #frontier_alt#6131, #unvisited_alt#6147, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, #unvisited_nnz_count#6151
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
    Finch.@finch_kernel function kernel_50fc566dcdc84ad489d858fb35b52bb2_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28)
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

function kernel_50fc566dcdc84ad489d858fb35b52bb2(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28)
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
    glam_results = kernel_50fc566dcdc84ad489d858fb35b52bb2_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, v16, v17, v18, v19, v20, glam_s_v21, v22, glam_s_v23, v24, glam_s_v25, glam_s_v26, v27, v28)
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
# arguments: #unvisited_stored#6158 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#6159 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#6160 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#6161 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#6118_stored#6126 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6223 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6253 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6283 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6314 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#6107_alt#6195 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#6118 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#6123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6207 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6237 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6267 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6298 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#6107 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#6131 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#6147 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#6152 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_to_sparse#6162 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#6118_stored#6126, ##G_T#6118_stored#6223, ##G_T#6118_stored#6253, ##G_T#6118_stored#6283, ##G_T#6118_stored#6314, ##frontier#6107_alt#6195, #G_T#6118, #G_stored#6123, #G_stored#6207, #G_stored#6237, #G_stored#6267, #G_stored#6298, #frontier#6107, #frontier_alt#6131, #unvisited_alt#6147, #unvisited_to_sparse#6162, #unvisited_use_dense#6152, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_1f570c898b2e4ac895629fa5c9e0c289_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30)
        v29[] := ((v0[] * v1[]) > (0.04 * (v2[] * v3[])))
        v30 .= false
        v30[] <<Finch.initwrite(false)>>= !(v29[])
        return v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v30,v29,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28
    end
end)

function kernel_1f570c898b2e4ac895629fa5c9e0c289(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v29, v30)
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
    glam_results = kernel_1f570c898b2e4ac895629fa5c9e0c289_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, v9, v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, v16, v17, v18, v19, v20, v21, v22, glam_s_v23, v24, glam_s_v25, v26, v27, v28, glam_s_v29, glam_s_v30)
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
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#6118_stored#6126 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6223 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6253 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6283 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6314 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#6107_alt#6195 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#6118 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#6123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6207 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6237 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6267 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6298 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#6107 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#6131 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#6152 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#6147 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#6118_stored#6126, ##G_T#6118_stored#6223, ##G_T#6118_stored#6253, ##G_T#6118_stored#6283, ##G_T#6118_stored#6314, ##frontier#6107_alt#6195, #G_T#6118, #G_stored#6123, #G_stored#6207, #G_stored#6237, #G_stored#6267, #G_stored#6298, #frontier#6107, #frontier_alt#6131, #unvisited_alt#6147, #unvisited_use_dense#6152, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_b3ed8dc72e704bceb7d3d5b04d92398e_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27)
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

function kernel_b3ed8dc72e704bceb7d3d5b04d92398e(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27)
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
    glam_results = kernel_b3ed8dc72e704bceb7d3d5b04d92398e_scalars(v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, glam_s_v15, v16, v17, v18, v19, glam_s_v20, v21, glam_s_v22, v23, v24, v25, v26, v27)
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
# arguments: paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#6131 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#6118_stored#6126 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6223 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6253 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6283 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6314 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#6107_alt#6195 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#6118 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#6123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6207 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6237 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6267 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6298 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#6107 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#6152 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#6147 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#6118_stored#6126, ##G_T#6118_stored#6223, ##G_T#6118_stored#6253, ##G_T#6118_stored#6283, ##G_T#6118_stored#6314, ##frontier#6107_alt#6195, #G_T#6118, #G_stored#6123, #G_stored#6207, #G_stored#6237, #G_stored#6267, #G_stored#6298, #frontier#6107, #frontier_alt#6131, #unvisited_alt#6147, #unvisited_use_dense#6152, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_3ae85d3de365464fae9e629e98e988e5_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27)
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

function kernel_3ae85d3de365464fae9e629e98e988e5(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27)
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
    glam_results = kernel_3ae85d3de365464fae9e629e98e988e5_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, glam_s_v16, v17, v18, v19, v20, glam_s_v21, v22, glam_s_v23, v24, v25, v26, v27)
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
# arguments: ##unvisited_alt#6147_stored#6165 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##unvisited_alt#6147_stored#6166 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#6163 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#6164 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#6118_stored#6126 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6223 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6253 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6283 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6314 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#6107_alt#6195 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#6118 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#6123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6207 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6237 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6267 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6298 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#6107 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#6131 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#6147 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_est#6167 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_use_dense#6152 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#6118_stored#6126, ##G_T#6118_stored#6223, ##G_T#6118_stored#6253, ##G_T#6118_stored#6283, ##G_T#6118_stored#6314, ##frontier#6107_alt#6195, #G_T#6118, #G_stored#6123, #G_stored#6207, #G_stored#6237, #G_stored#6267, #G_stored#6298, #frontier#6107, #frontier_alt#6131, #unvisited_alt#6147, #unvisited_use_dense#6152, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_5a76077f2e7f4a5eb3750e51d2da2e3a

# block kernel 12
# arguments: paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#6131 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#6147 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#6118_stored#6126 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6223 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6253 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6283 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6314 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#6107_alt#6195 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#6118 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#6123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6207 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6237 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6267 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6298 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#6107 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #unvisited_nnz_count#6151 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#6118_stored#6126, ##G_T#6118_stored#6223, ##G_T#6118_stored#6253, ##G_T#6118_stored#6283, ##G_T#6118_stored#6314, ##frontier#6107_alt#6195, #G_T#6118, #G_stored#6123, #G_stored#6207, #G_stored#6237, #G_stored#6267, #G_stored#6298, #frontier#6107, #frontier_alt#6131, #unvisited_alt#6147, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, #unvisited_nnz_count#6151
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
    Finch.@finch_kernel function kernel_17a962dfb6a24eaab5a3b670817a71b4_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27)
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

function kernel_17a962dfb6a24eaab5a3b670817a71b4(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27)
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
    glam_results = kernel_17a962dfb6a24eaab5a3b670817a71b4_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, v16, v17, v18, v19, glam_s_v20, v21, glam_s_v22, v23, v24, glam_s_v25, v26, v27)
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
# arguments: #unvisited_stored#6168 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#6169 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#6170 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#6171 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#6118_stored#6126 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6223 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6253 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6283 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6314 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#6107_alt#6195 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#6118 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#6123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6207 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6237 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6267 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6298 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#6107 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#6131 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#6147 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#6152 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_to_sparse#6172 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#6118_stored#6126, ##G_T#6118_stored#6223, ##G_T#6118_stored#6253, ##G_T#6118_stored#6283, ##G_T#6118_stored#6314, ##frontier#6107_alt#6195, #G_T#6118, #G_stored#6123, #G_stored#6207, #G_stored#6237, #G_stored#6267, #G_stored#6298, #frontier#6107, #frontier_alt#6131, #unvisited_alt#6147, #unvisited_to_sparse#6172, #unvisited_use_dense#6152, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_1f570c898b2e4ac895629fa5c9e0c289

# block kernel 14
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#6118_stored#6126 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6223 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6253 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6283 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6314 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#6107_alt#6195 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#6118 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#6123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6207 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6237 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6267 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6298 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#6107 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#6131 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#6152 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#6147 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#6118_stored#6126, ##G_T#6118_stored#6223, ##G_T#6118_stored#6253, ##G_T#6118_stored#6283, ##G_T#6118_stored#6314, ##frontier#6107_alt#6195, #G_T#6118, #G_stored#6123, #G_stored#6207, #G_stored#6237, #G_stored#6267, #G_stored#6298, #frontier#6107, #frontier_alt#6131, #unvisited_alt#6147, #unvisited_use_dense#6152, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_b3ed8dc72e704bceb7d3d5b04d92398e

# block kernel 15
# arguments: paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#6131 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#6147 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#6118_stored#6126 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6223 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6253 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6283 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6314 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#6107_alt#6195 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#6118 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#6123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6207 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6237 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6267 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6298 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#6107 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#6152 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#6118_stored#6126, ##G_T#6118_stored#6223, ##G_T#6118_stored#6253, ##G_T#6118_stored#6283, ##G_T#6118_stored#6314, ##frontier#6107_alt#6195, #G_T#6118, #G_stored#6123, #G_stored#6207, #G_stored#6237, #G_stored#6267, #G_stored#6298, #frontier#6107, #frontier_alt#6131, #unvisited_alt#6147, #unvisited_use_dense#6152, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_e31cff4053014a55b76858df1ee6c139_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27)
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

function kernel_e31cff4053014a55b76858df1ee6c139(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27)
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
    glam_results = kernel_e31cff4053014a55b76858df1ee6c139_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, glam_s_v16, v17, v18, v19, v20, glam_s_v21, v22, glam_s_v23, v24, v25, v26, v27)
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
# arguments: #unvisited_use_dense#6152 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#6118_stored#6126 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6223 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6253 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6283 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6314 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#6107_alt#6195 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#6118 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#6123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6207 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6237 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6267 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6298 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#6107 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#6131 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#6147 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_dense#6150 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#6118_stored#6126, ##G_T#6118_stored#6223, ##G_T#6118_stored#6253, ##G_T#6118_stored#6283, ##G_T#6118_stored#6314, ##frontier#6107_alt#6195, #G_T#6118, #G_stored#6123, #G_stored#6207, #G_stored#6237, #G_stored#6267, #G_stored#6298, #frontier#6107, #frontier_alt#6131, #unvisited_alt#6147, #unvisited_in_dense#6150, #unvisited_use_dense#6152, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_a04f542b42e142e88354acd114cf459d_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26)
        v26 .= false
        v26[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v26,v0,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25
    end
end)

function kernel_a04f542b42e142e88354acd114cf459d(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26)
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
    glam_results = kernel_a04f542b42e142e88354acd114cf459d_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, v15, v16, v17, v18, v19, glam_s_v20, v21, glam_s_v22, v23, v24, v25, glam_s_v26)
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
# arguments: #frontier_stored#6119 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#6120 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_stored#6121 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_size#6122 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#6123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#6124 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_size#6125 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#6118_stored#6126 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_size#6127 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#6118_stored#6223 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6253 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6283 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6314 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#6107_alt#6195 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#6118 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#6207 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6237 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6267 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6298 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#6107 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#6131 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#6147 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#6150 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #push_pull_cost#6128 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#6129 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#6130 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#6118_stored#6126, ##G_T#6118_stored#6223, ##G_T#6118_stored#6253, ##G_T#6118_stored#6283, ##G_T#6118_stored#6314, ##frontier#6107_alt#6195, #G_T#6118, #G_stored#6123, #G_stored#6207, #G_stored#6237, #G_stored#6267, #G_stored#6298, #frontier#6107, #frontier_alt#6131, #push_pull_condition#6130, #unvisited_alt#6147, #unvisited_in_dense#6150, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_f7f60e2c1a014ae3a2e36d27e8e218d4_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35)
        v33[] := ((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)) * max(min(v4[],v5[]),1))
        v34[] := ((max(min(v0[],v1[]),1) * max(min(v6[],v5[]),1)) * max(min(min(v2[],v7[]),(v8[] / max(max(v2[],v7[]),1))),1))
        v35[] := (v33[] <= v34[])
        return v7,v9,v10,v11,v12,v13,v14,v4,v15,v16,v17,v18,v19,v20,v35,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32
    end
end)

function kernel_f7f60e2c1a014ae3a2e36d27e8e218d4(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v29, v30, v31, v32, v33, v34, v35)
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
    glam_results = kernel_f7f60e2c1a014ae3a2e36d27e8e218d4_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, glam_s_v15, glam_s_v16, glam_s_v17, glam_s_v18, v19, v20, v21, glam_s_v22, v23, v24, v25, v26, glam_s_v27, v28, glam_s_v29, v30, v31, v32, glam_s_v33, glam_s_v34, glam_s_v35)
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
# arguments: ##frontier_alt#6131_size#6203 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_stored#6204 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#6131_size#6205 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_size#6206 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#6207 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#6208 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#6107_alt#6195_size#6201 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#6107_alt#6195_size#6202 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#6118_stored#6126 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6223 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6253 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6283 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6314 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#6107_alt#6195 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#6118 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#6123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6237 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6267 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6298 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#6107 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#6131 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#6147 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#6150 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#6107_est#6209 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#6107_use_dense#6200 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#6118_stored#6126, ##G_T#6118_stored#6223, ##G_T#6118_stored#6253, ##G_T#6118_stored#6283, ##G_T#6118_stored#6314, ##frontier#6107_alt#6195, ##frontier#6107_use_dense#6200, #G_T#6118, #G_stored#6123, #G_stored#6207, #G_stored#6237, #G_stored#6267, #G_stored#6298, #frontier#6107, #frontier_alt#6131, #unvisited_alt#6147, #unvisited_in_dense#6150, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_a5ce3f03e2ac48558ef1bcfe906aab02_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34)
        v33[] := min(((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)) * max(min(v4[],v5[]),1)),(v6[] * v7[]))
        v34[] := (v33[] > (0.04 * (v6[] * v7[])))
        return v8,v9,v10,v11,v12,v13,v34,v14,v15,v4,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32
    end
end)

function kernel_a5ce3f03e2ac48558ef1bcfe906aab02(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v29, v30, v31, v32, v33, v34)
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
    glam_results = kernel_a5ce3f03e2ac48558ef1bcfe906aab02_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, glam_s_v15, glam_s_v16, glam_s_v17, glam_s_v18, v19, v20, v21, glam_s_v22, v23, v24, v25, v26, glam_s_v27, v28, glam_s_v29, v30, v31, v32, glam_s_v33, glam_s_v34)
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
# arguments: #frontier_alt#6131 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#6118_stored#6126 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6223 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6253 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6283 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6314 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#6118 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#6123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6207 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6237 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6267 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6298 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#6107 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#6147 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#6150 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#6107_alt#6195 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ###frontier#6107_alt#6195_nnz_count#6199 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#6118_stored#6126, ##G_T#6118_stored#6223, ##G_T#6118_stored#6253, ##G_T#6118_stored#6283, ##G_T#6118_stored#6314, ##frontier#6107_alt#6195, #G_T#6118, #G_stored#6123, #G_stored#6207, #G_stored#6237, #G_stored#6267, #G_stored#6298, #frontier#6107, #frontier_alt#6131, #unvisited_alt#6147, #unvisited_in_dense#6150, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ###frontier#6107_alt#6195_nnz_count#6199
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
    Finch.@finch_kernel function kernel_bb9b936f14774af1853b439767a62e5a_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v30)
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

function kernel_bb9b936f14774af1853b439767a62e5a(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v30)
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
    glam_results = kernel_bb9b936f14774af1853b439767a62e5a_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, v15, glam_s_v16, v17, v18, v19, glam_s_v20, v21, glam_s_v22, v23, v24, v25, glam_s_v26, v27, v28, v30)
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
# arguments: ###frontier#6107_alt#6195_stored#6210 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#6107_alt#6195_stored#6211 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#6107_alt#6195_size#6212 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#6107_alt#6195_size#6213 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#6118_stored#6126 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6223 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6253 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6283 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6314 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#6107_alt#6195 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#6118 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#6123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6207 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6237 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6267 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6298 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#6107 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#6131 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#6147 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#6150 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#6107_use_dense#6200 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#6107_to_sparse#6214 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#6118_stored#6126, ##G_T#6118_stored#6223, ##G_T#6118_stored#6253, ##G_T#6118_stored#6283, ##G_T#6118_stored#6314, ##frontier#6107_alt#6195, ##frontier#6107_to_sparse#6214, ##frontier#6107_use_dense#6200, #G_T#6118, #G_stored#6123, #G_stored#6207, #G_stored#6237, #G_stored#6267, #G_stored#6298, #frontier#6107, #frontier_alt#6131, #unvisited_alt#6147, #unvisited_in_dense#6150, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_59c43828820e4c5395c9509a8e951285_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31)
        v30[] := ((v0[] * v1[]) > (0.04 * (v2[] * v3[])))
        v31 .= false
        v31[] <<Finch.initwrite(false)>>= !(v30[])
        return v4,v5,v6,v7,v8,v9,v31,v30,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29
    end
end)

function kernel_59c43828820e4c5395c9509a8e951285(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v29, v30, v31)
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
    glam_results = kernel_59c43828820e4c5395c9509a8e951285_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, v9, v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, v16, v17, v18, glam_s_v19, v20, v21, v22, v23, glam_s_v24, v25, glam_s_v26, v27, v28, v29, glam_s_v30, glam_s_v31)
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
# arguments: ##frontier#6107_alt#6195 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#6118_stored#6126 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6223 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6253 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6283 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6314 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#6107_use_dense#6200 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#6118 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#6123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6207 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6237 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6267 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6298 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#6131 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#6147 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#6150 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#6107 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#6118_stored#6126, ##G_T#6118_stored#6223, ##G_T#6118_stored#6253, ##G_T#6118_stored#6283, ##G_T#6118_stored#6314, ##frontier#6107_alt#6195, ##frontier#6107_use_dense#6200, #G_T#6118, #G_stored#6123, #G_stored#6207, #G_stored#6237, #G_stored#6267, #G_stored#6298, #frontier#6107, #frontier_alt#6131, #unvisited_alt#6147, #unvisited_in_dense#6150, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_e093668936d34548939ee4f7206ba324_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28)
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

function kernel_e093668936d34548939ee4f7206ba324(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28)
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
    glam_results = kernel_e093668936d34548939ee4f7206ba324_scalars(v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, glam_s_v15, v16, v17, v18, v19, glam_s_v20, v21, glam_s_v22, v23, v24, v25, v26, v27, v28)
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
# arguments: #frontier_alt#6131 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#6118_stored#6126 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6223 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6253 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6283 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6314 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#6107_alt#6195 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#6107_use_dense#6200 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#6118 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#6123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6207 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6237 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6267 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6298 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_alt#6147 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#6150 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#6107 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#6118_stored#6126, ##G_T#6118_stored#6223, ##G_T#6118_stored#6253, ##G_T#6118_stored#6283, ##G_T#6118_stored#6314, ##frontier#6107_alt#6195, ##frontier#6107_use_dense#6200, #G_T#6118, #G_stored#6123, #G_stored#6207, #G_stored#6237, #G_stored#6267, #G_stored#6298, #frontier#6107, #frontier_alt#6131, #unvisited_alt#6147, #unvisited_in_dense#6150, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_509aaa1b6b4a4a3985d85290cb0f6d98_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v30)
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

function kernel_509aaa1b6b4a4a3985d85290cb0f6d98(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v30)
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
    glam_results = kernel_509aaa1b6b4a4a3985d85290cb0f6d98_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, v16, glam_s_v17, v18, v19, v20, glam_s_v21, v22, glam_s_v23, v24, v25, v26, v27, v28, v30)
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
# arguments: ##frontier#6107_use_dense#6200 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#6118_stored#6126 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6223 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6253 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6283 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6314 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#6107_alt#6195 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#6118 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#6123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6207 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6237 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6267 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6298 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#6107 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#6131 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#6147 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#6150 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#6107_in_dense#6198 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#6118_stored#6126, ##G_T#6118_stored#6223, ##G_T#6118_stored#6253, ##G_T#6118_stored#6283, ##G_T#6118_stored#6314, ##frontier#6107_alt#6195, ##frontier#6107_in_dense#6198, #G_T#6118, #G_stored#6123, #G_stored#6207, #G_stored#6237, #G_stored#6267, #G_stored#6298, #frontier#6107, #frontier_alt#6131, #unvisited_alt#6147, #unvisited_in_dense#6150, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_473b52a6050b4b34bf393a1dc7bd20e7_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27)
        v27 .= false
        v27[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v5,v6,v27,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26
    end
end)

function kernel_473b52a6050b4b34bf393a1dc7bd20e7(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27)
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
    glam_results = kernel_473b52a6050b4b34bf393a1dc7bd20e7_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, v15, glam_s_v16, v17, v18, v19, v20, glam_s_v21, v22, glam_s_v23, v24, v25, v26, glam_s_v27)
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
# arguments: ##frontier_alt#6131_size#6218 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_stored#6219 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_size#6220 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_stored#6221 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#6131_size#6222 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#6118_stored#6223 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#6107_alt#6195_size#6216 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#6107_alt#6195_size#6217 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#6118_stored#6126 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6253 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6283 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6314 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#6107_alt#6195 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#6118 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#6123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6207 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6237 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6267 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6298 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#6107 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#6131 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#6147 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#6150 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#6107_est#6224 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#6107_use_dense#6215 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#6118_stored#6126, ##G_T#6118_stored#6223, ##G_T#6118_stored#6253, ##G_T#6118_stored#6283, ##G_T#6118_stored#6314, ##frontier#6107_alt#6195, ##frontier#6107_use_dense#6215, #G_T#6118, #G_stored#6123, #G_stored#6207, #G_stored#6237, #G_stored#6267, #G_stored#6298, #frontier#6107, #frontier_alt#6131, #unvisited_alt#6147, #unvisited_in_dense#6150, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_2a6b3666a4154f26bcdc1f5a3f5da718_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34)
        v33[] := min(((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)) * max(min(min(v4[],v5[]),(v4[] / max(max(v4[],v5[]),1))),1)),(v6[] * v7[]))
        v34[] := (v33[] > (0.04 * (v6[] * v7[])))
        return v8,v5,v9,v10,v11,v12,v34,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32
    end
end)

function kernel_2a6b3666a4154f26bcdc1f5a3f5da718(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v29, v30, v31, v32, v33, v34)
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
    glam_results = kernel_2a6b3666a4154f26bcdc1f5a3f5da718_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, v12, v13, glam_s_v14, glam_s_v15, glam_s_v16, glam_s_v17, glam_s_v18, v19, v20, v21, glam_s_v22, v23, v24, v25, v26, glam_s_v27, v28, glam_s_v29, v30, v31, v32, glam_s_v33, glam_s_v34)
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
# arguments: #frontier_alt#6131 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#6118 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#6118_stored#6126 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6223 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6253 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6283 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6314 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6207 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6237 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6267 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6298 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#6107 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#6147 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#6150 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#6107_alt#6195 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ###frontier#6107_alt#6195_nnz_count#6199 :: FiberTensorFType(ElementLevelFType(fv=0)), #short_circuit#8506 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64)
# produces: ##G_T#6118_stored#6126, ##G_T#6118_stored#6223, ##G_T#6118_stored#6253, ##G_T#6118_stored#6283, ##G_T#6118_stored#6314, ##frontier#6107_alt#6195, #G_T#6118, #G_stored#6123, #G_stored#6207, #G_stored#6237, #G_stored#6267, #G_stored#6298, #frontier#6107, #frontier_alt#6131, #unvisited_alt#6147, #unvisited_in_dense#6150, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ###frontier#6107_alt#6195_nnz_count#6199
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
    Finch.@finch_kernel function kernel_ab2b8bf001cb4b95b88fcc016e048feb_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30)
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

function kernel_ab2b8bf001cb4b95b88fcc016e048feb(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v29, v30)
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
    glam_results = kernel_ab2b8bf001cb4b95b88fcc016e048feb_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, glam_s_v15, v16, v17, v18, v19, glam_s_v20, v21, glam_s_v22, v23, v24, v25, glam_s_v26, v27, v28, v29, v30)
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
# arguments: ###frontier#6107_alt#6195_stored#6225 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#6107_alt#6195_stored#6226 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#6107_alt#6195_size#6227 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#6107_alt#6195_size#6228 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#6118_stored#6126 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6223 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6253 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6283 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6314 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#6107_alt#6195 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#6118 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#6123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6207 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6237 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6267 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6298 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#6107 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#6131 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#6147 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#6150 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#6107_use_dense#6215 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#6107_to_sparse#6229 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#6118_stored#6126, ##G_T#6118_stored#6223, ##G_T#6118_stored#6253, ##G_T#6118_stored#6283, ##G_T#6118_stored#6314, ##frontier#6107_alt#6195, ##frontier#6107_to_sparse#6229, ##frontier#6107_use_dense#6215, #G_T#6118, #G_stored#6123, #G_stored#6207, #G_stored#6237, #G_stored#6267, #G_stored#6298, #frontier#6107, #frontier_alt#6131, #unvisited_alt#6147, #unvisited_in_dense#6150, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_59c43828820e4c5395c9509a8e951285

# block kernel 27
# arguments: ##frontier#6107_alt#6195 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#6118_stored#6126 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6223 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6253 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6283 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6314 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#6107_use_dense#6215 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#6118 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#6123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6207 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6237 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6267 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6298 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#6131 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#6147 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#6150 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#6107 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#6118_stored#6126, ##G_T#6118_stored#6223, ##G_T#6118_stored#6253, ##G_T#6118_stored#6283, ##G_T#6118_stored#6314, ##frontier#6107_alt#6195, ##frontier#6107_use_dense#6215, #G_T#6118, #G_stored#6123, #G_stored#6207, #G_stored#6237, #G_stored#6267, #G_stored#6298, #frontier#6107, #frontier_alt#6131, #unvisited_alt#6147, #unvisited_in_dense#6150, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_e093668936d34548939ee4f7206ba324

# block kernel 28
# arguments: #frontier_alt#6131 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#6118 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#6118_stored#6126 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6223 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6253 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6283 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6314 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#6107_alt#6195 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#6107_use_dense#6215 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#6123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6207 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6237 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6267 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6298 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_alt#6147 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#6150 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#6107 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #short_circuit#8593 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64)
# produces: ##G_T#6118_stored#6126, ##G_T#6118_stored#6223, ##G_T#6118_stored#6253, ##G_T#6118_stored#6283, ##G_T#6118_stored#6314, ##frontier#6107_alt#6195, ##frontier#6107_use_dense#6215, #G_T#6118, #G_stored#6123, #G_stored#6207, #G_stored#6237, #G_stored#6267, #G_stored#6298, #frontier#6107, #frontier_alt#6131, #unvisited_alt#6147, #unvisited_in_dense#6150, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_4d1fdea4ae964f5f84bf069cdb574088_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30)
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

function kernel_4d1fdea4ae964f5f84bf069cdb574088(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v29, v30)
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
    glam_results = kernel_4d1fdea4ae964f5f84bf069cdb574088_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, glam_s_v16, v17, v18, v19, v20, glam_s_v21, v22, glam_s_v23, v24, v25, v26, v27, v28, v29, v30)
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
# arguments: ##frontier#6107_use_dense#6215 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#6118_stored#6126 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6223 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6253 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6283 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6314 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#6107_alt#6195 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#6118 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#6123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6207 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6237 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6267 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6298 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#6107 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#6131 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#6147 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#6150 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#6107_in_dense#6198 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#6118_stored#6126, ##G_T#6118_stored#6223, ##G_T#6118_stored#6253, ##G_T#6118_stored#6283, ##G_T#6118_stored#6314, ##frontier#6107_alt#6195, ##frontier#6107_in_dense#6198, #G_T#6118, #G_stored#6123, #G_stored#6207, #G_stored#6237, #G_stored#6267, #G_stored#6298, #frontier#6107, #frontier_alt#6131, #unvisited_alt#6147, #unvisited_in_dense#6150, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_473b52a6050b4b34bf393a1dc7bd20e7

# block kernel 30
# arguments: #frontier_stored#6119 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#6120 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_stored#6121 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_size#6122 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#6123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#6124 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_size#6125 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#6118_stored#6126 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_size#6127 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#6118_stored#6223 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6253 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6283 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6314 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#6107_alt#6195 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#6118 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#6207 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6237 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6267 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6298 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#6107 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#6131 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#6147 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#6150 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #push_pull_cost#6128 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#6129 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#6130 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#6118_stored#6126, ##G_T#6118_stored#6223, ##G_T#6118_stored#6253, ##G_T#6118_stored#6283, ##G_T#6118_stored#6314, ##frontier#6107_alt#6195, #G_T#6118, #G_stored#6123, #G_stored#6207, #G_stored#6237, #G_stored#6267, #G_stored#6298, #frontier#6107, #frontier_alt#6131, #push_pull_condition#6130, #unvisited_alt#6147, #unvisited_in_dense#6150, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_f7f60e2c1a014ae3a2e36d27e8e218d4

# block kernel 31
# arguments: ##frontier_alt#6131_size#6233 :: FiberTensorFType(ElementLevelFType(fv=0)), ##unvisited_alt#6147_size#6234 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier_alt#6131_size#6235 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_size#6236 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#6237 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##unvisited_alt#6147_stored#6238 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#6107_alt#6195_size#6231 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#6107_alt#6195_size#6232 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#6118_stored#6126 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6223 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6253 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6283 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6314 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#6107_alt#6195 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#6118 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#6123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6207 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6267 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6298 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#6107 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#6131 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#6147 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#6150 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#6107_est#6239 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#6107_use_dense#6230 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#6118_stored#6126, ##G_T#6118_stored#6223, ##G_T#6118_stored#6253, ##G_T#6118_stored#6283, ##G_T#6118_stored#6314, ##frontier#6107_alt#6195, ##frontier#6107_use_dense#6230, #G_T#6118, #G_stored#6123, #G_stored#6207, #G_stored#6237, #G_stored#6267, #G_stored#6298, #frontier#6107, #frontier_alt#6131, #unvisited_alt#6147, #unvisited_in_dense#6150, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_e2627f763ac04fd08e68bf92e4505e46_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34)
        v33[] := min(((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)) * max(min(v4[],v5[]),1)),(v6[] * v7[]))
        v34[] := (v33[] > (0.04 * (v6[] * v7[])))
        return v8,v9,v10,v11,v12,v13,v34,v14,v15,v16,v4,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32
    end
end)

function kernel_e2627f763ac04fd08e68bf92e4505e46(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v29, v30, v31, v32, v33, v34)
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
    glam_results = kernel_e2627f763ac04fd08e68bf92e4505e46_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, glam_s_v15, glam_s_v16, glam_s_v17, glam_s_v18, v19, v20, v21, glam_s_v22, v23, v24, v25, v26, glam_s_v27, v28, glam_s_v29, v30, v31, v32, glam_s_v33, glam_s_v34)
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
# arguments: #frontier_alt#6131 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#6147 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#6118_stored#6126 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6223 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6253 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6283 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6314 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#6118 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#6123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6207 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6237 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6267 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6298 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#6107 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_dense#6150 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#6107_alt#6195 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ###frontier#6107_alt#6195_nnz_count#6199 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#6118_stored#6126, ##G_T#6118_stored#6223, ##G_T#6118_stored#6253, ##G_T#6118_stored#6283, ##G_T#6118_stored#6314, ##frontier#6107_alt#6195, #G_T#6118, #G_stored#6123, #G_stored#6207, #G_stored#6237, #G_stored#6267, #G_stored#6298, #frontier#6107, #frontier_alt#6131, #unvisited_alt#6147, #unvisited_in_dense#6150, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ###frontier#6107_alt#6195_nnz_count#6199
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
    Finch.@finch_kernel function kernel_4655eba8822244029a6dac5c2d7c62e6_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v30)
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

function kernel_4655eba8822244029a6dac5c2d7c62e6(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v30)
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
    glam_results = kernel_4655eba8822244029a6dac5c2d7c62e6_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, glam_s_v15, v16, v17, v18, glam_s_v19, v20, glam_s_v21, v22, v23, v24, v25, glam_s_v26, v27, v28, v30)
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
# arguments: ###frontier#6107_alt#6195_stored#6240 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#6107_alt#6195_stored#6241 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#6107_alt#6195_size#6242 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#6107_alt#6195_size#6243 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#6118_stored#6126 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6223 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6253 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6283 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6314 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#6107_alt#6195 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#6118 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#6123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6207 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6237 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6267 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6298 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#6107 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#6131 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#6147 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#6150 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#6107_use_dense#6230 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#6107_to_sparse#6244 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#6118_stored#6126, ##G_T#6118_stored#6223, ##G_T#6118_stored#6253, ##G_T#6118_stored#6283, ##G_T#6118_stored#6314, ##frontier#6107_alt#6195, ##frontier#6107_to_sparse#6244, ##frontier#6107_use_dense#6230, #G_T#6118, #G_stored#6123, #G_stored#6207, #G_stored#6237, #G_stored#6267, #G_stored#6298, #frontier#6107, #frontier_alt#6131, #unvisited_alt#6147, #unvisited_in_dense#6150, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_59c43828820e4c5395c9509a8e951285

# block kernel 34
# arguments: ##frontier#6107_alt#6195 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#6118_stored#6126 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6223 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6253 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6283 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6314 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#6107_use_dense#6230 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#6118 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#6123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6207 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6237 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6267 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6298 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#6131 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#6147 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#6150 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#6107 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#6118_stored#6126, ##G_T#6118_stored#6223, ##G_T#6118_stored#6253, ##G_T#6118_stored#6283, ##G_T#6118_stored#6314, ##frontier#6107_alt#6195, ##frontier#6107_use_dense#6230, #G_T#6118, #G_stored#6123, #G_stored#6207, #G_stored#6237, #G_stored#6267, #G_stored#6298, #frontier#6107, #frontier_alt#6131, #unvisited_alt#6147, #unvisited_in_dense#6150, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_e093668936d34548939ee4f7206ba324

# block kernel 35
# arguments: #frontier_alt#6131 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#6147 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#6118_stored#6126 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6223 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6253 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6283 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6314 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#6107_alt#6195 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#6107_use_dense#6230 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#6118 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#6123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6207 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6237 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6267 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6298 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_in_dense#6150 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#6107 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#6118_stored#6126, ##G_T#6118_stored#6223, ##G_T#6118_stored#6253, ##G_T#6118_stored#6283, ##G_T#6118_stored#6314, ##frontier#6107_alt#6195, ##frontier#6107_use_dense#6230, #G_T#6118, #G_stored#6123, #G_stored#6207, #G_stored#6237, #G_stored#6267, #G_stored#6298, #frontier#6107, #frontier_alt#6131, #unvisited_alt#6147, #unvisited_in_dense#6150, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_61e6591beb90471095f55497bb4b1b4d_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v30)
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

function kernel_61e6591beb90471095f55497bb4b1b4d(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v30)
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
    glam_results = kernel_61e6591beb90471095f55497bb4b1b4d_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, glam_s_v16, v17, v18, v19, glam_s_v20, v21, glam_s_v22, v23, v24, v25, v26, v27, v28, v30)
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
# arguments: ##frontier#6107_use_dense#6230 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#6118_stored#6126 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6223 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6253 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6283 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6314 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#6107_alt#6195 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#6118 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#6123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6207 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6237 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6267 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6298 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#6107 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#6131 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#6147 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#6150 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#6107_in_dense#6198 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#6118_stored#6126, ##G_T#6118_stored#6223, ##G_T#6118_stored#6253, ##G_T#6118_stored#6283, ##G_T#6118_stored#6314, ##frontier#6107_alt#6195, ##frontier#6107_in_dense#6198, #G_T#6118, #G_stored#6123, #G_stored#6207, #G_stored#6237, #G_stored#6267, #G_stored#6298, #frontier#6107, #frontier_alt#6131, #unvisited_alt#6147, #unvisited_in_dense#6150, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_473b52a6050b4b34bf393a1dc7bd20e7

# block kernel 37
# arguments: ##frontier_alt#6131_size#6248 :: FiberTensorFType(ElementLevelFType(fv=0)), ##unvisited_alt#6147_size#6249 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#6118_size#6250 :: FiberTensorFType(ElementLevelFType(fv=0)), ##unvisited_alt#6147_stored#6251 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#6131_size#6252 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#6118_stored#6253 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#6107_alt#6195_size#6246 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#6107_alt#6195_size#6247 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#6118_stored#6126 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6223 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6283 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6314 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#6107_alt#6195 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#6118 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#6123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6207 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6237 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6267 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6298 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#6107 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#6131 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#6147 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#6150 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#6107_est#6254 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#6107_use_dense#6245 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#6118_stored#6126, ##G_T#6118_stored#6223, ##G_T#6118_stored#6253, ##G_T#6118_stored#6283, ##G_T#6118_stored#6314, ##frontier#6107_alt#6195, ##frontier#6107_use_dense#6245, #G_T#6118, #G_stored#6123, #G_stored#6207, #G_stored#6237, #G_stored#6267, #G_stored#6298, #frontier#6107, #frontier_alt#6131, #unvisited_alt#6147, #unvisited_in_dense#6150, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_4fcec86988734a9197235c101ea46a11_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34)
        v33[] := min(((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)) * max(min(min(v4[],v5[]),(v4[] / max(max(v4[],v5[]),1))),1)),(v6[] * v7[]))
        v34[] := (v33[] > (0.04 * (v6[] * v7[])))
        return v8,v9,v5,v10,v11,v12,v34,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32
    end
end)

function kernel_4fcec86988734a9197235c101ea46a11(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v29, v30, v31, v32, v33, v34)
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
    glam_results = kernel_4fcec86988734a9197235c101ea46a11_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, v12, v13, glam_s_v14, glam_s_v15, glam_s_v16, glam_s_v17, glam_s_v18, v19, v20, v21, glam_s_v22, v23, v24, v25, v26, glam_s_v27, v28, glam_s_v29, v30, v31, v32, glam_s_v33, glam_s_v34)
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
# arguments: #frontier_alt#6131 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#6118 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#6147 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#6118_stored#6126 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6223 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6253 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6283 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6314 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6207 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6237 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6267 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6298 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#6107 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_dense#6150 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#6107_alt#6195 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ###frontier#6107_alt#6195_nnz_count#6199 :: FiberTensorFType(ElementLevelFType(fv=0)), #short_circuit#9657 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64)
# produces: ##G_T#6118_stored#6126, ##G_T#6118_stored#6223, ##G_T#6118_stored#6253, ##G_T#6118_stored#6283, ##G_T#6118_stored#6314, ##frontier#6107_alt#6195, #G_T#6118, #G_stored#6123, #G_stored#6207, #G_stored#6237, #G_stored#6267, #G_stored#6298, #frontier#6107, #frontier_alt#6131, #unvisited_alt#6147, #unvisited_in_dense#6150, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ###frontier#6107_alt#6195_nnz_count#6199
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
    Finch.@finch_kernel function kernel_cda2bdad038a48b2926485327a8d0f19_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30)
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

function kernel_cda2bdad038a48b2926485327a8d0f19(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v29, v30)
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
    glam_results = kernel_cda2bdad038a48b2926485327a8d0f19_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, glam_s_v14, v15, v16, v17, v18, glam_s_v19, v20, glam_s_v21, v22, v23, v24, v25, glam_s_v26, v27, v28, v29, v30)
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
# arguments: ###frontier#6107_alt#6195_stored#6255 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#6107_alt#6195_stored#6256 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#6107_alt#6195_size#6257 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#6107_alt#6195_size#6258 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#6118_stored#6126 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6223 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6253 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6283 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6314 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#6107_alt#6195 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#6118 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#6123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6207 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6237 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6267 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6298 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#6107 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#6131 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#6147 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#6150 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#6107_use_dense#6245 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#6107_to_sparse#6259 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#6118_stored#6126, ##G_T#6118_stored#6223, ##G_T#6118_stored#6253, ##G_T#6118_stored#6283, ##G_T#6118_stored#6314, ##frontier#6107_alt#6195, ##frontier#6107_to_sparse#6259, ##frontier#6107_use_dense#6245, #G_T#6118, #G_stored#6123, #G_stored#6207, #G_stored#6237, #G_stored#6267, #G_stored#6298, #frontier#6107, #frontier_alt#6131, #unvisited_alt#6147, #unvisited_in_dense#6150, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_59c43828820e4c5395c9509a8e951285

# block kernel 40
# arguments: ##frontier#6107_alt#6195 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#6118_stored#6126 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6223 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6253 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6283 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6314 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#6107_use_dense#6245 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#6118 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#6123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6207 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6237 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6267 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6298 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#6131 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#6147 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#6150 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#6107 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#6118_stored#6126, ##G_T#6118_stored#6223, ##G_T#6118_stored#6253, ##G_T#6118_stored#6283, ##G_T#6118_stored#6314, ##frontier#6107_alt#6195, ##frontier#6107_use_dense#6245, #G_T#6118, #G_stored#6123, #G_stored#6207, #G_stored#6237, #G_stored#6267, #G_stored#6298, #frontier#6107, #frontier_alt#6131, #unvisited_alt#6147, #unvisited_in_dense#6150, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_e093668936d34548939ee4f7206ba324

# block kernel 41
# arguments: #frontier_alt#6131 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#6118 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#6147 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#6118_stored#6126 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6223 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6253 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6283 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6314 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#6107_alt#6195 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#6107_use_dense#6245 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#6123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6207 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6237 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6267 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6298 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_in_dense#6150 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#6107 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #short_circuit#9744 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64)
# produces: ##G_T#6118_stored#6126, ##G_T#6118_stored#6223, ##G_T#6118_stored#6253, ##G_T#6118_stored#6283, ##G_T#6118_stored#6314, ##frontier#6107_alt#6195, ##frontier#6107_use_dense#6245, #G_T#6118, #G_stored#6123, #G_stored#6207, #G_stored#6237, #G_stored#6267, #G_stored#6298, #frontier#6107, #frontier_alt#6131, #unvisited_alt#6147, #unvisited_in_dense#6150, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_116095212e4247e7b3d206bca2d00540_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30)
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

function kernel_116095212e4247e7b3d206bca2d00540(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v29, v30)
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
    glam_results = kernel_116095212e4247e7b3d206bca2d00540_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, v16, v17, v18, v19, glam_s_v20, v21, glam_s_v22, v23, v24, v25, v26, v27, v28, v29, v30)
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
# arguments: ##frontier#6107_use_dense#6245 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#6118_stored#6126 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6223 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6253 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6283 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6314 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#6107_alt#6195 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#6118 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#6123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6207 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6237 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6267 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6298 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#6107 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#6131 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#6147 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#6150 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#6107_in_dense#6198 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#6118_stored#6126, ##G_T#6118_stored#6223, ##G_T#6118_stored#6253, ##G_T#6118_stored#6283, ##G_T#6118_stored#6314, ##frontier#6107_alt#6195, ##frontier#6107_in_dense#6198, #G_T#6118, #G_stored#6123, #G_stored#6207, #G_stored#6237, #G_stored#6267, #G_stored#6298, #frontier#6107, #frontier_alt#6131, #unvisited_alt#6147, #unvisited_in_dense#6150, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_473b52a6050b4b34bf393a1dc7bd20e7

# block kernel 43
# arguments: d :: FiberTensorFType(ElementLevelFType(fv=0)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#6118_stored#6126 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6223 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6253 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6283 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6314 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#6107_alt#6195 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#6118 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#6123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6207 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6237 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6267 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6298 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#6107 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#6131 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#6147 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#6150 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #init_arg#6114 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#6118_stored#6126, ##G_T#6118_stored#6223, ##G_T#6118_stored#6253, ##G_T#6118_stored#6283, ##G_T#6118_stored#6314, ##frontier#6107_alt#6195, #G_T#6118, #G_stored#6123, #G_stored#6207, #G_stored#6237, #G_stored#6267, #G_stored#6298, #frontier#6107, #frontier_alt#6131, #unvisited_alt#6147, #unvisited_in_dense#6150, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_06786c7b40a947aebd1785214028d740_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v30,v31)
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

function kernel_06786c7b40a947aebd1785214028d740(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v30, v31)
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
    glam_results = kernel_06786c7b40a947aebd1785214028d740_scalars(glam_s_v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, v16, v17, glam_s_v18, v19, v20, v21, glam_s_v22, v23, v24, v25, glam_s_v26, v30, v31)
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
# arguments: #unvisited_stored#6176 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#6177 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#6174 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#6175 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#6118_stored#6126 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6223 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6253 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6283 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6314 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#6107_alt#6195 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#6118 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#6123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6207 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6237 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6267 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6298 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#6107 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#6131 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#6147 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_est#6178 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_use_dense#6173 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#6118_stored#6126, ##G_T#6118_stored#6223, ##G_T#6118_stored#6253, ##G_T#6118_stored#6283, ##G_T#6118_stored#6314, ##frontier#6107_alt#6195, #G_T#6118, #G_stored#6123, #G_stored#6207, #G_stored#6237, #G_stored#6267, #G_stored#6298, #frontier#6107, #frontier_alt#6131, #unvisited_alt#6147, #unvisited_use_dense#6173, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_5a76077f2e7f4a5eb3750e51d2da2e3a

# block kernel 45
# arguments: paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#6118_stored#6126 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6223 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6253 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6283 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6314 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#6107_alt#6195 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#6118 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#6123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6207 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6237 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6267 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6298 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#6107 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#6131 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#6147 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_nnz_count#6151 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_nnz_delta#10258 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#6118_stored#6126, ##G_T#6118_stored#6223, ##G_T#6118_stored#6253, ##G_T#6118_stored#6283, ##G_T#6118_stored#6314, ##frontier#6107_alt#6195, #G_T#6118, #G_stored#6123, #G_stored#6207, #G_stored#6237, #G_stored#6267, #G_stored#6298, #frontier#6107, #frontier_alt#6131, #unvisited_alt#6147, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, #unvisited_nnz_count#6151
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
    Finch.@finch_kernel function kernel_9db612f9bda5416eba8eef48c1803883_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28)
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

function kernel_9db612f9bda5416eba8eef48c1803883(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28)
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
    glam_results = kernel_9db612f9bda5416eba8eef48c1803883_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, v16, v17, v18, v19, v20, v21, glam_s_v22, glam_s_v23, v24, glam_s_v25, glam_s_v26, v27, v28)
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
# arguments: #unvisited_stored#6179 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#6180 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#6181 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#6182 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#6118_stored#6126 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6223 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6253 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6283 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6314 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#6107_alt#6195 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#6118 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#6123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6207 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6237 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6267 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6298 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#6107 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#6131 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#6147 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#6173 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_to_sparse#6183 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#6118_stored#6126, ##G_T#6118_stored#6223, ##G_T#6118_stored#6253, ##G_T#6118_stored#6283, ##G_T#6118_stored#6314, ##frontier#6107_alt#6195, #G_T#6118, #G_stored#6123, #G_stored#6207, #G_stored#6237, #G_stored#6267, #G_stored#6298, #frontier#6107, #frontier_alt#6131, #unvisited_alt#6147, #unvisited_to_sparse#6183, #unvisited_use_dense#6173, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_1f570c898b2e4ac895629fa5c9e0c289

# block kernel 47
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#6118_stored#6126 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6223 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6253 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6283 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6314 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#6107_alt#6195 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#6118 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#6123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6207 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6237 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6267 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6298 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#6107 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#6131 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#6173 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#6147 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#6118_stored#6126, ##G_T#6118_stored#6223, ##G_T#6118_stored#6253, ##G_T#6118_stored#6283, ##G_T#6118_stored#6314, ##frontier#6107_alt#6195, #G_T#6118, #G_stored#6123, #G_stored#6207, #G_stored#6237, #G_stored#6267, #G_stored#6298, #frontier#6107, #frontier_alt#6131, #unvisited_alt#6147, #unvisited_use_dense#6173, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_b3ed8dc72e704bceb7d3d5b04d92398e

# block kernel 48
# arguments: paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#6118_stored#6126 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6223 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6253 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6283 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6314 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#6107_alt#6195 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#6118 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#6123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6207 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6237 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6267 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6298 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#6107 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#6131 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#6173 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#6147 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#6118_stored#6126, ##G_T#6118_stored#6223, ##G_T#6118_stored#6253, ##G_T#6118_stored#6283, ##G_T#6118_stored#6314, ##frontier#6107_alt#6195, #G_T#6118, #G_stored#6123, #G_stored#6207, #G_stored#6237, #G_stored#6267, #G_stored#6298, #frontier#6107, #frontier_alt#6131, #unvisited_alt#6147, #unvisited_use_dense#6173, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_5fed955a08704d9bb5b1cd1deb314332_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27)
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

function kernel_5fed955a08704d9bb5b1cd1deb314332(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27)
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
    glam_results = kernel_5fed955a08704d9bb5b1cd1deb314332_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, v16, glam_s_v17, v18, v19, v20, v21, glam_s_v22, glam_s_v23, v24, v25, v26, v27)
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
# arguments: ##unvisited_alt#6147_stored#6186 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##unvisited_alt#6147_stored#6187 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#6184 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#6185 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#6118_stored#6126 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6223 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6253 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6283 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6314 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#6107_alt#6195 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#6118 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#6123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6207 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6237 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6267 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6298 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#6107 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#6131 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#6147 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_est#6188 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_use_dense#6173 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#6118_stored#6126, ##G_T#6118_stored#6223, ##G_T#6118_stored#6253, ##G_T#6118_stored#6283, ##G_T#6118_stored#6314, ##frontier#6107_alt#6195, #G_T#6118, #G_stored#6123, #G_stored#6207, #G_stored#6237, #G_stored#6267, #G_stored#6298, #frontier#6107, #frontier_alt#6131, #unvisited_alt#6147, #unvisited_use_dense#6173, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_5a76077f2e7f4a5eb3750e51d2da2e3a

# block kernel 50
# arguments: paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#6147 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#6118_stored#6126 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6223 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6253 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6283 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6314 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#6107_alt#6195 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#6118 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#6123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6207 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6237 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6267 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6298 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#6107 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#6131 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #unvisited_nnz_count#6151 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#6118_stored#6126, ##G_T#6118_stored#6223, ##G_T#6118_stored#6253, ##G_T#6118_stored#6283, ##G_T#6118_stored#6314, ##frontier#6107_alt#6195, #G_T#6118, #G_stored#6123, #G_stored#6207, #G_stored#6237, #G_stored#6267, #G_stored#6298, #frontier#6107, #frontier_alt#6131, #unvisited_alt#6147, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, #unvisited_nnz_count#6151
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
    Finch.@finch_kernel function kernel_26f49b218c3c4b989e6b023b832be1e4_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27)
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

function kernel_26f49b218c3c4b989e6b023b832be1e4(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27)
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
    glam_results = kernel_26f49b218c3c4b989e6b023b832be1e4_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, v16, v17, v18, v19, v20, glam_s_v21, glam_s_v22, v23, v24, glam_s_v25, v26, v27)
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
# arguments: #unvisited_stored#6189 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#6190 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#6191 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#6192 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#6118_stored#6126 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6223 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6253 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6283 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6314 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#6107_alt#6195 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#6118 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#6123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6207 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6237 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6267 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6298 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#6107 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#6131 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#6147 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#6173 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_to_sparse#6193 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#6118_stored#6126, ##G_T#6118_stored#6223, ##G_T#6118_stored#6253, ##G_T#6118_stored#6283, ##G_T#6118_stored#6314, ##frontier#6107_alt#6195, #G_T#6118, #G_stored#6123, #G_stored#6207, #G_stored#6237, #G_stored#6267, #G_stored#6298, #frontier#6107, #frontier_alt#6131, #unvisited_alt#6147, #unvisited_to_sparse#6193, #unvisited_use_dense#6173, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_1f570c898b2e4ac895629fa5c9e0c289

# block kernel 52
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#6118_stored#6126 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6223 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6253 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6283 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6314 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#6107_alt#6195 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#6118 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#6123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6207 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6237 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6267 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6298 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#6107 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#6131 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#6173 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#6147 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#6118_stored#6126, ##G_T#6118_stored#6223, ##G_T#6118_stored#6253, ##G_T#6118_stored#6283, ##G_T#6118_stored#6314, ##frontier#6107_alt#6195, #G_T#6118, #G_stored#6123, #G_stored#6207, #G_stored#6237, #G_stored#6267, #G_stored#6298, #frontier#6107, #frontier_alt#6131, #unvisited_alt#6147, #unvisited_use_dense#6173, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_b3ed8dc72e704bceb7d3d5b04d92398e

# block kernel 53
# arguments: paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#6147 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#6118_stored#6126 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6223 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6253 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6283 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6314 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#6107_alt#6195 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#6118 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#6123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6207 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6237 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6267 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6298 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#6107 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#6131 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#6173 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#6118_stored#6126, ##G_T#6118_stored#6223, ##G_T#6118_stored#6253, ##G_T#6118_stored#6283, ##G_T#6118_stored#6314, ##frontier#6107_alt#6195, #G_T#6118, #G_stored#6123, #G_stored#6207, #G_stored#6237, #G_stored#6267, #G_stored#6298, #frontier#6107, #frontier_alt#6131, #unvisited_alt#6147, #unvisited_use_dense#6173, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_d817693e3dbb4469ba5b83461992cd15_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27)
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

function kernel_d817693e3dbb4469ba5b83461992cd15(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27)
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
    glam_results = kernel_d817693e3dbb4469ba5b83461992cd15_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, v16, glam_s_v17, v18, v19, v20, v21, glam_s_v22, glam_s_v23, v24, v25, v26, v27)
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
# arguments: #unvisited_use_dense#6173 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#6118_stored#6126 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6223 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6253 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6283 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6314 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#6107_alt#6195 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#6118 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#6123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6207 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6237 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6267 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6298 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#6107 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#6131 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#6147 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_dense#6150 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#6118_stored#6126, ##G_T#6118_stored#6223, ##G_T#6118_stored#6253, ##G_T#6118_stored#6283, ##G_T#6118_stored#6314, ##frontier#6107_alt#6195, #G_T#6118, #G_stored#6123, #G_stored#6207, #G_stored#6237, #G_stored#6267, #G_stored#6298, #frontier#6107, #frontier_alt#6131, #unvisited_alt#6147, #unvisited_in_dense#6150, #unvisited_use_dense#6173, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_a04f542b42e142e88354acd114cf459d

# block kernel 55
# arguments: #frontier_stored#6119 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#6120 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_stored#6121 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_size#6122 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#6123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#6124 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_size#6125 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#6118_stored#6126 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_size#6127 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#6118_stored#6223 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6253 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6283 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6314 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#6107_alt#6195 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#6118 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#6207 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6237 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6267 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6298 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#6107 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#6131 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#6147 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#6150 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #push_pull_cost#6128 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#6129 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#6130 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#6118_stored#6126, ##G_T#6118_stored#6223, ##G_T#6118_stored#6253, ##G_T#6118_stored#6283, ##G_T#6118_stored#6314, ##frontier#6107_alt#6195, #G_T#6118, #G_stored#6123, #G_stored#6207, #G_stored#6237, #G_stored#6267, #G_stored#6298, #frontier#6107, #frontier_alt#6131, #push_pull_condition#6130, #unvisited_alt#6147, #unvisited_in_dense#6150, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_f7f60e2c1a014ae3a2e36d27e8e218d4

# block kernel 56
# arguments: #frontier_stored#6263 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#6264 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_stored#6265 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_size#6266 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#6267 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#6268 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#6107_alt#6195_size#6261 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#6107_alt#6195_size#6262 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#6118_stored#6126 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6223 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6253 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6283 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6314 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#6107_alt#6195 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#6118 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#6123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6207 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6237 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6298 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#6107 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#6131 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#6147 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#6150 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#6107_est#6269 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#6107_use_dense#6260 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#6118_stored#6126, ##G_T#6118_stored#6223, ##G_T#6118_stored#6253, ##G_T#6118_stored#6283, ##G_T#6118_stored#6314, ##frontier#6107_alt#6195, ##frontier#6107_use_dense#6260, #G_T#6118, #G_stored#6123, #G_stored#6207, #G_stored#6237, #G_stored#6267, #G_stored#6298, #frontier#6107, #frontier_alt#6131, #unvisited_alt#6147, #unvisited_in_dense#6150, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_f2db3e10a9414932b3acbf5f876dcd66_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34)
        v33[] := min(((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)) * max(min(v4[],v5[]),1)),(v6[] * v7[]))
        v34[] := (v33[] > (0.04 * (v6[] * v7[])))
        return v8,v9,v10,v11,v12,v13,v34,v14,v15,v16,v17,v4,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32
    end
end)

function kernel_f2db3e10a9414932b3acbf5f876dcd66(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v29, v30, v31, v32, v33, v34)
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
    glam_results = kernel_f2db3e10a9414932b3acbf5f876dcd66_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, glam_s_v15, glam_s_v16, glam_s_v17, glam_s_v18, v19, v20, v21, glam_s_v22, v23, v24, v25, v26, glam_s_v27, v28, glam_s_v29, v30, v31, v32, glam_s_v33, glam_s_v34)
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
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#6118_stored#6126 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6223 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6253 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6283 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6314 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#6118 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#6123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6207 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6237 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6267 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6298 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#6107 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#6131 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#6147 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#6150 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#6107_alt#6195 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ###frontier#6107_alt#6195_nnz_count#6199 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#6118_stored#6126, ##G_T#6118_stored#6223, ##G_T#6118_stored#6253, ##G_T#6118_stored#6283, ##G_T#6118_stored#6314, ##frontier#6107_alt#6195, #G_T#6118, #G_stored#6123, #G_stored#6207, #G_stored#6237, #G_stored#6267, #G_stored#6298, #frontier#6107, #frontier_alt#6131, #unvisited_alt#6147, #unvisited_in_dense#6150, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ###frontier#6107_alt#6195_nnz_count#6199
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
    Finch.@finch_kernel function kernel_5770d9a033d6414b8cbae6bbdbc90006_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v30)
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

function kernel_5770d9a033d6414b8cbae6bbdbc90006(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v30)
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
    glam_results = kernel_5770d9a033d6414b8cbae6bbdbc90006_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, v15, v16, glam_s_v17, v18, v19, v20, glam_s_v21, glam_s_v22, v23, v24, v25, glam_s_v26, v27, v28, v30)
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
# arguments: ###frontier#6107_alt#6195_stored#6270 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#6107_alt#6195_stored#6271 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#6107_alt#6195_size#6272 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#6107_alt#6195_size#6273 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#6118_stored#6126 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6223 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6253 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6283 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6314 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#6107_alt#6195 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#6118 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#6123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6207 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6237 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6267 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6298 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#6107 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#6131 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#6147 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#6150 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#6107_use_dense#6260 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#6107_to_sparse#6274 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#6118_stored#6126, ##G_T#6118_stored#6223, ##G_T#6118_stored#6253, ##G_T#6118_stored#6283, ##G_T#6118_stored#6314, ##frontier#6107_alt#6195, ##frontier#6107_to_sparse#6274, ##frontier#6107_use_dense#6260, #G_T#6118, #G_stored#6123, #G_stored#6207, #G_stored#6237, #G_stored#6267, #G_stored#6298, #frontier#6107, #frontier_alt#6131, #unvisited_alt#6147, #unvisited_in_dense#6150, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_59c43828820e4c5395c9509a8e951285

# block kernel 59
# arguments: ##frontier#6107_alt#6195 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#6118_stored#6126 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6223 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6253 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6283 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6314 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#6107_use_dense#6260 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#6118 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#6123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6207 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6237 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6267 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6298 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#6131 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#6147 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#6150 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#6107 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#6118_stored#6126, ##G_T#6118_stored#6223, ##G_T#6118_stored#6253, ##G_T#6118_stored#6283, ##G_T#6118_stored#6314, ##frontier#6107_alt#6195, ##frontier#6107_use_dense#6260, #G_T#6118, #G_stored#6123, #G_stored#6207, #G_stored#6237, #G_stored#6267, #G_stored#6298, #frontier#6107, #frontier_alt#6131, #unvisited_alt#6147, #unvisited_in_dense#6150, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_e093668936d34548939ee4f7206ba324

# block kernel 60
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#6118_stored#6126 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6223 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6253 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6283 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6314 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#6107_alt#6195 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#6107_use_dense#6260 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#6118 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#6123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6207 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6237 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6267 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6298 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#6131 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#6147 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#6150 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#6107 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#6118_stored#6126, ##G_T#6118_stored#6223, ##G_T#6118_stored#6253, ##G_T#6118_stored#6283, ##G_T#6118_stored#6314, ##frontier#6107_alt#6195, ##frontier#6107_use_dense#6260, #G_T#6118, #G_stored#6123, #G_stored#6207, #G_stored#6237, #G_stored#6267, #G_stored#6298, #frontier#6107, #frontier_alt#6131, #unvisited_alt#6147, #unvisited_in_dense#6150, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_9eb6016a5457423bb90be293d132e4e3_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v30)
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

function kernel_9eb6016a5457423bb90be293d132e4e3(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v30)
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
    glam_results = kernel_9eb6016a5457423bb90be293d132e4e3_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, v16, v17, glam_s_v18, v19, v20, v21, glam_s_v22, glam_s_v23, v24, v25, v26, v27, v28, v30)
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
# arguments: ##frontier#6107_use_dense#6260 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#6118_stored#6126 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6223 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6253 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6283 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6314 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#6107_alt#6195 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#6118 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#6123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6207 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6237 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6267 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6298 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#6107 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#6131 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#6147 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#6150 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#6107_in_dense#6198 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#6118_stored#6126, ##G_T#6118_stored#6223, ##G_T#6118_stored#6253, ##G_T#6118_stored#6283, ##G_T#6118_stored#6314, ##frontier#6107_alt#6195, ##frontier#6107_in_dense#6198, #G_T#6118, #G_stored#6123, #G_stored#6207, #G_stored#6237, #G_stored#6267, #G_stored#6298, #frontier#6107, #frontier_alt#6131, #unvisited_alt#6147, #unvisited_in_dense#6150, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_473b52a6050b4b34bf393a1dc7bd20e7

# block kernel 62
# arguments: #frontier_stored#6278 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#6279 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_size#6280 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_stored#6281 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_stored#6282 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6283 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_size#6284 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#6107_alt#6195_size#6276 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#6107_alt#6195_size#6277 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#6118_stored#6126 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6223 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6253 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6314 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#6107_alt#6195 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#6118 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#6123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6207 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6237 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6267 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6298 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#6107 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#6131 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#6147 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#6150 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#6107_est#6285 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#6107_use_dense#6275 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#6118_stored#6126, ##G_T#6118_stored#6223, ##G_T#6118_stored#6253, ##G_T#6118_stored#6283, ##G_T#6118_stored#6314, ##frontier#6107_alt#6195, ##frontier#6107_use_dense#6275, #G_T#6118, #G_stored#6123, #G_stored#6207, #G_stored#6237, #G_stored#6267, #G_stored#6298, #frontier#6107, #frontier_alt#6131, #unvisited_alt#6147, #unvisited_in_dense#6150, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_e10cb86c9dc146b6a7b11e94d9b51514_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35)
        v34[] := min(((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)) * max(min(min(v4[],v5[]),(v6[] / max(max(v4[],v5[]),1))),1)),(v7[] * v8[]))
        v35[] := (v34[] > (0.04 * (v7[] * v8[])))
        return v9,v10,v11,v5,v12,v13,v35,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33
    end
end)

function kernel_e10cb86c9dc146b6a7b11e94d9b51514(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v29, v30, v31, v32, v33, v34, v35)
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
    glam_results = kernel_e10cb86c9dc146b6a7b11e94d9b51514_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, glam_s_v15, glam_s_v16, glam_s_v17, glam_s_v18, glam_s_v19, v20, v21, v22, glam_s_v23, v24, v25, v26, v27, glam_s_v28, v29, glam_s_v30, v31, v32, v33, glam_s_v34, glam_s_v35)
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
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #G_T#6118 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#6118_stored#6126 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6223 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6253 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6283 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6314 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6207 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6237 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6267 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6298 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#6107 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#6131 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#6147 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#6150 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#6107_alt#6195 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ###frontier#6107_alt#6195_nnz_count#6199 :: FiberTensorFType(ElementLevelFType(fv=0)), #short_circuit#11746 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64)
# produces: ##G_T#6118_stored#6126, ##G_T#6118_stored#6223, ##G_T#6118_stored#6253, ##G_T#6118_stored#6283, ##G_T#6118_stored#6314, ##frontier#6107_alt#6195, #G_T#6118, #G_stored#6123, #G_stored#6207, #G_stored#6237, #G_stored#6267, #G_stored#6298, #frontier#6107, #frontier_alt#6131, #unvisited_alt#6147, #unvisited_in_dense#6150, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ###frontier#6107_alt#6195_nnz_count#6199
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
    Finch.@finch_kernel function kernel_3c16e8b05b1d4638bf740d8c312b197b_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30)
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

function kernel_3c16e8b05b1d4638bf740d8c312b197b(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v29, v30)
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
    glam_results = kernel_3c16e8b05b1d4638bf740d8c312b197b_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, v15, glam_s_v16, v17, v18, v19, v20, glam_s_v21, glam_s_v22, v23, v24, v25, glam_s_v26, v27, v28, v29, v30)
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
# arguments: ###frontier#6107_alt#6195_stored#6286 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#6107_alt#6195_stored#6287 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#6107_alt#6195_size#6288 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#6107_alt#6195_size#6289 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#6118_stored#6126 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6223 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6253 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6283 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6314 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#6107_alt#6195 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#6118 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#6123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6207 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6237 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6267 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6298 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#6107 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#6131 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#6147 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#6150 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#6107_use_dense#6275 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#6107_to_sparse#6290 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#6118_stored#6126, ##G_T#6118_stored#6223, ##G_T#6118_stored#6253, ##G_T#6118_stored#6283, ##G_T#6118_stored#6314, ##frontier#6107_alt#6195, ##frontier#6107_to_sparse#6290, ##frontier#6107_use_dense#6275, #G_T#6118, #G_stored#6123, #G_stored#6207, #G_stored#6237, #G_stored#6267, #G_stored#6298, #frontier#6107, #frontier_alt#6131, #unvisited_alt#6147, #unvisited_in_dense#6150, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_59c43828820e4c5395c9509a8e951285

# block kernel 65
# arguments: ##frontier#6107_alt#6195 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#6118_stored#6126 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6223 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6253 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6283 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6314 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#6107_use_dense#6275 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#6118 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#6123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6207 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6237 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6267 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6298 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#6131 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#6147 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#6150 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#6107 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#6118_stored#6126, ##G_T#6118_stored#6223, ##G_T#6118_stored#6253, ##G_T#6118_stored#6283, ##G_T#6118_stored#6314, ##frontier#6107_alt#6195, ##frontier#6107_use_dense#6275, #G_T#6118, #G_stored#6123, #G_stored#6207, #G_stored#6237, #G_stored#6267, #G_stored#6298, #frontier#6107, #frontier_alt#6131, #unvisited_alt#6147, #unvisited_in_dense#6150, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_e093668936d34548939ee4f7206ba324

# block kernel 66
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #G_T#6118 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#6118_stored#6126 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6223 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6253 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6283 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6314 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#6107_alt#6195 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#6107_use_dense#6275 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#6123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6207 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6237 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6267 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6298 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#6131 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#6147 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#6150 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#6107 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #short_circuit#11833 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64)
# produces: ##G_T#6118_stored#6126, ##G_T#6118_stored#6223, ##G_T#6118_stored#6253, ##G_T#6118_stored#6283, ##G_T#6118_stored#6314, ##frontier#6107_alt#6195, ##frontier#6107_use_dense#6275, #G_T#6118, #G_stored#6123, #G_stored#6207, #G_stored#6237, #G_stored#6267, #G_stored#6298, #frontier#6107, #frontier_alt#6131, #unvisited_alt#6147, #unvisited_in_dense#6150, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_f68da8f8484f4278a0069ad34ba97b94_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30)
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

function kernel_f68da8f8484f4278a0069ad34ba97b94(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v29, v30)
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
    glam_results = kernel_f68da8f8484f4278a0069ad34ba97b94_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, v16, glam_s_v17, v18, v19, v20, v21, glam_s_v22, glam_s_v23, v24, v25, v26, v27, v28, v29, v30)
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
# arguments: ##frontier#6107_use_dense#6275 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#6118_stored#6126 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6223 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6253 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6283 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6314 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#6107_alt#6195 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#6118 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#6123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6207 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6237 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6267 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6298 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#6107 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#6131 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#6147 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#6150 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#6107_in_dense#6198 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#6118_stored#6126, ##G_T#6118_stored#6223, ##G_T#6118_stored#6253, ##G_T#6118_stored#6283, ##G_T#6118_stored#6314, ##frontier#6107_alt#6195, ##frontier#6107_in_dense#6198, #G_T#6118, #G_stored#6123, #G_stored#6207, #G_stored#6237, #G_stored#6267, #G_stored#6298, #frontier#6107, #frontier_alt#6131, #unvisited_alt#6147, #unvisited_in_dense#6150, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_473b52a6050b4b34bf393a1dc7bd20e7

# block kernel 68
# arguments: #frontier_stored#6119 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#6120 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_stored#6121 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_size#6122 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#6123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#6124 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_size#6125 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#6118_stored#6126 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_size#6127 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#6118_stored#6223 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6253 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6283 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6314 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#6107_alt#6195 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#6118 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#6207 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6237 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6267 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6298 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#6107 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#6131 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#6147 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#6150 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #push_pull_cost#6128 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#6129 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#6130 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#6118_stored#6126, ##G_T#6118_stored#6223, ##G_T#6118_stored#6253, ##G_T#6118_stored#6283, ##G_T#6118_stored#6314, ##frontier#6107_alt#6195, #G_T#6118, #G_stored#6123, #G_stored#6207, #G_stored#6237, #G_stored#6267, #G_stored#6298, #frontier#6107, #frontier_alt#6131, #push_pull_condition#6130, #unvisited_alt#6147, #unvisited_in_dense#6150, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_f7f60e2c1a014ae3a2e36d27e8e218d4

# block kernel 69
# arguments: #frontier_stored#6294 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##unvisited_alt#6147_size#6295 :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_stored#6296 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_size#6297 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#6298 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##unvisited_alt#6147_stored#6299 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#6107_alt#6195_size#6292 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#6107_alt#6195_size#6293 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#6118_stored#6126 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6223 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6253 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6283 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6314 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#6107_alt#6195 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#6118 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#6123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6207 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6237 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6267 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#6107 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#6131 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#6147 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#6150 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#6107_est#6300 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#6107_use_dense#6291 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#6118_stored#6126, ##G_T#6118_stored#6223, ##G_T#6118_stored#6253, ##G_T#6118_stored#6283, ##G_T#6118_stored#6314, ##frontier#6107_alt#6195, ##frontier#6107_use_dense#6291, #G_T#6118, #G_stored#6123, #G_stored#6207, #G_stored#6237, #G_stored#6267, #G_stored#6298, #frontier#6107, #frontier_alt#6131, #unvisited_alt#6147, #unvisited_in_dense#6150, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_6914e93c6b5d421ab7dfa2b3b92a5723_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34)
        v33[] := min(((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)) * max(min(v4[],v5[]),1)),(v6[] * v7[]))
        v34[] := (v33[] > (0.04 * (v6[] * v7[])))
        return v8,v9,v10,v11,v12,v13,v34,v14,v15,v16,v17,v18,v4,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32
    end
end)

function kernel_6914e93c6b5d421ab7dfa2b3b92a5723(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v29, v30, v31, v32, v33, v34)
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
    glam_results = kernel_6914e93c6b5d421ab7dfa2b3b92a5723_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, glam_s_v15, glam_s_v16, glam_s_v17, glam_s_v18, v19, v20, v21, glam_s_v22, v23, v24, v25, v26, glam_s_v27, v28, glam_s_v29, v30, v31, v32, glam_s_v33, glam_s_v34)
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
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#6147 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#6118_stored#6126 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6223 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6253 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6283 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6314 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#6118 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#6123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6207 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6237 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6267 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6298 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#6107 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#6131 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_dense#6150 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#6107_alt#6195 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ###frontier#6107_alt#6195_nnz_count#6199 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#6118_stored#6126, ##G_T#6118_stored#6223, ##G_T#6118_stored#6253, ##G_T#6118_stored#6283, ##G_T#6118_stored#6314, ##frontier#6107_alt#6195, #G_T#6118, #G_stored#6123, #G_stored#6207, #G_stored#6237, #G_stored#6267, #G_stored#6298, #frontier#6107, #frontier_alt#6131, #unvisited_alt#6147, #unvisited_in_dense#6150, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ###frontier#6107_alt#6195_nnz_count#6199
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
    Finch.@finch_kernel function kernel_4cc3309692e14efe813ceefe4dfcae27_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v30)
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

function kernel_4cc3309692e14efe813ceefe4dfcae27(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v30)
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
    glam_results = kernel_4cc3309692e14efe813ceefe4dfcae27_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, v15, glam_s_v16, v17, v18, v19, glam_s_v20, glam_s_v21, v22, v23, v24, v25, glam_s_v26, v27, v28, v30)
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
# arguments: ###frontier#6107_alt#6195_stored#6301 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#6107_alt#6195_stored#6302 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#6107_alt#6195_size#6303 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#6107_alt#6195_size#6304 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#6118_stored#6126 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6223 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6253 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6283 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6314 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#6107_alt#6195 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#6118 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#6123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6207 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6237 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6267 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6298 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#6107 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#6131 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#6147 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#6150 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#6107_use_dense#6291 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#6107_to_sparse#6305 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#6118_stored#6126, ##G_T#6118_stored#6223, ##G_T#6118_stored#6253, ##G_T#6118_stored#6283, ##G_T#6118_stored#6314, ##frontier#6107_alt#6195, ##frontier#6107_to_sparse#6305, ##frontier#6107_use_dense#6291, #G_T#6118, #G_stored#6123, #G_stored#6207, #G_stored#6237, #G_stored#6267, #G_stored#6298, #frontier#6107, #frontier_alt#6131, #unvisited_alt#6147, #unvisited_in_dense#6150, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_59c43828820e4c5395c9509a8e951285

# block kernel 72
# arguments: ##frontier#6107_alt#6195 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#6118_stored#6126 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6223 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6253 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6283 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6314 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#6107_use_dense#6291 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#6118 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#6123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6207 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6237 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6267 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6298 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#6131 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#6147 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#6150 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#6107 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#6118_stored#6126, ##G_T#6118_stored#6223, ##G_T#6118_stored#6253, ##G_T#6118_stored#6283, ##G_T#6118_stored#6314, ##frontier#6107_alt#6195, ##frontier#6107_use_dense#6291, #G_T#6118, #G_stored#6123, #G_stored#6207, #G_stored#6237, #G_stored#6267, #G_stored#6298, #frontier#6107, #frontier_alt#6131, #unvisited_alt#6147, #unvisited_in_dense#6150, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_e093668936d34548939ee4f7206ba324

# block kernel 73
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#6147 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#6118_stored#6126 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6223 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6253 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6283 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6314 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#6107_alt#6195 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#6107_use_dense#6291 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#6118 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#6123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6207 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6237 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6267 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6298 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#6131 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_dense#6150 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#6107 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#6118_stored#6126, ##G_T#6118_stored#6223, ##G_T#6118_stored#6253, ##G_T#6118_stored#6283, ##G_T#6118_stored#6314, ##frontier#6107_alt#6195, ##frontier#6107_use_dense#6291, #G_T#6118, #G_stored#6123, #G_stored#6207, #G_stored#6237, #G_stored#6267, #G_stored#6298, #frontier#6107, #frontier_alt#6131, #unvisited_alt#6147, #unvisited_in_dense#6150, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_8b2fc4e194d74059adb98ad8de2ea79b_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v30)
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

function kernel_8b2fc4e194d74059adb98ad8de2ea79b(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v30)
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
    glam_results = kernel_8b2fc4e194d74059adb98ad8de2ea79b_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, v16, glam_s_v17, v18, v19, v20, glam_s_v21, glam_s_v22, v23, v24, v25, v26, v27, v28, v30)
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
# arguments: ##frontier#6107_use_dense#6291 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#6118_stored#6126 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6223 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6253 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6283 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6314 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#6107_alt#6195 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#6118 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#6123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6207 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6237 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6267 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6298 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#6107 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#6131 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#6147 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#6150 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#6107_in_dense#6198 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#6118_stored#6126, ##G_T#6118_stored#6223, ##G_T#6118_stored#6253, ##G_T#6118_stored#6283, ##G_T#6118_stored#6314, ##frontier#6107_alt#6195, ##frontier#6107_in_dense#6198, #G_T#6118, #G_stored#6123, #G_stored#6207, #G_stored#6237, #G_stored#6267, #G_stored#6298, #frontier#6107, #frontier_alt#6131, #unvisited_alt#6147, #unvisited_in_dense#6150, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_473b52a6050b4b34bf393a1dc7bd20e7

# block kernel 75
# arguments: #frontier_stored#6309 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##unvisited_alt#6147_size#6310 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#6118_size#6311 :: FiberTensorFType(ElementLevelFType(fv=0)), ##unvisited_alt#6147_stored#6312 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_stored#6313 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6314 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_size#6315 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#6107_alt#6195_size#6307 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#6107_alt#6195_size#6308 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#6118_stored#6126 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6223 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6253 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6283 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#6107_alt#6195 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#6118 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#6123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6207 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6237 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6267 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6298 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#6107 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#6131 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#6147 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#6150 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#6107_est#6316 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#6107_use_dense#6306 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#6118_stored#6126, ##G_T#6118_stored#6223, ##G_T#6118_stored#6253, ##G_T#6118_stored#6283, ##G_T#6118_stored#6314, ##frontier#6107_alt#6195, ##frontier#6107_use_dense#6306, #G_T#6118, #G_stored#6123, #G_stored#6207, #G_stored#6237, #G_stored#6267, #G_stored#6298, #frontier#6107, #frontier_alt#6131, #unvisited_alt#6147, #unvisited_in_dense#6150, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_293a58641104406b992246cb553fb321_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35)
        v34[] := min(((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)) * max(min(min(v4[],v5[]),(v6[] / max(max(v4[],v5[]),1))),1)),(v7[] * v8[]))
        v35[] := (v34[] > (0.04 * (v7[] * v8[])))
        return v9,v10,v11,v12,v5,v13,v35,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33
    end
end)

function kernel_293a58641104406b992246cb553fb321(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v29, v30, v31, v32, v33, v34, v35)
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
    glam_results = kernel_293a58641104406b992246cb553fb321_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, glam_s_v15, glam_s_v16, glam_s_v17, glam_s_v18, glam_s_v19, v20, v21, v22, glam_s_v23, v24, v25, v26, v27, glam_s_v28, v29, glam_s_v30, v31, v32, v33, glam_s_v34, glam_s_v35)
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
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #G_T#6118 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#6147 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#6118_stored#6126 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6223 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6253 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6283 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6314 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6207 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6237 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6267 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6298 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#6107 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#6131 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_dense#6150 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#6107_alt#6195 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ###frontier#6107_alt#6195_nnz_count#6199 :: FiberTensorFType(ElementLevelFType(fv=0)), #short_circuit#12899 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64)
# produces: ##G_T#6118_stored#6126, ##G_T#6118_stored#6223, ##G_T#6118_stored#6253, ##G_T#6118_stored#6283, ##G_T#6118_stored#6314, ##frontier#6107_alt#6195, #G_T#6118, #G_stored#6123, #G_stored#6207, #G_stored#6237, #G_stored#6267, #G_stored#6298, #frontier#6107, #frontier_alt#6131, #unvisited_alt#6147, #unvisited_in_dense#6150, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ###frontier#6107_alt#6195_nnz_count#6199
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
    Finch.@finch_kernel function kernel_f41f735ac7254cb7af2b5b4e627ecf37_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30)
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

function kernel_f41f735ac7254cb7af2b5b4e627ecf37(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v29, v30)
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
    glam_results = kernel_f41f735ac7254cb7af2b5b4e627ecf37_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, glam_s_v15, v16, v17, v18, v19, glam_s_v20, glam_s_v21, v22, v23, v24, v25, glam_s_v26, v27, v28, v29, v30)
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
# arguments: ###frontier#6107_alt#6195_stored#6317 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#6107_alt#6195_stored#6318 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#6107_alt#6195_size#6319 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#6107_alt#6195_size#6320 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#6118_stored#6126 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6223 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6253 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6283 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6314 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#6107_alt#6195 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#6118 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#6123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6207 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6237 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6267 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6298 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#6107 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#6131 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#6147 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#6150 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#6107_use_dense#6306 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#6107_to_sparse#6321 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#6118_stored#6126, ##G_T#6118_stored#6223, ##G_T#6118_stored#6253, ##G_T#6118_stored#6283, ##G_T#6118_stored#6314, ##frontier#6107_alt#6195, ##frontier#6107_to_sparse#6321, ##frontier#6107_use_dense#6306, #G_T#6118, #G_stored#6123, #G_stored#6207, #G_stored#6237, #G_stored#6267, #G_stored#6298, #frontier#6107, #frontier_alt#6131, #unvisited_alt#6147, #unvisited_in_dense#6150, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_59c43828820e4c5395c9509a8e951285

# block kernel 78
# arguments: ##frontier#6107_alt#6195 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#6118_stored#6126 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6223 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6253 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6283 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6314 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#6107_use_dense#6306 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#6118 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#6123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6207 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6237 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6267 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6298 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#6131 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#6147 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#6150 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#6107 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#6118_stored#6126, ##G_T#6118_stored#6223, ##G_T#6118_stored#6253, ##G_T#6118_stored#6283, ##G_T#6118_stored#6314, ##frontier#6107_alt#6195, ##frontier#6107_use_dense#6306, #G_T#6118, #G_stored#6123, #G_stored#6207, #G_stored#6237, #G_stored#6267, #G_stored#6298, #frontier#6107, #frontier_alt#6131, #unvisited_alt#6147, #unvisited_in_dense#6150, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_e093668936d34548939ee4f7206ba324

# block kernel 79
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #G_T#6118 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#6147 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#6118_stored#6126 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6223 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6253 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6283 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6314 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#6107_alt#6195 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#6107_use_dense#6306 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#6123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6207 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6237 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6267 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6298 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#6131 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_dense#6150 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#6107 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #short_circuit#12986 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64)
# produces: ##G_T#6118_stored#6126, ##G_T#6118_stored#6223, ##G_T#6118_stored#6253, ##G_T#6118_stored#6283, ##G_T#6118_stored#6314, ##frontier#6107_alt#6195, ##frontier#6107_use_dense#6306, #G_T#6118, #G_stored#6123, #G_stored#6207, #G_stored#6237, #G_stored#6267, #G_stored#6298, #frontier#6107, #frontier_alt#6131, #unvisited_alt#6147, #unvisited_in_dense#6150, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_e482b1598c5143bcae3311c31e85a738_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30)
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

function kernel_e482b1598c5143bcae3311c31e85a738(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v29, v30)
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
    glam_results = kernel_e482b1598c5143bcae3311c31e85a738_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, glam_s_v16, v17, v18, v19, v20, glam_s_v21, glam_s_v22, v23, v24, v25, v26, v27, v28, v29, v30)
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
# arguments: ##frontier#6107_use_dense#6306 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#6118_stored#6126 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6223 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6253 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6283 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6314 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#6107_alt#6195 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#6118 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#6123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6207 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6237 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6267 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6298 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#6107 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#6131 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#6147 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#6150 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#6107_in_dense#6198 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#6118_stored#6126, ##G_T#6118_stored#6223, ##G_T#6118_stored#6253, ##G_T#6118_stored#6283, ##G_T#6118_stored#6314, ##frontier#6107_alt#6195, ##frontier#6107_in_dense#6198, #G_T#6118, #G_stored#6123, #G_stored#6207, #G_stored#6237, #G_stored#6267, #G_stored#6298, #frontier#6107, #frontier_alt#6131, #unvisited_alt#6147, #unvisited_in_dense#6150, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_473b52a6050b4b34bf393a1dc7bd20e7

# block kernel 81
# arguments: ##frontier#6107_stored#6139 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#6107_stored#6140 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#6131_size#6137 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier_alt#6131_size#6138 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#6118_stored#6126 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6223 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6253 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6283 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6314 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#6107_alt#6195 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#6107_in_dense#6198 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#6118 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#6123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6207 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6237 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6267 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6298 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#6107 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#6131 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#6147 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#6150 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_est#6141 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_use_dense#6136 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#6118_stored#6126, ##G_T#6118_stored#6223, ##G_T#6118_stored#6253, ##G_T#6118_stored#6283, ##G_T#6118_stored#6314, ##frontier#6107_alt#6195, ##frontier#6107_in_dense#6198, #G_T#6118, #G_stored#6123, #G_stored#6207, #G_stored#6237, #G_stored#6267, #G_stored#6298, #frontier#6107, #frontier_alt#6131, #frontier_use_dense#6136, #unvisited_alt#6147, #unvisited_in_dense#6150, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_0c3c8a5942a14d6e8ee9be1066339cd4_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32)
        v31[] := min((max(v0[],1) * max(v1[],1)),(v2[] * v3[]))
        v32[] := (v31[] > (0.04 * (v2[] * v3[])))
        return v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v32,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30
    end
end)

function kernel_0c3c8a5942a14d6e8ee9be1066339cd4(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v29, v30, v31, v32)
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
    glam_results = kernel_0c3c8a5942a14d6e8ee9be1066339cd4_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, v9, glam_s_v10, v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, glam_s_v16, v17, v18, v19, glam_s_v20, v21, v22, v23, v24, glam_s_v25, v26, glam_s_v27, v28, v29, v30, glam_s_v31, glam_s_v32)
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
# arguments: ##frontier#6107_alt#6195 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#6118_stored#6126 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6223 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6253 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6283 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6314 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#6107_in_dense#6198 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#6118 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#6123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6207 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6237 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6267 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6298 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#6107 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#6147 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#6150 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#6131 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier_alt#6131_nnz_count#6135 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#6118_stored#6126, ##G_T#6118_stored#6223, ##G_T#6118_stored#6253, ##G_T#6118_stored#6283, ##G_T#6118_stored#6314, ##frontier#6107_alt#6195, ##frontier#6107_in_dense#6198, #G_T#6118, #G_stored#6123, #G_stored#6207, #G_stored#6237, #G_stored#6267, #G_stored#6298, #frontier#6107, #frontier_alt#6131, #unvisited_alt#6147, #unvisited_in_dense#6150, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ##frontier_alt#6131_nnz_count#6135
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
    Finch.@finch_kernel function kernel_8fe49290b4c24a19a2e41808ac30c0e6_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29)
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

function kernel_8fe49290b4c24a19a2e41808ac30c0e6(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v29)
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
    glam_results = kernel_8fe49290b4c24a19a2e41808ac30c0e6_scalars(v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, glam_s_v15, v16, v17, v18, v19, glam_s_v20, v21, glam_s_v22, v23, v24, v25, v26, glam_s_v27, v28, v29)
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
# arguments: ##frontier_alt#6131_stored#6142 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#6131_stored#6143 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#6131_size#6144 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier_alt#6131_size#6145 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#6118_stored#6126 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6223 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6253 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6283 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6314 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#6107_alt#6195 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#6107_in_dense#6198 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#6118 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#6123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6207 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6237 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6267 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6298 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#6107 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#6131 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#6147 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#6150 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_use_dense#6136 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_to_sparse#6146 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#6118_stored#6126, ##G_T#6118_stored#6223, ##G_T#6118_stored#6253, ##G_T#6118_stored#6283, ##G_T#6118_stored#6314, ##frontier#6107_alt#6195, ##frontier#6107_in_dense#6198, #G_T#6118, #G_stored#6123, #G_stored#6207, #G_stored#6237, #G_stored#6267, #G_stored#6298, #frontier#6107, #frontier_alt#6131, #frontier_to_sparse#6146, #frontier_use_dense#6136, #unvisited_alt#6147, #unvisited_in_dense#6150, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_0ef54d8c1bfe4809876d982317a72365_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32)
        v31[] := ((v0[] * v1[]) > (0.04 * (v2[] * v3[])))
        v32 .= false
        v32[] <<Finch.initwrite(false)>>= !(v31[])
        return v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v32,v31,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30
    end
end)

function kernel_0ef54d8c1bfe4809876d982317a72365(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v29, v30, v31, v32)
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
    glam_results = kernel_0ef54d8c1bfe4809876d982317a72365_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, v9, glam_s_v10, v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, glam_s_v16, v17, v18, v19, glam_s_v20, v21, v22, v23, v24, glam_s_v25, v26, glam_s_v27, v28, v29, v30, glam_s_v31, glam_s_v32)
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
# arguments: ##frontier#6107_alt#6195 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#6118_stored#6126 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6223 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6253 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6283 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6314 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#6107_in_dense#6198 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#6118 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#6123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6207 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6237 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6267 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6298 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#6107 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#6131 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_use_dense#6136 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#6147 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#6150 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#6118_stored#6126, ##G_T#6118_stored#6223, ##G_T#6118_stored#6253, ##G_T#6118_stored#6283, ##G_T#6118_stored#6314, ##frontier#6107_alt#6195, ##frontier#6107_in_dense#6198, #G_T#6118, #G_stored#6123, #G_stored#6207, #G_stored#6237, #G_stored#6267, #G_stored#6298, #frontier#6107, #frontier_alt#6131, #frontier_use_dense#6136, #unvisited_alt#6147, #unvisited_in_dense#6150, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_f3eea4af22724ef0858a35a315fd9804_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29)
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

function kernel_f3eea4af22724ef0858a35a315fd9804(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v29)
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
    glam_results = kernel_f3eea4af22724ef0858a35a315fd9804_scalars(v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, glam_s_v15, v16, glam_s_v17, v18, v19, v20, v21, glam_s_v22, glam_s_v23, v24, v25, v26, v27, v28, v29)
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
# arguments: ##frontier#6107_alt#6195 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#6118_stored#6126 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6223 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6253 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6283 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6314 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#6107_in_dense#6198 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#6118 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#6123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6207 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6237 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6267 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6298 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#6107 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#6131 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_use_dense#6136 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#6147 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#6150 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#6118_stored#6126, ##G_T#6118_stored#6223, ##G_T#6118_stored#6253, ##G_T#6118_stored#6283, ##G_T#6118_stored#6314, ##frontier#6107_alt#6195, ##frontier#6107_in_dense#6198, #G_T#6118, #G_stored#6123, #G_stored#6207, #G_stored#6237, #G_stored#6267, #G_stored#6298, #frontier#6107, #frontier_alt#6131, #frontier_use_dense#6136, #unvisited_alt#6147, #unvisited_in_dense#6150, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_f3eea4af22724ef0858a35a315fd9804

# block kernel 86
# arguments: ##frontier#6107_stored#6139 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#6107_stored#6140 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#6131_size#6137 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier_alt#6131_size#6138 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#6118_stored#6126 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6223 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6253 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6283 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6314 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#6107_alt#6195 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#6107_in_dense#6198 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#6118 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#6123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6207 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6237 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6267 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6298 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#6107 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#6131 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#6147 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#6150 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_est#6141 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_use_dense#6136 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#6118_stored#6126, ##G_T#6118_stored#6223, ##G_T#6118_stored#6253, ##G_T#6118_stored#6283, ##G_T#6118_stored#6314, ##frontier#6107_alt#6195, ##frontier#6107_in_dense#6198, #G_T#6118, #G_stored#6123, #G_stored#6207, #G_stored#6237, #G_stored#6267, #G_stored#6298, #frontier#6107, #frontier_alt#6131, #frontier_use_dense#6136, #unvisited_alt#6147, #unvisited_in_dense#6150, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_0c3c8a5942a14d6e8ee9be1066339cd4

# block kernel 87
# arguments: #frontier#6107 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#6118_stored#6126 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6223 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6253 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6283 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6314 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#6107_alt#6195 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#6107_in_dense#6198 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#6118 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#6123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6207 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6237 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6267 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6298 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_alt#6147 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#6150 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#6131 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier_alt#6131_nnz_count#6135 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#6118_stored#6126, ##G_T#6118_stored#6223, ##G_T#6118_stored#6253, ##G_T#6118_stored#6283, ##G_T#6118_stored#6314, ##frontier#6107_alt#6195, ##frontier#6107_in_dense#6198, #G_T#6118, #G_stored#6123, #G_stored#6207, #G_stored#6237, #G_stored#6267, #G_stored#6298, #frontier#6107, #frontier_alt#6131, #unvisited_alt#6147, #unvisited_in_dense#6150, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ##frontier_alt#6131_nnz_count#6135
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
    Finch.@finch_kernel function kernel_8c48a3c7cbc442338da3cf7ca3ff7d61_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29)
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

function kernel_8c48a3c7cbc442338da3cf7ca3ff7d61(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v29)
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
    glam_results = kernel_8c48a3c7cbc442338da3cf7ca3ff7d61_scalars(v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, glam_s_v15, v16, v17, v18, v19, glam_s_v20, v21, glam_s_v22, v23, v24, v25, v26, glam_s_v27, v28, v29)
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
# arguments: ##frontier_alt#6131_stored#6142 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#6131_stored#6143 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#6131_size#6144 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier_alt#6131_size#6145 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#6118_stored#6126 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6223 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6253 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6283 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6314 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#6107_alt#6195 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#6107_in_dense#6198 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#6118 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#6123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6207 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6237 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6267 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6298 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#6107 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#6131 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#6147 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#6150 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_use_dense#6136 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_to_sparse#6146 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#6118_stored#6126, ##G_T#6118_stored#6223, ##G_T#6118_stored#6253, ##G_T#6118_stored#6283, ##G_T#6118_stored#6314, ##frontier#6107_alt#6195, ##frontier#6107_in_dense#6198, #G_T#6118, #G_stored#6123, #G_stored#6207, #G_stored#6237, #G_stored#6267, #G_stored#6298, #frontier#6107, #frontier_alt#6131, #frontier_to_sparse#6146, #frontier_use_dense#6136, #unvisited_alt#6147, #unvisited_in_dense#6150, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_0ef54d8c1bfe4809876d982317a72365

# block kernel 89
# arguments: #frontier_alt#6131 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#6118_stored#6126 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6223 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6253 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6283 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6314 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#6107_alt#6195 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#6107_in_dense#6198 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#6118 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#6123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6207 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6237 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6267 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6298 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#6107 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_use_dense#6136 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#6147 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#6150 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#6118_stored#6126, ##G_T#6118_stored#6223, ##G_T#6118_stored#6253, ##G_T#6118_stored#6283, ##G_T#6118_stored#6314, ##frontier#6107_alt#6195, ##frontier#6107_in_dense#6198, #G_T#6118, #G_stored#6123, #G_stored#6207, #G_stored#6237, #G_stored#6267, #G_stored#6298, #frontier#6107, #frontier_alt#6131, #frontier_use_dense#6136, #unvisited_alt#6147, #unvisited_in_dense#6150, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_a3feea1cbcfe4830936716c74074b85a_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29)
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

function kernel_a3feea1cbcfe4830936716c74074b85a(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v29)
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
    glam_results = kernel_a3feea1cbcfe4830936716c74074b85a_scalars(v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, glam_s_v15, v16, glam_s_v17, v18, v19, v20, v21, glam_s_v22, glam_s_v23, v24, v25, v26, v27, v28, v29)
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
# arguments: #frontier#6107 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#6118_stored#6126 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6223 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6253 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6283 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6314 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#6107_alt#6195 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#6107_in_dense#6198 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#6118 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#6123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6207 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6237 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6267 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6298 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#6131 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_use_dense#6136 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#6147 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#6150 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#6118_stored#6126, ##G_T#6118_stored#6223, ##G_T#6118_stored#6253, ##G_T#6118_stored#6283, ##G_T#6118_stored#6314, ##frontier#6107_alt#6195, ##frontier#6107_in_dense#6198, #G_T#6118, #G_stored#6123, #G_stored#6207, #G_stored#6237, #G_stored#6267, #G_stored#6298, #frontier#6107, #frontier_alt#6131, #frontier_use_dense#6136, #unvisited_alt#6147, #unvisited_in_dense#6150, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_d8c83f2c43de4e2798d5fd7c3c609c04_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29)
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

function kernel_d8c83f2c43de4e2798d5fd7c3c609c04(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v29)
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
    glam_results = kernel_d8c83f2c43de4e2798d5fd7c3c609c04_scalars(v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, glam_s_v15, v16, glam_s_v17, v18, v19, v20, v21, glam_s_v22, glam_s_v23, v24, v25, v26, v27, v28, v29)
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
# arguments: #frontier_use_dense#6136 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#6118_stored#6126 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6223 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6253 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6283 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6314 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#6107_alt#6195 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#6107_in_dense#6198 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#6118 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#6123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6207 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6237 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6267 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6298 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#6107 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#6131 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#6147 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#6150 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_in_dense#6134 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#6118_stored#6126, ##G_T#6118_stored#6223, ##G_T#6118_stored#6253, ##G_T#6118_stored#6283, ##G_T#6118_stored#6314, ##frontier#6107_alt#6195, ##frontier#6107_in_dense#6198, #G_T#6118, #G_stored#6123, #G_stored#6207, #G_stored#6237, #G_stored#6267, #G_stored#6298, #frontier#6107, #frontier_alt#6131, #frontier_in_dense#6134, #frontier_use_dense#6136, #unvisited_alt#6147, #unvisited_in_dense#6150, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_cb0fcc6f8623466f8f18f06bc12d52a7_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28)
        v28 .= false
        v28[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v28,v0,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27
    end
end)

function kernel_cb0fcc6f8623466f8f18f06bc12d52a7(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28)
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
    glam_results = kernel_cb0fcc6f8623466f8f18f06bc12d52a7_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, v15, v16, glam_s_v17, v18, v19, v20, v21, glam_s_v22, v23, glam_s_v24, v25, v26, v27, glam_s_v28)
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
# arguments: #frontier_alt#6131 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#6118_stored#6126 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6223 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6253 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6283 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6314 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#6107_alt#6195 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#6107_in_dense#6198 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#6118 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#6123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6207 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6237 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6267 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6298 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#6107 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_in_dense#6134 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#6147 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#6150 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nonempty :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#6118_stored#6126, ##G_T#6118_stored#6223, ##G_T#6118_stored#6253, ##G_T#6118_stored#6283, ##G_T#6118_stored#6314, ##frontier#6107_alt#6195, ##frontier#6107_in_dense#6198, #G_T#6118, #G_stored#6123, #G_stored#6207, #G_stored#6237, #G_stored#6267, #G_stored#6298, #frontier#6107, #frontier_alt#6131, #frontier_in_dense#6134, #unvisited_alt#6147, #unvisited_in_dense#6150, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_7a4019c93afe402c9a00b3de42d14b47_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30)
        v28 .= false
        for v56 = 1:v29
            for v57 = 1:v30
                v28[] |= (v0[v57,v56] > 0.0)
            end
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v0,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v28,v25,v26,v27
    end
end)

function kernel_7a4019c93afe402c9a00b3de42d14b47(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v29, v30)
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
    glam_results = kernel_7a4019c93afe402c9a00b3de42d14b47_scalars(v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, glam_s_v15, v16, glam_s_v17, v18, v19, v20, v21, glam_s_v22, v23, glam_s_v24, v25, v26, v27, glam_s_v28, v29, v30)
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
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#6118_stored#6126 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6223 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6253 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6283 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6118_stored#6314 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#6107_alt#6195 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#6107_in_dense#6198 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#6118 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#6123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6207 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6237 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6267 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#6298 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#6107 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#6131 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_in_dense#6134 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#6147 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#6150 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nonempty :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#6118_stored#6126, ##G_T#6118_stored#6223, ##G_T#6118_stored#6253, ##G_T#6118_stored#6283, ##G_T#6118_stored#6314, ##frontier#6107_alt#6195, ##frontier#6107_in_dense#6198, #G_T#6118, #G_stored#6123, #G_stored#6207, #G_stored#6237, #G_stored#6267, #G_stored#6298, #frontier#6107, #frontier_alt#6131, #frontier_in_dense#6134, #unvisited_alt#6147, #unvisited_in_dense#6150, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_4e4c886d8c254b3a87713ea28c17d555_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30)
        v28 .= false
        for v56 = 1:v29
            for v57 = 1:v30
                v28[] |= (v0[v57,v56] > 0.0)
            end
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v0,v24,v28,v25,v26,v27
    end
end)

function kernel_4e4c886d8c254b3a87713ea28c17d555(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v29, v30)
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
    glam_results = kernel_4e4c886d8c254b3a87713ea28c17d555_scalars(v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, v15, glam_s_v16, v17, glam_s_v18, v19, v20, v21, v22, glam_s_v23, glam_s_v24, v25, v26, v27, glam_s_v28, v29, v30)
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
# arguments: #unvisited_in_dense#6150 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#6107_in_dense#6198 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_alt#6194 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#6107_in_dense#6198, #unvisited_in_alt#6194, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_add5591c92594ac6bddefea334992afa_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v10 .= false
        v10[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v10,v2,v3,v4,v5,v6,v7,v8,v9
    end
end)

function kernel_add5591c92594ac6bddefea334992afa(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{false, Bool}(glam_scalar_value(v1))
    glam_s_v6 = Finch.Scalar{0, Int64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0, Int64}(glam_scalar_value(v7))
    glam_s_v10 = Finch.Scalar{false, Bool}(glam_scalar_value(v10))
    glam_results = kernel_add5591c92594ac6bddefea334992afa_scalars(glam_s_v0, glam_s_v1, v2, v3, v4, v5, glam_s_v6, glam_s_v7, v8, v9, glam_s_v10)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v10, glam_s_v10)
    return map(x -> x === glam_s_v10 ? v10 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 95
# arguments: bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #condition#6115 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #condition#6115, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_d3a9507b710d450d91ee0a0449f40ef5_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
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

function kernel_d3a9507b710d450d91ee0a0449f40ef5(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10)
    glam_s_v1 = Finch.Scalar{0, Int64}(glam_scalar_value(v1))
    glam_s_v5 = Finch.Scalar{0, Int64}(glam_scalar_value(v5))
    glam_s_v8 = Finch.Scalar{false, Bool}(glam_scalar_value(v8))
    glam_results = kernel_d3a9507b710d450d91ee0a0449f40ef5_scalars(v0, glam_s_v1, v2, v3, v4, glam_s_v5, v6, v7, glam_s_v8, v9, v10)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v8, glam_s_v8)
    return map(x -> x === glam_s_v8 ? v8 : x === glam_s_v5 ? v5 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 96
# arguments: #W_alt#6322 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #condition#6115 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#6325 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #W_alt#6322, #W_in_dense#6325, #condition#6115, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_17e0f9c69af64d5b8d1cca47e011e452_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v10[] := false
        return v0,v10,v1,v2,v3,v4,v5,v6,v7,v8,v9
    end
end)

function kernel_17e0f9c69af64d5b8d1cca47e011e452(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10)
    glam_s_v1 = Finch.Scalar{false, Bool}(glam_scalar_value(v1))
    glam_s_v6 = Finch.Scalar{0, Int64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0, Int64}(glam_scalar_value(v7))
    glam_s_v10 = Finch.Scalar{false, Bool}(glam_scalar_value(v10))
    glam_results = kernel_17e0f9c69af64d5b8d1cca47e011e452_scalars(v0, glam_s_v1, v2, v3, v4, v5, glam_s_v6, glam_s_v7, v8, v9, glam_s_v10)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v10, glam_s_v10)
    return map(x -> x === glam_s_v10 ? v10 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 97
# arguments: #W_alt#6322 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#6325 :: FiberTensorFType(ElementLevelFType(fv=False)), #condition#6115 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#6338 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_in_dense#6341 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #W_alt#6322, #W_in_dense#6325, #condition#6115, #upd_alt#6338, #upd_in_dense#6341, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_fc54df0d04b447d5a45dc820d768f880_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12[] := false
        return v0,v1,v2,v3,v12,v4,v5,v6,v7,v8,v9,v10,v11
    end
end)

function kernel_fc54df0d04b447d5a45dc820d768f880(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12)
    glam_s_v1 = Finch.Scalar{false, Bool}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v12 = Finch.Scalar{false, Bool}(glam_scalar_value(v12))
    glam_results = kernel_fc54df0d04b447d5a45dc820d768f880_scalars(v0, glam_s_v1, glam_s_v2, v3, v4, v5, v6, v7, glam_s_v8, glam_s_v9, v10, v11, glam_s_v12)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v12, glam_s_v12)
    return map(x -> x === glam_s_v12 ? v12 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 98
# arguments: d :: FiberTensorFType(ElementLevelFType(fv=0)), #H_slice#6101 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), #H_size#6102 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#6103 :: FiberTensorFType(ElementLevelFType(fv=0)), #W_alt#6322 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_alt#6338 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #init_arg#6116 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #H_size#6102, #H_size#6103, #H_slice#6101, #W_alt#6322, #upd_alt#6338, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_f7ce1d39631a4921959cc6c6cee64681_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v17,v18)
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

function kernel_f7ce1d39631a4921959cc6c6cee64681(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v17, v18)
    glam_s_v0 = Finch.Scalar{0, Int64}(glam_scalar_value(v0))
    glam_s_v3 = Finch.Scalar{0, Int64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0, Int64}(glam_scalar_value(v4))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_results = kernel_f7ce1d39631a4921959cc6c6cee64681_scalars(glam_s_v0, v1, v2, glam_s_v3, glam_s_v4, v5, v6, v7, v8, v9, glam_s_v10, v11, v12, glam_s_v13, v17, v18)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v13, glam_s_v13)
    return map(x -> x === glam_s_v13 ? v13 : x === glam_s_v10 ? v10 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 99
# arguments: ##H_slice#6101_stored#6330 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##H_slice#6101_stored#6331 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##W_alt#6322_size#6328 :: FiberTensorFType(ElementLevelFType(fv=0)), ##W_alt#6322_size#6329 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#6102 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#6103 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_slice#6101 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #W_alt#6322 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_alt#6338 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #W_est#6332 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #W_use_dense#6327 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #H_size#6102, #H_size#6103, #H_slice#6101, #W_alt#6322, #W_use_dense#6327, #upd_alt#6338, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_e2fcf597bea742dda39983d8236b048b_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v17[] := min((v0[] * v1[]),(v2[] * v3[]))
        v18[] := (v17[] > (0.04 * (v2[] * v3[])))
        return v4,v5,v6,v7,v18,v8,v9,v10,v11,v12,v13,v14,v15,v16
    end
end)

function kernel_e2fcf597bea742dda39983d8236b048b(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18)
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
    glam_results = kernel_e2fcf597bea742dda39983d8236b048b_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, v7, v8, v9, v10, v11, v12, glam_s_v13, glam_s_v14, v15, v16, glam_s_v17, glam_s_v18)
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
# arguments: #H_slice#6101 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #H_size#6102 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#6103 :: FiberTensorFType(ElementLevelFType(fv=0)), #upd_alt#6338 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #W_alt#6322 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##W_alt#6322_nnz_count#6326 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #H_size#6102, #H_size#6103, #W_alt#6322, #upd_alt#6338, G, H, W, bc_update, d, nS0, paths, upd, ##W_alt#6322_nnz_count#6326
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
    Finch.@finch_kernel function kernel_46a69bbd8da94a42a99c75f3c9412b10_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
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

function kernel_46a69bbd8da94a42a99c75f3c9412b10(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15)
    glam_s_v3 = Finch.Scalar{0, Int64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0, Int64}(glam_scalar_value(v4))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_results = kernel_46a69bbd8da94a42a99c75f3c9412b10_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, v5, v6, v7, v8, glam_s_v9, glam_s_v10, v11, v12, glam_s_v13, v14, v15)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v13, glam_s_v13)
    return map(x -> x === glam_s_v13 ? v13 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 101
# arguments: ##W_alt#6322_stored#6333 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##W_alt#6322_stored#6334 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##W_alt#6322_size#6335 :: FiberTensorFType(ElementLevelFType(fv=0)), ##W_alt#6322_size#6336 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#6102 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#6103 :: FiberTensorFType(ElementLevelFType(fv=0)), #W_alt#6322 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_alt#6338 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #W_use_dense#6327 :: FiberTensorFType(ElementLevelFType(fv=False)), #W_to_sparse#6337 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #H_size#6102, #H_size#6103, #W_alt#6322, #W_to_sparse#6337, #W_use_dense#6327, #upd_alt#6338, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_597be9aabf7e40b0ba0b741f245b6729_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v16[] := ((v0[] * v1[]) > (0.04 * (v2[] * v3[])))
        v17 .= false
        v17[] <<Finch.initwrite(false)>>= !(v16[])
        return v4,v5,v6,v17,v16,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

function kernel_597be9aabf7e40b0ba0b741f245b6729(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17)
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
    glam_results = kernel_597be9aabf7e40b0ba0b741f245b6729_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, v7, v8, v9, v10, v11, glam_s_v12, glam_s_v13, v14, v15, glam_s_v16, glam_s_v17)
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
# arguments: #W_alt#6322 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #H_size#6102 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#6103 :: FiberTensorFType(ElementLevelFType(fv=0)), #W_use_dense#6327 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#6338 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: #H_size#6102, #H_size#6103, #W_alt#6322, #W_use_dense#6327, #upd_alt#6338, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_e29bf20a491446dc9430e2a99c1b31d9_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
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

function kernel_e29bf20a491446dc9430e2a99c1b31d9(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14)
    glam_s_v1 = Finch.Scalar{0, Int64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_results = kernel_e29bf20a491446dc9430e2a99c1b31d9_scalars(v0, glam_s_v1, glam_s_v2, glam_s_v3, v4, v5, v6, v7, glam_s_v8, glam_s_v9, v10, v11, v12, v13, v14)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    return map(x -> x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 103
# arguments: #H_slice#6101 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #H_size#6102 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#6103 :: FiberTensorFType(ElementLevelFType(fv=0)), #W_alt#6322 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_use_dense#6327 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#6338 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: #H_size#6102, #H_size#6103, #W_alt#6322, #W_use_dense#6327, #upd_alt#6338, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_d4f13c75406b4a56b539115a87010d5c_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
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

function kernel_d4f13c75406b4a56b539115a87010d5c(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15)
    glam_s_v3 = Finch.Scalar{0, Int64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0, Int64}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_results = kernel_d4f13c75406b4a56b539115a87010d5c_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, v5, glam_s_v6, v7, v8, v9, glam_s_v10, glam_s_v11, v12, v13, v14, v15)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    return map(x -> x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v6 ? v6 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 104
# arguments: #W_use_dense#6327 :: FiberTensorFType(ElementLevelFType(fv=False)), #H_size#6102 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#6103 :: FiberTensorFType(ElementLevelFType(fv=0)), #W_alt#6322 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_alt#6338 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#6325 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #H_size#6102, #H_size#6103, #W_alt#6322, #W_in_dense#6325, #W_use_dense#6327, #upd_alt#6338, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_dd51cc3847814c0ebfbc652cd92472da_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v13,v0,v4,v5,v6,v7,v8,v9,v10,v11,v12
    end
end)

function kernel_dd51cc3847814c0ebfbc652cd92472da(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0, Int64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v13 = Finch.Scalar{false, Bool}(glam_scalar_value(v13))
    glam_results = kernel_dd51cc3847814c0ebfbc652cd92472da_scalars(glam_s_v0, glam_s_v1, glam_s_v2, v3, v4, v5, v6, v7, v8, glam_s_v9, glam_s_v10, v11, v12, glam_s_v13)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v13, glam_s_v13)
    return map(x -> x === glam_s_v13 ? v13 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 105
# arguments: d :: FiberTensorFType(ElementLevelFType(fv=0)), #H_slice#6104 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), #W_alt#6322 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#6325 :: FiberTensorFType(ElementLevelFType(fv=False)), #W_use_dense#6327 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#6338 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #init_arg#6117 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #H_slice#6104, #W_alt#6322, #W_in_dense#6325, #W_use_dense#6327, #upd_alt#6338, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_32feb9b5dbb943998c1f01aff1ba2f00_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v17,v18)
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

function kernel_32feb9b5dbb943998c1f01aff1ba2f00(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v17, v18)
    glam_s_v0 = Finch.Scalar{0, Int64}(glam_scalar_value(v0))
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_results = kernel_32feb9b5dbb943998c1f01aff1ba2f00_scalars(glam_s_v0, v1, v2, v3, glam_s_v4, glam_s_v5, v6, v7, v8, v9, glam_s_v10, v11, v12, glam_s_v13, v17, v18)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v13, glam_s_v13)
    return map(x -> x === glam_s_v13 ? v13 : x === glam_s_v10 ? v10 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 106
# arguments: ##H_slice#6104_stored#6346 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##H_slice#6104_stored#6347 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##upd_alt#6338_size#6344 :: FiberTensorFType(ElementLevelFType(fv=0)), ##upd_alt#6338_size#6345 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_slice#6104 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #W_alt#6322 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#6325 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#6338 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_est#6348 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #upd_use_dense#6343 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #H_slice#6104, #W_alt#6322, #W_in_dense#6325, #upd_alt#6338, #upd_use_dense#6343, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_36e60bd195af479f8a026716669e26fb_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v16[] := min((v0[] * v1[]),(v2[] * v3[]))
        v17[] := (v16[] > (0.04 * (v2[] * v3[])))
        return v4,v5,v6,v7,v17,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

function kernel_36e60bd195af479f8a026716669e26fb(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0, Int64}(glam_scalar_value(v3))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_s_v16 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v16))
    glam_s_v17 = Finch.Scalar{false, Bool}(glam_scalar_value(v17))
    glam_results = kernel_36e60bd195af479f8a026716669e26fb_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, v4, v5, glam_s_v6, v7, v8, v9, v10, v11, glam_s_v12, glam_s_v13, v14, v15, glam_s_v16, glam_s_v17)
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
# arguments: #H_slice#6104 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #W_alt#6322 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#6325 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_alt#6338 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##upd_alt#6338_nnz_count#6342 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #W_alt#6322, #W_in_dense#6325, #upd_alt#6338, G, H, W, bc_update, d, nS0, paths, upd, ##upd_alt#6338_nnz_count#6342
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
    Finch.@finch_kernel function kernel_d267022dcf4741e9bd82a09671c23976_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v16)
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

function kernel_d267022dcf4741e9bd82a09671c23976(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v16)
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v7 = Finch.Scalar{0, Int64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_results = kernel_d267022dcf4741e9bd82a09671c23976_scalars(v0, v1, v2, glam_s_v3, v4, v5, v6, glam_s_v7, glam_s_v8, v9, v10, v11, glam_s_v12, v13, v14, v16)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v12, glam_s_v12)
    return map(x -> x === glam_s_v12 ? v12 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 108
# arguments: ##upd_alt#6338_stored#6349 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##upd_alt#6338_stored#6350 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##upd_alt#6338_size#6351 :: FiberTensorFType(ElementLevelFType(fv=0)), ##upd_alt#6338_size#6352 :: FiberTensorFType(ElementLevelFType(fv=0)), #W_alt#6322 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#6325 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#6338 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_use_dense#6343 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_to_sparse#6353 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #W_alt#6322, #W_in_dense#6325, #upd_alt#6338, #upd_to_sparse#6353, #upd_use_dense#6343, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_f2ca96118c9a4c7abdc155695817f576_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v15[] := ((v0[] * v1[]) > (0.04 * (v2[] * v3[])))
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= !(v15[])
        return v4,v5,v6,v16,v15,v7,v8,v9,v10,v11,v12,v13,v14
    end
end)

function kernel_f2ca96118c9a4c7abdc155695817f576(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0, Int64}(glam_scalar_value(v3))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_s_v15 = Finch.Scalar{false, Bool}(glam_scalar_value(v15))
    glam_s_v16 = Finch.Scalar{false, Bool}(glam_scalar_value(v16))
    glam_results = kernel_f2ca96118c9a4c7abdc155695817f576_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, v4, glam_s_v5, v6, v7, v8, v9, v10, glam_s_v11, glam_s_v12, v13, v14, glam_s_v15, glam_s_v16)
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
# arguments: #upd_alt#6338 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_alt#6322 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#6325 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_use_dense#6343 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: #W_alt#6322, #W_in_dense#6325, #upd_alt#6338, #upd_use_dense#6343, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_8a7cea5d1c5d4cf3a91bbfc2b2443778_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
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

function kernel_8a7cea5d1c5d4cf3a91bbfc2b2443778(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_results = kernel_8a7cea5d1c5d4cf3a91bbfc2b2443778_scalars(v0, v1, glam_s_v2, glam_s_v3, v4, v5, v6, v7, glam_s_v8, glam_s_v9, v10, v11, v12, v13)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    return map(x -> x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 110
# arguments: #H_slice#6104 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #W_alt#6322 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#6325 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#6338 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_use_dense#6343 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: #W_alt#6322, #W_in_dense#6325, #upd_alt#6338, #upd_use_dense#6343, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_091e1aab25f347439bb9dfd54ff4aa21_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v16)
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

function kernel_091e1aab25f347439bb9dfd54ff4aa21(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v16)
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_results = kernel_091e1aab25f347439bb9dfd54ff4aa21_scalars(v0, v1, v2, glam_s_v3, v4, glam_s_v5, v6, v7, v8, glam_s_v9, glam_s_v10, v11, v12, v13, v14, v16)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    return map(x -> x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v5 ? v5 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 111
# arguments: #upd_use_dense#6343 :: FiberTensorFType(ElementLevelFType(fv=False)), #W_alt#6322 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#6325 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#6338 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_in_dense#6341 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #W_alt#6322, #W_in_dense#6325, #upd_alt#6338, #upd_in_dense#6341, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_c17d4c4cb07c40ba9a897f9bb3980897_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v12,v4,v5,v6,v7,v8,v9,v10,v11
    end
end)

function kernel_c17d4c4cb07c40ba9a897f9bb3980897(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v12 = Finch.Scalar{false, Bool}(glam_scalar_value(v12))
    glam_results = kernel_c17d4c4cb07c40ba9a897f9bb3980897_scalars(glam_s_v0, v1, glam_s_v2, v3, v4, v5, v6, v7, glam_s_v8, glam_s_v9, v10, v11, glam_s_v12)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v12, glam_s_v12)
    return map(x -> x === glam_s_v12 ? v12 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v2 ? v2 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 112
# arguments: ##H_slice#6104_stored#6357 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##H_slice#6104_stored#6358 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##upd_alt#6338_size#6355 :: FiberTensorFType(ElementLevelFType(fv=0)), ##upd_alt#6338_size#6356 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_slice#6104 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #W_alt#6322 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#6325 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#6338 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_est#6359 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #upd_use_dense#6354 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #H_slice#6104, #W_alt#6322, #W_in_dense#6325, #upd_alt#6338, #upd_use_dense#6354, G, H, W, bc_update, d, nS0, paths, upd
# reuses kernel_36e60bd195af479f8a026716669e26fb

# block kernel 113
# arguments: #H_slice#6104 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #W_alt#6322 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#6325 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_alt#6338 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##upd_alt#6338_nnz_count#6342 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #W_alt#6322, #W_in_dense#6325, #upd_alt#6338, G, H, W, bc_update, d, nS0, paths, upd, ##upd_alt#6338_nnz_count#6342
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
    Finch.@finch_kernel function kernel_990a5448091c4f6392155cd223ed1a9c_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v16)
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

function kernel_990a5448091c4f6392155cd223ed1a9c(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v16)
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v7 = Finch.Scalar{0, Int64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_results = kernel_990a5448091c4f6392155cd223ed1a9c_scalars(v0, v1, v2, v3, glam_s_v4, v5, v6, glam_s_v7, glam_s_v8, v9, v10, v11, glam_s_v12, v13, v14, v16)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v12, glam_s_v12)
    return map(x -> x === glam_s_v12 ? v12 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 114
# arguments: ##upd_alt#6338_stored#6360 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##upd_alt#6338_stored#6361 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##upd_alt#6338_size#6362 :: FiberTensorFType(ElementLevelFType(fv=0)), ##upd_alt#6338_size#6363 :: FiberTensorFType(ElementLevelFType(fv=0)), #W_alt#6322 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#6325 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#6338 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_use_dense#6354 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_to_sparse#6364 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #W_alt#6322, #W_in_dense#6325, #upd_alt#6338, #upd_to_sparse#6364, #upd_use_dense#6354, G, H, W, bc_update, d, nS0, paths, upd
# reuses kernel_f2ca96118c9a4c7abdc155695817f576

# block kernel 115
# arguments: #upd_alt#6338 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_alt#6322 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#6325 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_use_dense#6354 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: #W_alt#6322, #W_in_dense#6325, #upd_alt#6338, #upd_use_dense#6354, G, H, W, bc_update, d, nS0, paths, upd
# reuses kernel_8a7cea5d1c5d4cf3a91bbfc2b2443778

# block kernel 116
# arguments: #H_slice#6104 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #W_alt#6322 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#6325 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#6338 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_use_dense#6354 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: #W_alt#6322, #W_in_dense#6325, #upd_alt#6338, #upd_use_dense#6354, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_3ece5ebc4c434025b56c6fa3f3b1c043_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v16)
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

function kernel_3ece5ebc4c434025b56c6fa3f3b1c043(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v16)
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_results = kernel_3ece5ebc4c434025b56c6fa3f3b1c043_scalars(v0, v1, v2, v3, glam_s_v4, v5, glam_s_v6, v7, v8, glam_s_v9, glam_s_v10, v11, v12, v13, v14, v16)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    return map(x -> x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v6 ? v6 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 117
# arguments: #upd_use_dense#6354 :: FiberTensorFType(ElementLevelFType(fv=False)), #W_alt#6322 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#6325 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#6338 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_in_dense#6341 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #W_alt#6322, #W_in_dense#6325, #upd_alt#6338, #upd_in_dense#6341, G, H, W, bc_update, d, nS0, paths, upd
# reuses kernel_c17d4c4cb07c40ba9a897f9bb3980897

# block kernel 118
# arguments: bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_alt#6338 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_alt#6322 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#6325 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_in_dense#6341 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: #W_alt#6322, #W_in_dense#6325, #upd_alt#6338, #upd_in_dense#6341, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_a43d9e76c26a42c1bd616a29229fd684_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        for v29 = 1:v12
            for v30 = 1:v13
                v0[v30,v29] += (v1[v30,v29] * v2[v30,v29])
            end
        end
        return v3,v4,v1,v5,v6,v7,v8,v0,v9,v10,v2,v11
    end
end)

function kernel_a43d9e76c26a42c1bd616a29229fd684(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13)
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_results = kernel_a43d9e76c26a42c1bd616a29229fd684_scalars(v0, v1, v2, v3, glam_s_v4, glam_s_v5, v6, v7, v8, glam_s_v9, glam_s_v10, v11, v12, v13)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    return map(x -> x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 119
# arguments: bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_alt#6322 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#6325 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#6338 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_in_dense#6341 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #W_alt#6322, #W_in_dense#6325, #upd_alt#6338, #upd_in_dense#6341, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_f5596a34181f4a27b3692264b0adb54b_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        for v29 = 1:v12
            for v30 = 1:v13
                v0[v30,v29] += (v1[v30,v29] * v2[v30,v29])
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v0,v10,v11,v2,v1
    end
end)

function kernel_f5596a34181f4a27b3692264b0adb54b(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13)
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_results = kernel_f5596a34181f4a27b3692264b0adb54b_scalars(v0, v1, v2, v3, glam_s_v4, v5, glam_s_v6, v7, v8, v9, glam_s_v10, glam_s_v11, v12, v13)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    return map(x -> x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v6 ? v6 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 120
# arguments: d :: FiberTensorFType(ElementLevelFType(fv=0)), #W_alt#6322 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#6325 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#6338 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_in_dense#6341 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #d#6112 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#6115 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #W_alt#6322, #W_in_dense#6325, #condition#6115, #upd_alt#6338, #upd_in_dense#6341, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_1e9845cefa464fea9a07014750460930_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v12[] := (v0[] - 1)
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= (v12[] > 2)
        return v1,v2,v13,v3,v4,v5,v6,v7,v8,v12,v9,v10,v11
    end
end)

function kernel_1e9845cefa464fea9a07014750460930(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13)
    glam_s_v0 = Finch.Scalar{0, Int64}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{false, Bool}(glam_scalar_value(v13))
    glam_results = kernel_1e9845cefa464fea9a07014750460930_scalars(glam_s_v0, v1, glam_s_v2, v3, glam_s_v4, v5, v6, v7, v8, glam_s_v9, v10, v11, glam_s_v12, glam_s_v13)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    return map(x -> x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v9 ? v9 : x === glam_s_v4 ? v4 : x === glam_s_v2 ? v2 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 121
# arguments: bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), centrality :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #centrality#6110 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0)))
# produces: centrality
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v1 = Finch.Scalar{0, Int64}(0)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v4 = 1
        v5 = 1
    Finch.@finch_kernel function kernel_7034953aa34f4a9486a3baea8f82c18d_scalars(v0,v1,v2,v3,v4,v5)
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

function kernel_7034953aa34f4a9486a3baea8f82c18d(v0, v1, v2, v3, v4, v5)
    glam_s_v1 = Finch.Scalar{0, Int64}(glam_scalar_value(v1))
    glam_results = kernel_7034953aa34f4a9486a3baea8f82c18d_scalars(v0, glam_s_v1, v2, v3, v4, v5)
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
    local nS0, nG0, paths, H, unvisited, _unvisited_nnz_count_6151, bc_update, W, upd, frontier, d, nonempty, _init_arg_6108, _init_arg_6109, _frontier_6107, _G_T_6118, _G_stored_6123, __G_T_6118_stored_6126, _init_arg_6132, _init_arg_6133, _frontier_alt_6131, __frontier_alt_6131_nnz_count_6135, _frontier_in_dense_6134, _init_arg_6148, _init_arg_6149, _unvisited_alt_6147, _unvisited_in_dense_6150, _init_arg_6196, _init_arg_6197, __frontier_6107_alt_6195, ___frontier_6107_alt_6195_nnz_count_6199, __frontier_6107_in_dense_6198, _G_stored_6207, __G_T_6118_stored_6223, _G_stored_6237, __G_T_6118_stored_6253, _G_stored_6267, __G_T_6118_stored_6283, _G_stored_6298, __G_T_6118_stored_6314, _init_arg_6114, _unvisited_size_6153, _unvisited_size_6154, _unvisited_stored_6155, _unvisited_stored_6156, _unvisited_est_6157, _unvisited_use_dense_6152, _unvisited_nnz_delta_7020, _unvisited_stored_6158, _unvisited_stored_6159, _unvisited_size_6160, _unvisited_size_6161, _unvisited_to_sparse_6162, _unvisited_size_6163, _unvisited_size_6164, __unvisited_alt_6147_stored_6165, __unvisited_alt_6147_stored_6166, _unvisited_est_6167, _unvisited_stored_6168, _unvisited_stored_6169, _unvisited_size_6170, _unvisited_size_6171, _unvisited_to_sparse_6172, _frontier_stored_6119, _unvisited_stored_6120, _frontier_stored_6121, _G_size_6122, _unvisited_stored_6124, __G_T_6118_size_6125, _frontier_size_6127, _push_pull_cost_6128, _push_pull_cost_6129, _push_pull_condition_6130, ___frontier_6107_alt_6195_size_6201, ___frontier_6107_alt_6195_size_6202, __frontier_alt_6131_size_6203, _unvisited_stored_6204, __frontier_alt_6131_size_6205, _G_size_6206, _unvisited_stored_6208, __frontier_6107_est_6209, __frontier_6107_use_dense_6200, ___frontier_6107_alt_6195_stored_6210, ___frontier_6107_alt_6195_stored_6211, ___frontier_6107_alt_6195_size_6212, ___frontier_6107_alt_6195_size_6213, __frontier_6107_to_sparse_6214, ___frontier_6107_alt_6195_size_6216, ___frontier_6107_alt_6195_size_6217, __frontier_alt_6131_size_6218, _unvisited_stored_6219, __G_T_6118_size_6220, _unvisited_stored_6221, __frontier_alt_6131_size_6222, __frontier_6107_est_6224, __frontier_6107_use_dense_6215, _short_circuit_8506, ___frontier_6107_alt_6195_stored_6225, ___frontier_6107_alt_6195_stored_6226, ___frontier_6107_alt_6195_size_6227, ___frontier_6107_alt_6195_size_6228, __frontier_6107_to_sparse_6229, _short_circuit_8593, ___frontier_6107_alt_6195_size_6231, ___frontier_6107_alt_6195_size_6232, __frontier_alt_6131_size_6233, __unvisited_alt_6147_size_6234, __frontier_alt_6131_size_6235, _G_size_6236, __unvisited_alt_6147_stored_6238, __frontier_6107_est_6239, __frontier_6107_use_dense_6230, ___frontier_6107_alt_6195_stored_6240, ___frontier_6107_alt_6195_stored_6241, ___frontier_6107_alt_6195_size_6242, ___frontier_6107_alt_6195_size_6243, __frontier_6107_to_sparse_6244, ___frontier_6107_alt_6195_size_6246, ___frontier_6107_alt_6195_size_6247, __frontier_alt_6131_size_6248, __unvisited_alt_6147_size_6249, __G_T_6118_size_6250, __unvisited_alt_6147_stored_6251, __frontier_alt_6131_size_6252, __frontier_6107_est_6254, __frontier_6107_use_dense_6245, _short_circuit_9657, ___frontier_6107_alt_6195_stored_6255, ___frontier_6107_alt_6195_stored_6256, ___frontier_6107_alt_6195_size_6257, ___frontier_6107_alt_6195_size_6258, __frontier_6107_to_sparse_6259, _short_circuit_9744, _unvisited_size_6174, _unvisited_size_6175, _unvisited_stored_6176, _unvisited_stored_6177, _unvisited_est_6178, _unvisited_use_dense_6173, _unvisited_nnz_delta_10258, _unvisited_stored_6179, _unvisited_stored_6180, _unvisited_size_6181, _unvisited_size_6182, _unvisited_to_sparse_6183, _unvisited_size_6184, _unvisited_size_6185, __unvisited_alt_6147_stored_6186, __unvisited_alt_6147_stored_6187, _unvisited_est_6188, _unvisited_stored_6189, _unvisited_stored_6190, _unvisited_size_6191, _unvisited_size_6192, _unvisited_to_sparse_6193, ___frontier_6107_alt_6195_size_6261, ___frontier_6107_alt_6195_size_6262, _frontier_stored_6263, _unvisited_stored_6264, _frontier_stored_6265, _G_size_6266, _unvisited_stored_6268, __frontier_6107_est_6269, __frontier_6107_use_dense_6260, ___frontier_6107_alt_6195_stored_6270, ___frontier_6107_alt_6195_stored_6271, ___frontier_6107_alt_6195_size_6272, ___frontier_6107_alt_6195_size_6273, __frontier_6107_to_sparse_6274, ___frontier_6107_alt_6195_size_6276, ___frontier_6107_alt_6195_size_6277, _frontier_stored_6278, _unvisited_stored_6279, __G_T_6118_size_6280, _unvisited_stored_6281, _frontier_stored_6282, _frontier_size_6284, __frontier_6107_est_6285, __frontier_6107_use_dense_6275, _short_circuit_11746, ___frontier_6107_alt_6195_stored_6286, ___frontier_6107_alt_6195_stored_6287, ___frontier_6107_alt_6195_size_6288, ___frontier_6107_alt_6195_size_6289, __frontier_6107_to_sparse_6290, _short_circuit_11833, ___frontier_6107_alt_6195_size_6292, ___frontier_6107_alt_6195_size_6293, _frontier_stored_6294, __unvisited_alt_6147_size_6295, _frontier_stored_6296, _G_size_6297, __unvisited_alt_6147_stored_6299, __frontier_6107_est_6300, __frontier_6107_use_dense_6291, ___frontier_6107_alt_6195_stored_6301, ___frontier_6107_alt_6195_stored_6302, ___frontier_6107_alt_6195_size_6303, ___frontier_6107_alt_6195_size_6304, __frontier_6107_to_sparse_6305, ___frontier_6107_alt_6195_size_6307, ___frontier_6107_alt_6195_size_6308, _frontier_stored_6309, __unvisited_alt_6147_size_6310, __G_T_6118_size_6311, __unvisited_alt_6147_stored_6312, _frontier_stored_6313, _frontier_size_6315, __frontier_6107_est_6316, __frontier_6107_use_dense_6306, _short_circuit_12899, ___frontier_6107_alt_6195_stored_6317, ___frontier_6107_alt_6195_stored_6318, ___frontier_6107_alt_6195_size_6319, ___frontier_6107_alt_6195_size_6320, __frontier_6107_to_sparse_6321, _short_circuit_12986, __frontier_alt_6131_size_6137, __frontier_alt_6131_size_6138, __frontier_6107_stored_6139, __frontier_6107_stored_6140, _frontier_est_6141, _frontier_use_dense_6136, __frontier_alt_6131_stored_6142, __frontier_alt_6131_stored_6143, __frontier_alt_6131_size_6144, __frontier_alt_6131_size_6145, _frontier_to_sparse_6146, _unvisited_in_alt_6194, _condition_6115, _init_arg_6323, _init_arg_6324, _W_alt_6322, __W_alt_6322_nnz_count_6326, _W_in_dense_6325, _init_arg_6339, _init_arg_6340, _upd_alt_6338, __upd_alt_6338_nnz_count_6342, _upd_in_dense_6341, _H_size_6102, _H_size_6103, _H_slice_6101, _init_arg_6116, __W_alt_6322_size_6328, __W_alt_6322_size_6329, __H_slice_6101_stored_6330, __H_slice_6101_stored_6331, _W_est_6332, _W_use_dense_6327, __W_alt_6322_stored_6333, __W_alt_6322_stored_6334, __W_alt_6322_size_6335, __W_alt_6322_size_6336, _W_to_sparse_6337, _H_slice_6104, _init_arg_6117, __upd_alt_6338_size_6344, __upd_alt_6338_size_6345, __H_slice_6104_stored_6346, __H_slice_6104_stored_6347, _upd_est_6348, _upd_use_dense_6343, __upd_alt_6338_stored_6349, __upd_alt_6338_stored_6350, __upd_alt_6338_size_6351, __upd_alt_6338_size_6352, _upd_to_sparse_6353, __upd_alt_6338_size_6355, __upd_alt_6338_size_6356, __H_slice_6104_stored_6357, __H_slice_6104_stored_6358, _upd_est_6359, _upd_use_dense_6354, __upd_alt_6338_stored_6360, __upd_alt_6338_stored_6361, __upd_alt_6338_size_6362, __upd_alt_6338_size_6363, _upd_to_sparse_6364, _d_6112, centrality, _centrality_6110
    glam_args = (G, S, )
    nS0 = glam_size(S, 0)
    nG0 = glam_size(G, 0)
    paths = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(nS0[]) * Int(nG0[]))), Int(nG0[])), Int(nS0[])))
    H = Finch.Tensor(Finch.SparseHashLevel{Int64}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, fill(Bool(false), 0)), Int(nG0[]), Finch.PlusOneVector(zeros(Int64, 0 * Int(nS0[]) + 1)), Finch.PlusOneVector(Int64[])), Int(nS0[])), Int(nG0[]), 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(zeros(Int64, 2)), UInt8[], Int64[], Tuple{Int64,Int64,UInt8}[], Int64[], zeros(Int, 1)))
    unvisited = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(nS0[]) * Int(nG0[]))), Int(nG0[])), Int(nS0[])))
    _unvisited_nnz_count_6151 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
    _unvisited_nnz_count_6151 = glam_release!(_unvisited_nnz_count_6151, glam_args)
    bc_update = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(nS0[]) * Int(nG0[]))), Int(nG0[])), Int(nS0[])))
    W = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(nS0[]) * Int(nG0[]))), Int(nG0[]), Finch.PlusOneVector(zeros(Int64, Int(nS0[]) + 1)), zeros(Bool, Int(nS0[]) * Int(nG0[])), Finch.PlusOneVector(Int64[])), Int(nS0[])))
    upd = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(nS0[]) * Int(nG0[]))), Int(nG0[]), Finch.PlusOneVector(zeros(Int64, Int(nS0[]) + 1)), zeros(Bool, Int(nS0[]) * Int(nG0[])), Finch.PlusOneVector(Int64[])), Int(nS0[])))
    nG0 = glam_release!(nG0, glam_args)
    frontier = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(S, 0), finch_size(S, 1), ))
    d = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    nonempty = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    _unvisited_nnz_count_6151 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    (G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, _unvisited_nnz_count_6151, ) = kernel_4dfdefbe415942878916f309e5be27ea(S, paths, unvisited, G, H, W, bc_update, nS0, upd, frontier, d, nonempty, _unvisited_nnz_count_6151, finch_size(S, 0), finch_size(S, 1), finch_size(unvisited, 0), finch_size(unvisited, 1))
    _init_arg_6108 = glam_size(frontier, 0)
    _init_arg_6109 = glam_size(frontier, 1)
    _frontier_6107 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(_init_arg_6108[]) * Int(_init_arg_6109[]))), Int(_init_arg_6109[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_6108[]) + 1)), zeros(Bool, Int(_init_arg_6108[]) * Int(_init_arg_6109[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_6108[])))
    _init_arg_6108 = glam_release!(_init_arg_6108, glam_args)
    _init_arg_6109 = glam_release!(_init_arg_6109, glam_args)
    _G_T_6118 = glam_transpose(G, (1, 0,))
    _G_stored_6123 = glam_dimension_size(G, 1)
    __G_T_6118_stored_6126 = glam_dimension_size(_G_T_6118, 1)
    _init_arg_6132 = glam_size(frontier, 0)
    _init_arg_6133 = glam_size(frontier, 1)
    _frontier_alt_6131 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(_init_arg_6132[]) * Int(_init_arg_6133[]))), Int(_init_arg_6133[])), Int(_init_arg_6132[])))
    _init_arg_6132 = glam_release!(_init_arg_6132, glam_args)
    _init_arg_6133 = glam_release!(_init_arg_6133, glam_args)
    __frontier_alt_6131_nnz_count_6135 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
    _frontier_in_dense_6134 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (__G_T_6118_stored_6126, _G_T_6118, _G_stored_6123, _frontier_6107, _frontier_alt_6131, _frontier_in_dense_6134, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, ) = kernel_b9bcea0acc1d47d9a98b78deb7e2e21e(__G_T_6118_stored_6126, _G_T_6118, _G_stored_6123, _frontier_6107, _frontier_alt_6131, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, _frontier_in_dense_6134)
    _init_arg_6148 = glam_size(unvisited, 0)
    _init_arg_6149 = glam_size(unvisited, 1)
    _unvisited_alt_6147 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_6148[]) * Int(_init_arg_6149[]))), Int(_init_arg_6149[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_6148[]) + 1)), zeros(Bool, Int(_init_arg_6148[]) * Int(_init_arg_6149[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_6148[])))
    _init_arg_6148 = glam_release!(_init_arg_6148, glam_args)
    _init_arg_6149 = glam_release!(_init_arg_6149, glam_args)
    _unvisited_in_dense_6150 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (__G_T_6118_stored_6126, _G_T_6118, _G_stored_6123, _frontier_6107, _frontier_alt_6131, _frontier_in_dense_6134, _unvisited_alt_6147, _unvisited_in_dense_6150, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, ) = kernel_3bb3ae4400a5427aac6818d87b5c7bdf(__G_T_6118_stored_6126, _G_T_6118, _G_stored_6123, _frontier_6107, _frontier_alt_6131, _frontier_in_dense_6134, _unvisited_alt_6147, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, _unvisited_in_dense_6150)
    _init_arg_6196 = glam_size(_frontier_6107, 0)
    _init_arg_6197 = glam_size(_frontier_6107, 1)
    __frontier_6107_alt_6195 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(_init_arg_6196[]) * Int(_init_arg_6197[]))), Int(_init_arg_6197[])), Int(_init_arg_6196[])))
    _init_arg_6196 = glam_release!(_init_arg_6196, glam_args)
    _init_arg_6197 = glam_release!(_init_arg_6197, glam_args)
    ___frontier_6107_alt_6195_nnz_count_6199 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
    __frontier_6107_in_dense_6198 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (__G_T_6118_stored_6126, __frontier_6107_alt_6195, __frontier_6107_in_dense_6198, _G_T_6118, _G_stored_6123, _frontier_6107, _frontier_alt_6131, _frontier_in_dense_6134, _unvisited_alt_6147, _unvisited_in_dense_6150, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, ) = kernel_1f238112ff344f72bb7bedf20c172d3c(__G_T_6118_stored_6126, __frontier_6107_alt_6195, _G_T_6118, _G_stored_6123, _frontier_6107, _frontier_alt_6131, _frontier_in_dense_6134, _unvisited_alt_6147, _unvisited_in_dense_6150, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, __frontier_6107_in_dense_6198)
    _G_stored_6207 = glam_dimension_size(G, 1)
    __G_T_6118_stored_6223 = glam_dimension_size(_G_T_6118, 1)
    _G_stored_6237 = glam_dimension_size(G, 1)
    __G_T_6118_stored_6253 = glam_dimension_size(_G_T_6118, 1)
    _G_stored_6267 = glam_dimension_size(G, 1)
    __G_T_6118_stored_6283 = glam_dimension_size(_G_T_6118, 1)
    _G_stored_6298 = glam_dimension_size(G, 1)
    __G_T_6118_stored_6314 = glam_dimension_size(_G_T_6118, 1)
    while nonempty[]
        nonempty = glam_release!(nonempty, glam_args)
        (__G_T_6118_stored_6126, __G_T_6118_stored_6223, __G_T_6118_stored_6253, __G_T_6118_stored_6283, __G_T_6118_stored_6314, __frontier_6107_alt_6195, _G_T_6118, _G_stored_6123, _G_stored_6207, _G_stored_6237, _G_stored_6267, _G_stored_6298, _frontier_6107, _frontier_alt_6131, _frontier_in_dense_6134, _unvisited_alt_6147, _unvisited_in_dense_6150, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_590e735ecadb4fb7a682213f367edb7a(d, __G_T_6118_stored_6126, __G_T_6118_stored_6223, __G_T_6118_stored_6253, __G_T_6118_stored_6283, __G_T_6118_stored_6314, __frontier_6107_alt_6195, _G_T_6118, _G_stored_6123, _G_stored_6207, _G_stored_6237, _G_stored_6267, _G_stored_6298, _frontier_6107, _frontier_alt_6131, _frontier_in_dense_6134, _unvisited_alt_6147, _unvisited_in_dense_6150, G, H, W, bc_update, frontier, nS0, paths, unvisited, upd)
        __frontier_6107_in_dense_6198 = glam_release!(__frontier_6107_in_dense_6198, glam_args)
        if _frontier_in_dense_6134[]
            _frontier_in_dense_6134 = glam_release!(_frontier_in_dense_6134, glam_args)
            _init_arg_6114 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (__G_T_6118_stored_6126, __G_T_6118_stored_6223, __G_T_6118_stored_6253, __G_T_6118_stored_6283, __G_T_6118_stored_6314, __frontier_6107_alt_6195, _G_T_6118, _G_stored_6123, _G_stored_6207, _G_stored_6237, _G_stored_6267, _G_stored_6298, _frontier_6107, _frontier_alt_6131, _unvisited_alt_6147, _unvisited_in_dense_6150, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_6f1287a00e2e4b09b71856c0771252d1(d, H, _frontier_alt_6131, __G_T_6118_stored_6126, __G_T_6118_stored_6223, __G_T_6118_stored_6253, __G_T_6118_stored_6283, __G_T_6118_stored_6314, __frontier_6107_alt_6195, _G_T_6118, _G_stored_6123, _G_stored_6207, _G_stored_6237, _G_stored_6267, _G_stored_6298, _frontier_6107, _unvisited_alt_6147, _unvisited_in_dense_6150, G, W, bc_update, frontier, nS0, paths, unvisited, upd, _init_arg_6114, finch_size(_frontier_alt_6131, 0), finch_size(_frontier_alt_6131, 1))
            _init_arg_6114 = glam_release!(_init_arg_6114, glam_args)
            if _unvisited_in_dense_6150[]
                _unvisited_in_dense_6150 = glam_release!(_unvisited_in_dense_6150, glam_args)
                _unvisited_size_6153 = glam_size(unvisited, 0)
                _unvisited_size_6154 = glam_size(unvisited, 1)
                _unvisited_stored_6155 = glam_nnz(unvisited, _unvisited_nnz_count_6151, 0)
                _unvisited_stored_6156 = glam_nnz(unvisited, _unvisited_nnz_count_6151, 1)
                _unvisited_est_6157 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _unvisited_use_dense_6152 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_6118_stored_6126, __G_T_6118_stored_6223, __G_T_6118_stored_6253, __G_T_6118_stored_6283, __G_T_6118_stored_6314, __frontier_6107_alt_6195, _G_T_6118, _G_stored_6123, _G_stored_6207, _G_stored_6237, _G_stored_6267, _G_stored_6298, _frontier_6107, _frontier_alt_6131, _unvisited_alt_6147, _unvisited_use_dense_6152, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_5a76077f2e7f4a5eb3750e51d2da2e3a(_unvisited_stored_6155, _unvisited_stored_6156, _unvisited_size_6153, _unvisited_size_6154, __G_T_6118_stored_6126, __G_T_6118_stored_6223, __G_T_6118_stored_6253, __G_T_6118_stored_6283, __G_T_6118_stored_6314, __frontier_6107_alt_6195, _G_T_6118, _G_stored_6123, _G_stored_6207, _G_stored_6237, _G_stored_6267, _G_stored_6298, _frontier_6107, _frontier_alt_6131, _unvisited_alt_6147, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_est_6157, _unvisited_use_dense_6152)
                _unvisited_est_6157 = glam_release!(_unvisited_est_6157, glam_args)
                _unvisited_size_6153 = glam_release!(_unvisited_size_6153, glam_args)
                _unvisited_size_6154 = glam_release!(_unvisited_size_6154, glam_args)
                _unvisited_stored_6155 = glam_release!(_unvisited_stored_6155, glam_args)
                _unvisited_stored_6156 = glam_release!(_unvisited_stored_6156, glam_args)
                if _unvisited_use_dense_6152[]
                    _unvisited_nnz_delta_7020 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_6118_stored_6126, __G_T_6118_stored_6223, __G_T_6118_stored_6253, __G_T_6118_stored_6283, __G_T_6118_stored_6314, __frontier_6107_alt_6195, _G_T_6118, _G_stored_6123, _G_stored_6207, _G_stored_6237, _G_stored_6267, _G_stored_6298, _frontier_6107, _frontier_alt_6131, _unvisited_alt_6147, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_nnz_count_6151, ) = kernel_50fc566dcdc84ad489d858fb35b52bb2(paths, _frontier_alt_6131, unvisited, __G_T_6118_stored_6126, __G_T_6118_stored_6223, __G_T_6118_stored_6253, __G_T_6118_stored_6283, __G_T_6118_stored_6314, __frontier_6107_alt_6195, _G_T_6118, _G_stored_6123, _G_stored_6207, _G_stored_6237, _G_stored_6267, _G_stored_6298, _frontier_6107, _unvisited_alt_6147, G, H, W, bc_update, d, frontier, nS0, upd, _unvisited_nnz_count_6151, _unvisited_nnz_delta_7020, finch_size(paths, 0), finch_size(paths, 1))
                    _unvisited_nnz_delta_7020 = glam_release!(_unvisited_nnz_delta_7020, glam_args)
                    _unvisited_use_dense_6152 = glam_release!(_unvisited_use_dense_6152, glam_args)
                    _unvisited_stored_6158 = glam_nnz(unvisited, _unvisited_nnz_count_6151, 0)
                    _unvisited_stored_6159 = glam_nnz(unvisited, _unvisited_nnz_count_6151, 1)
                    _unvisited_size_6160 = glam_size(unvisited, 0)
                    _unvisited_size_6161 = glam_size(unvisited, 1)
                    _unvisited_use_dense_6152 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _unvisited_to_sparse_6162 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_6118_stored_6126, __G_T_6118_stored_6223, __G_T_6118_stored_6253, __G_T_6118_stored_6283, __G_T_6118_stored_6314, __frontier_6107_alt_6195, _G_T_6118, _G_stored_6123, _G_stored_6207, _G_stored_6237, _G_stored_6267, _G_stored_6298, _frontier_6107, _frontier_alt_6131, _unvisited_alt_6147, _unvisited_to_sparse_6162, _unvisited_use_dense_6152, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_1f570c898b2e4ac895629fa5c9e0c289(_unvisited_stored_6158, _unvisited_stored_6159, _unvisited_size_6160, _unvisited_size_6161, __G_T_6118_stored_6126, __G_T_6118_stored_6223, __G_T_6118_stored_6253, __G_T_6118_stored_6283, __G_T_6118_stored_6314, __frontier_6107_alt_6195, _G_T_6118, _G_stored_6123, _G_stored_6207, _G_stored_6237, _G_stored_6267, _G_stored_6298, _frontier_6107, _frontier_alt_6131, _unvisited_alt_6147, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_use_dense_6152, _unvisited_to_sparse_6162)
                    _unvisited_size_6160 = glam_release!(_unvisited_size_6160, glam_args)
                    _unvisited_size_6161 = glam_release!(_unvisited_size_6161, glam_args)
                    _unvisited_stored_6158 = glam_release!(_unvisited_stored_6158, glam_args)
                    _unvisited_stored_6159 = glam_release!(_unvisited_stored_6159, glam_args)
                    if _unvisited_to_sparse_6162[]
                        _unvisited_to_sparse_6162 = glam_release!(_unvisited_to_sparse_6162, glam_args)
                        _unvisited_alt_6147 = glam_release!(_unvisited_alt_6147, glam_args)
                        _unvisited_alt_6147 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(unvisited, 0), finch_size(unvisited, 1), ))
                        (__G_T_6118_stored_6126, __G_T_6118_stored_6223, __G_T_6118_stored_6253, __G_T_6118_stored_6283, __G_T_6118_stored_6314, __frontier_6107_alt_6195, _G_T_6118, _G_stored_6123, _G_stored_6207, _G_stored_6237, _G_stored_6267, _G_stored_6298, _frontier_6107, _frontier_alt_6131, _unvisited_alt_6147, _unvisited_use_dense_6152, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_b3ed8dc72e704bceb7d3d5b04d92398e(unvisited, __G_T_6118_stored_6126, __G_T_6118_stored_6223, __G_T_6118_stored_6253, __G_T_6118_stored_6283, __G_T_6118_stored_6314, __frontier_6107_alt_6195, _G_T_6118, _G_stored_6123, _G_stored_6207, _G_stored_6237, _G_stored_6267, _G_stored_6298, _frontier_6107, _frontier_alt_6131, _unvisited_use_dense_6152, G, H, W, bc_update, d, frontier, nS0, paths, upd, _unvisited_alt_6147, finch_size(unvisited, 0), finch_size(unvisited, 1))
                    else
                        _unvisited_to_sparse_6162 = glam_release!(_unvisited_to_sparse_6162, glam_args)
                    end
                else
                    _unvisited_alt_6147 = glam_release!(_unvisited_alt_6147, glam_args)
                    _unvisited_alt_6147 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(paths, 0), finch_size(paths, 1), ))
                    (__G_T_6118_stored_6126, __G_T_6118_stored_6223, __G_T_6118_stored_6253, __G_T_6118_stored_6283, __G_T_6118_stored_6314, __frontier_6107_alt_6195, _G_T_6118, _G_stored_6123, _G_stored_6207, _G_stored_6237, _G_stored_6267, _G_stored_6298, _frontier_6107, _frontier_alt_6131, _unvisited_alt_6147, _unvisited_use_dense_6152, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_3ae85d3de365464fae9e629e98e988e5(paths, _frontier_alt_6131, unvisited, __G_T_6118_stored_6126, __G_T_6118_stored_6223, __G_T_6118_stored_6253, __G_T_6118_stored_6283, __G_T_6118_stored_6314, __frontier_6107_alt_6195, _G_T_6118, _G_stored_6123, _G_stored_6207, _G_stored_6237, _G_stored_6267, _G_stored_6298, _frontier_6107, _unvisited_use_dense_6152, G, H, W, bc_update, d, frontier, nS0, upd, _unvisited_alt_6147, finch_size(paths, 0), finch_size(paths, 1))
                end
            else
                _unvisited_in_dense_6150 = glam_release!(_unvisited_in_dense_6150, glam_args)
                _unvisited_size_6163 = glam_size(unvisited, 0)
                _unvisited_size_6164 = glam_size(unvisited, 1)
                __unvisited_alt_6147_stored_6165 = glam_dimension_size(_unvisited_alt_6147, 0)
                __unvisited_alt_6147_stored_6166 = glam_dimension_size(_unvisited_alt_6147, 1)
                _unvisited_est_6167 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _unvisited_use_dense_6152 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_6118_stored_6126, __G_T_6118_stored_6223, __G_T_6118_stored_6253, __G_T_6118_stored_6283, __G_T_6118_stored_6314, __frontier_6107_alt_6195, _G_T_6118, _G_stored_6123, _G_stored_6207, _G_stored_6237, _G_stored_6267, _G_stored_6298, _frontier_6107, _frontier_alt_6131, _unvisited_alt_6147, _unvisited_use_dense_6152, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_5a76077f2e7f4a5eb3750e51d2da2e3a(__unvisited_alt_6147_stored_6165, __unvisited_alt_6147_stored_6166, _unvisited_size_6163, _unvisited_size_6164, __G_T_6118_stored_6126, __G_T_6118_stored_6223, __G_T_6118_stored_6253, __G_T_6118_stored_6283, __G_T_6118_stored_6314, __frontier_6107_alt_6195, _G_T_6118, _G_stored_6123, _G_stored_6207, _G_stored_6237, _G_stored_6267, _G_stored_6298, _frontier_6107, _frontier_alt_6131, _unvisited_alt_6147, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_est_6167, _unvisited_use_dense_6152)
                __unvisited_alt_6147_stored_6165 = glam_release!(__unvisited_alt_6147_stored_6165, glam_args)
                __unvisited_alt_6147_stored_6166 = glam_release!(__unvisited_alt_6147_stored_6166, glam_args)
                _unvisited_est_6167 = glam_release!(_unvisited_est_6167, glam_args)
                _unvisited_size_6163 = glam_release!(_unvisited_size_6163, glam_args)
                _unvisited_size_6164 = glam_release!(_unvisited_size_6164, glam_args)
                if _unvisited_use_dense_6152[]
                    _unvisited_nnz_count_6151 = glam_release!(_unvisited_nnz_count_6151, glam_args)
                    unvisited = glam_release!(unvisited, glam_args)
                    unvisited = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(paths, 0), finch_size(paths, 1), ))
                    _unvisited_nnz_count_6151 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_6118_stored_6126, __G_T_6118_stored_6223, __G_T_6118_stored_6253, __G_T_6118_stored_6283, __G_T_6118_stored_6314, __frontier_6107_alt_6195, _G_T_6118, _G_stored_6123, _G_stored_6207, _G_stored_6237, _G_stored_6267, _G_stored_6298, _frontier_6107, _frontier_alt_6131, _unvisited_alt_6147, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_nnz_count_6151, ) = kernel_17a962dfb6a24eaab5a3b670817a71b4(paths, _frontier_alt_6131, _unvisited_alt_6147, __G_T_6118_stored_6126, __G_T_6118_stored_6223, __G_T_6118_stored_6253, __G_T_6118_stored_6283, __G_T_6118_stored_6314, __frontier_6107_alt_6195, _G_T_6118, _G_stored_6123, _G_stored_6207, _G_stored_6237, _G_stored_6267, _G_stored_6298, _frontier_6107, G, H, W, bc_update, d, frontier, nS0, upd, unvisited, _unvisited_nnz_count_6151, finch_size(paths, 0), finch_size(paths, 1))
                    _unvisited_use_dense_6152 = glam_release!(_unvisited_use_dense_6152, glam_args)
                    _unvisited_stored_6168 = glam_nnz(unvisited, _unvisited_nnz_count_6151, 0)
                    _unvisited_stored_6169 = glam_nnz(unvisited, _unvisited_nnz_count_6151, 1)
                    _unvisited_size_6170 = glam_size(unvisited, 0)
                    _unvisited_size_6171 = glam_size(unvisited, 1)
                    _unvisited_use_dense_6152 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _unvisited_to_sparse_6172 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_6118_stored_6126, __G_T_6118_stored_6223, __G_T_6118_stored_6253, __G_T_6118_stored_6283, __G_T_6118_stored_6314, __frontier_6107_alt_6195, _G_T_6118, _G_stored_6123, _G_stored_6207, _G_stored_6237, _G_stored_6267, _G_stored_6298, _frontier_6107, _frontier_alt_6131, _unvisited_alt_6147, _unvisited_to_sparse_6172, _unvisited_use_dense_6152, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_1f570c898b2e4ac895629fa5c9e0c289(_unvisited_stored_6168, _unvisited_stored_6169, _unvisited_size_6170, _unvisited_size_6171, __G_T_6118_stored_6126, __G_T_6118_stored_6223, __G_T_6118_stored_6253, __G_T_6118_stored_6283, __G_T_6118_stored_6314, __frontier_6107_alt_6195, _G_T_6118, _G_stored_6123, _G_stored_6207, _G_stored_6237, _G_stored_6267, _G_stored_6298, _frontier_6107, _frontier_alt_6131, _unvisited_alt_6147, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_use_dense_6152, _unvisited_to_sparse_6172)
                    _unvisited_size_6170 = glam_release!(_unvisited_size_6170, glam_args)
                    _unvisited_size_6171 = glam_release!(_unvisited_size_6171, glam_args)
                    _unvisited_stored_6168 = glam_release!(_unvisited_stored_6168, glam_args)
                    _unvisited_stored_6169 = glam_release!(_unvisited_stored_6169, glam_args)
                    if _unvisited_to_sparse_6172[]
                        _unvisited_to_sparse_6172 = glam_release!(_unvisited_to_sparse_6172, glam_args)
                        _unvisited_alt_6147 = glam_release!(_unvisited_alt_6147, glam_args)
                        _unvisited_alt_6147 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(unvisited, 0), finch_size(unvisited, 1), ))
                        (__G_T_6118_stored_6126, __G_T_6118_stored_6223, __G_T_6118_stored_6253, __G_T_6118_stored_6283, __G_T_6118_stored_6314, __frontier_6107_alt_6195, _G_T_6118, _G_stored_6123, _G_stored_6207, _G_stored_6237, _G_stored_6267, _G_stored_6298, _frontier_6107, _frontier_alt_6131, _unvisited_alt_6147, _unvisited_use_dense_6152, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_b3ed8dc72e704bceb7d3d5b04d92398e(unvisited, __G_T_6118_stored_6126, __G_T_6118_stored_6223, __G_T_6118_stored_6253, __G_T_6118_stored_6283, __G_T_6118_stored_6314, __frontier_6107_alt_6195, _G_T_6118, _G_stored_6123, _G_stored_6207, _G_stored_6237, _G_stored_6267, _G_stored_6298, _frontier_6107, _frontier_alt_6131, _unvisited_use_dense_6152, G, H, W, bc_update, d, frontier, nS0, paths, upd, _unvisited_alt_6147, finch_size(unvisited, 0), finch_size(unvisited, 1))
                    else
                        _unvisited_to_sparse_6172 = glam_release!(_unvisited_to_sparse_6172, glam_args)
                    end
                else
                    (__G_T_6118_stored_6126, __G_T_6118_stored_6223, __G_T_6118_stored_6253, __G_T_6118_stored_6283, __G_T_6118_stored_6314, __frontier_6107_alt_6195, _G_T_6118, _G_stored_6123, _G_stored_6207, _G_stored_6237, _G_stored_6267, _G_stored_6298, _frontier_6107, _frontier_alt_6131, _unvisited_alt_6147, _unvisited_use_dense_6152, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_e31cff4053014a55b76858df1ee6c139(paths, _frontier_alt_6131, _unvisited_alt_6147, __G_T_6118_stored_6126, __G_T_6118_stored_6223, __G_T_6118_stored_6253, __G_T_6118_stored_6283, __G_T_6118_stored_6314, __frontier_6107_alt_6195, _G_T_6118, _G_stored_6123, _G_stored_6207, _G_stored_6237, _G_stored_6267, _G_stored_6298, _frontier_6107, _unvisited_use_dense_6152, G, H, W, bc_update, d, frontier, nS0, unvisited, upd, finch_size(paths, 0), finch_size(paths, 1))
                end
            end
            _unvisited_in_dense_6150 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__G_T_6118_stored_6126, __G_T_6118_stored_6223, __G_T_6118_stored_6253, __G_T_6118_stored_6283, __G_T_6118_stored_6314, __frontier_6107_alt_6195, _G_T_6118, _G_stored_6123, _G_stored_6207, _G_stored_6237, _G_stored_6267, _G_stored_6298, _frontier_6107, _frontier_alt_6131, _unvisited_alt_6147, _unvisited_in_dense_6150, _unvisited_use_dense_6152, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_a04f542b42e142e88354acd114cf459d(_unvisited_use_dense_6152, __G_T_6118_stored_6126, __G_T_6118_stored_6223, __G_T_6118_stored_6253, __G_T_6118_stored_6283, __G_T_6118_stored_6314, __frontier_6107_alt_6195, _G_T_6118, _G_stored_6123, _G_stored_6207, _G_stored_6237, _G_stored_6267, _G_stored_6298, _frontier_6107, _frontier_alt_6131, _unvisited_alt_6147, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_in_dense_6150)
            _frontier_stored_6119 = glam_nnz(_frontier_alt_6131, __frontier_alt_6131_nnz_count_6135, 0)
            if _unvisited_use_dense_6152[]
                _unvisited_use_dense_6152 = glam_release!(_unvisited_use_dense_6152, glam_args)
                _unvisited_stored_6120 = glam_nnz(unvisited, _unvisited_nnz_count_6151, 0)
                _frontier_stored_6121 = glam_nnz(_frontier_alt_6131, __frontier_alt_6131_nnz_count_6135, 1)
                _G_size_6122 = glam_size(G, 0)
                _unvisited_stored_6124 = glam_nnz(unvisited, _unvisited_nnz_count_6151, 1)
                __G_T_6118_size_6125 = glam_size(_G_T_6118, 0)
                _frontier_size_6127 = glam_size(_frontier_alt_6131, 1)
                _push_pull_cost_6128 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _push_pull_cost_6129 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _push_pull_condition_6130 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_6118_stored_6126, __G_T_6118_stored_6223, __G_T_6118_stored_6253, __G_T_6118_stored_6283, __G_T_6118_stored_6314, __frontier_6107_alt_6195, _G_T_6118, _G_stored_6123, _G_stored_6207, _G_stored_6237, _G_stored_6267, _G_stored_6298, _frontier_6107, _frontier_alt_6131, _push_pull_condition_6130, _unvisited_alt_6147, _unvisited_in_dense_6150, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_f7f60e2c1a014ae3a2e36d27e8e218d4(_frontier_stored_6119, _unvisited_stored_6120, _frontier_stored_6121, _G_size_6122, _G_stored_6123, _unvisited_stored_6124, __G_T_6118_size_6125, __G_T_6118_stored_6126, _frontier_size_6127, __G_T_6118_stored_6223, __G_T_6118_stored_6253, __G_T_6118_stored_6283, __G_T_6118_stored_6314, __frontier_6107_alt_6195, _G_T_6118, _G_stored_6207, _G_stored_6237, _G_stored_6267, _G_stored_6298, _frontier_6107, _frontier_alt_6131, _unvisited_alt_6147, _unvisited_in_dense_6150, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _push_pull_cost_6128, _push_pull_cost_6129, _push_pull_condition_6130)
                __G_T_6118_size_6125 = glam_release!(__G_T_6118_size_6125, glam_args)
                _G_size_6122 = glam_release!(_G_size_6122, glam_args)
                _frontier_size_6127 = glam_release!(_frontier_size_6127, glam_args)
                _frontier_stored_6119 = glam_release!(_frontier_stored_6119, glam_args)
                _frontier_stored_6121 = glam_release!(_frontier_stored_6121, glam_args)
                _push_pull_cost_6128 = glam_release!(_push_pull_cost_6128, glam_args)
                _push_pull_cost_6129 = glam_release!(_push_pull_cost_6129, glam_args)
                _unvisited_stored_6120 = glam_release!(_unvisited_stored_6120, glam_args)
                _unvisited_stored_6124 = glam_release!(_unvisited_stored_6124, glam_args)
                if _push_pull_condition_6130[]
                    _push_pull_condition_6130 = glam_release!(_push_pull_condition_6130, glam_args)
                    ___frontier_6107_alt_6195_size_6201 = glam_size(__frontier_6107_alt_6195, 0)
                    ___frontier_6107_alt_6195_size_6202 = glam_size(__frontier_6107_alt_6195, 1)
                    __frontier_alt_6131_size_6203 = glam_size(_frontier_alt_6131, 0)
                    _unvisited_stored_6204 = glam_nnz(unvisited, _unvisited_nnz_count_6151, 0)
                    __frontier_alt_6131_size_6205 = glam_size(_frontier_alt_6131, 1)
                    _G_size_6206 = glam_size(G, 0)
                    _unvisited_stored_6208 = glam_nnz(unvisited, _unvisited_nnz_count_6151, 1)
                    __frontier_6107_est_6209 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    __frontier_6107_use_dense_6200 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_6118_stored_6126, __G_T_6118_stored_6223, __G_T_6118_stored_6253, __G_T_6118_stored_6283, __G_T_6118_stored_6314, __frontier_6107_alt_6195, __frontier_6107_use_dense_6200, _G_T_6118, _G_stored_6123, _G_stored_6207, _G_stored_6237, _G_stored_6267, _G_stored_6298, _frontier_6107, _frontier_alt_6131, _unvisited_alt_6147, _unvisited_in_dense_6150, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_a5ce3f03e2ac48558ef1bcfe906aab02(__frontier_alt_6131_size_6203, _unvisited_stored_6204, __frontier_alt_6131_size_6205, _G_size_6206, _G_stored_6207, _unvisited_stored_6208, ___frontier_6107_alt_6195_size_6201, ___frontier_6107_alt_6195_size_6202, __G_T_6118_stored_6126, __G_T_6118_stored_6223, __G_T_6118_stored_6253, __G_T_6118_stored_6283, __G_T_6118_stored_6314, __frontier_6107_alt_6195, _G_T_6118, _G_stored_6123, _G_stored_6237, _G_stored_6267, _G_stored_6298, _frontier_6107, _frontier_alt_6131, _unvisited_alt_6147, _unvisited_in_dense_6150, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_6107_est_6209, __frontier_6107_use_dense_6200)
                    ___frontier_6107_alt_6195_size_6201 = glam_release!(___frontier_6107_alt_6195_size_6201, glam_args)
                    ___frontier_6107_alt_6195_size_6202 = glam_release!(___frontier_6107_alt_6195_size_6202, glam_args)
                    __frontier_6107_est_6209 = glam_release!(__frontier_6107_est_6209, glam_args)
                    __frontier_alt_6131_size_6203 = glam_release!(__frontier_alt_6131_size_6203, glam_args)
                    __frontier_alt_6131_size_6205 = glam_release!(__frontier_alt_6131_size_6205, glam_args)
                    _G_size_6206 = glam_release!(_G_size_6206, glam_args)
                    _unvisited_stored_6204 = glam_release!(_unvisited_stored_6204, glam_args)
                    _unvisited_stored_6208 = glam_release!(_unvisited_stored_6208, glam_args)
                    if __frontier_6107_use_dense_6200[]
                        ___frontier_6107_alt_6195_nnz_count_6199 = glam_release!(___frontier_6107_alt_6195_nnz_count_6199, glam_args)
                        __frontier_6107_alt_6195 = glam_release!(__frontier_6107_alt_6195, glam_args)
                        __frontier_6107_alt_6195 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_frontier_alt_6131, 0), finch_size(G, 1), ))
                        ___frontier_6107_alt_6195_nnz_count_6199 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (__G_T_6118_stored_6126, __G_T_6118_stored_6223, __G_T_6118_stored_6253, __G_T_6118_stored_6283, __G_T_6118_stored_6314, __frontier_6107_alt_6195, _G_T_6118, _G_stored_6123, _G_stored_6207, _G_stored_6237, _G_stored_6267, _G_stored_6298, _frontier_6107, _frontier_alt_6131, _unvisited_alt_6147, _unvisited_in_dense_6150, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ___frontier_6107_alt_6195_nnz_count_6199, ) = kernel_bb9b936f14774af1853b439767a62e5a(_frontier_alt_6131, G, unvisited, __G_T_6118_stored_6126, __G_T_6118_stored_6223, __G_T_6118_stored_6253, __G_T_6118_stored_6283, __G_T_6118_stored_6314, _G_T_6118, _G_stored_6123, _G_stored_6207, _G_stored_6237, _G_stored_6267, _G_stored_6298, _frontier_6107, _unvisited_alt_6147, _unvisited_in_dense_6150, H, W, bc_update, d, frontier, nS0, paths, upd, __frontier_6107_alt_6195, ___frontier_6107_alt_6195_nnz_count_6199, finch_size(_frontier_alt_6131, 0), finch_size(_frontier_alt_6131, 1), finch_size(G, 1))
                        __frontier_6107_use_dense_6200 = glam_release!(__frontier_6107_use_dense_6200, glam_args)
                        ___frontier_6107_alt_6195_stored_6210 = glam_nnz(__frontier_6107_alt_6195, ___frontier_6107_alt_6195_nnz_count_6199, 0)
                        ___frontier_6107_alt_6195_stored_6211 = glam_nnz(__frontier_6107_alt_6195, ___frontier_6107_alt_6195_nnz_count_6199, 1)
                        ___frontier_6107_alt_6195_size_6212 = glam_size(__frontier_6107_alt_6195, 0)
                        ___frontier_6107_alt_6195_size_6213 = glam_size(__frontier_6107_alt_6195, 1)
                        __frontier_6107_use_dense_6200 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __frontier_6107_to_sparse_6214 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__G_T_6118_stored_6126, __G_T_6118_stored_6223, __G_T_6118_stored_6253, __G_T_6118_stored_6283, __G_T_6118_stored_6314, __frontier_6107_alt_6195, __frontier_6107_to_sparse_6214, __frontier_6107_use_dense_6200, _G_T_6118, _G_stored_6123, _G_stored_6207, _G_stored_6237, _G_stored_6267, _G_stored_6298, _frontier_6107, _frontier_alt_6131, _unvisited_alt_6147, _unvisited_in_dense_6150, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_59c43828820e4c5395c9509a8e951285(___frontier_6107_alt_6195_stored_6210, ___frontier_6107_alt_6195_stored_6211, ___frontier_6107_alt_6195_size_6212, ___frontier_6107_alt_6195_size_6213, __G_T_6118_stored_6126, __G_T_6118_stored_6223, __G_T_6118_stored_6253, __G_T_6118_stored_6283, __G_T_6118_stored_6314, __frontier_6107_alt_6195, _G_T_6118, _G_stored_6123, _G_stored_6207, _G_stored_6237, _G_stored_6267, _G_stored_6298, _frontier_6107, _frontier_alt_6131, _unvisited_alt_6147, _unvisited_in_dense_6150, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_6107_use_dense_6200, __frontier_6107_to_sparse_6214)
                        ___frontier_6107_alt_6195_size_6212 = glam_release!(___frontier_6107_alt_6195_size_6212, glam_args)
                        ___frontier_6107_alt_6195_size_6213 = glam_release!(___frontier_6107_alt_6195_size_6213, glam_args)
                        ___frontier_6107_alt_6195_stored_6210 = glam_release!(___frontier_6107_alt_6195_stored_6210, glam_args)
                        ___frontier_6107_alt_6195_stored_6211 = glam_release!(___frontier_6107_alt_6195_stored_6211, glam_args)
                        if __frontier_6107_to_sparse_6214[]
                            __frontier_6107_to_sparse_6214 = glam_release!(__frontier_6107_to_sparse_6214, glam_args)
                            _frontier_6107 = glam_release!(_frontier_6107, glam_args)
                            _frontier_6107 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_6107_alt_6195, 0), finch_size(__frontier_6107_alt_6195, 1), ))
                            (__G_T_6118_stored_6126, __G_T_6118_stored_6223, __G_T_6118_stored_6253, __G_T_6118_stored_6283, __G_T_6118_stored_6314, __frontier_6107_alt_6195, __frontier_6107_use_dense_6200, _G_T_6118, _G_stored_6123, _G_stored_6207, _G_stored_6237, _G_stored_6267, _G_stored_6298, _frontier_6107, _frontier_alt_6131, _unvisited_alt_6147, _unvisited_in_dense_6150, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_e093668936d34548939ee4f7206ba324(__frontier_6107_alt_6195, __G_T_6118_stored_6126, __G_T_6118_stored_6223, __G_T_6118_stored_6253, __G_T_6118_stored_6283, __G_T_6118_stored_6314, __frontier_6107_use_dense_6200, _G_T_6118, _G_stored_6123, _G_stored_6207, _G_stored_6237, _G_stored_6267, _G_stored_6298, _frontier_alt_6131, _unvisited_alt_6147, _unvisited_in_dense_6150, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_6107, finch_size(__frontier_6107_alt_6195, 0), finch_size(__frontier_6107_alt_6195, 1))
                        else
                            __frontier_6107_to_sparse_6214 = glam_release!(__frontier_6107_to_sparse_6214, glam_args)
                        end
                    else
                        _frontier_6107 = glam_release!(_frontier_6107, glam_args)
                        _frontier_6107 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_frontier_alt_6131, 0), finch_size(G, 1), ))
                        (__G_T_6118_stored_6126, __G_T_6118_stored_6223, __G_T_6118_stored_6253, __G_T_6118_stored_6283, __G_T_6118_stored_6314, __frontier_6107_alt_6195, __frontier_6107_use_dense_6200, _G_T_6118, _G_stored_6123, _G_stored_6207, _G_stored_6237, _G_stored_6267, _G_stored_6298, _frontier_6107, _frontier_alt_6131, _unvisited_alt_6147, _unvisited_in_dense_6150, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_509aaa1b6b4a4a3985d85290cb0f6d98(_frontier_alt_6131, G, unvisited, __G_T_6118_stored_6126, __G_T_6118_stored_6223, __G_T_6118_stored_6253, __G_T_6118_stored_6283, __G_T_6118_stored_6314, __frontier_6107_alt_6195, __frontier_6107_use_dense_6200, _G_T_6118, _G_stored_6123, _G_stored_6207, _G_stored_6237, _G_stored_6267, _G_stored_6298, _unvisited_alt_6147, _unvisited_in_dense_6150, H, W, bc_update, d, frontier, nS0, paths, upd, _frontier_6107, finch_size(_frontier_alt_6131, 0), finch_size(_frontier_alt_6131, 1), finch_size(G, 1))
                    end
                    __frontier_6107_in_dense_6198 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_6118_stored_6126, __G_T_6118_stored_6223, __G_T_6118_stored_6253, __G_T_6118_stored_6283, __G_T_6118_stored_6314, __frontier_6107_alt_6195, __frontier_6107_in_dense_6198, _G_T_6118, _G_stored_6123, _G_stored_6207, _G_stored_6237, _G_stored_6267, _G_stored_6298, _frontier_6107, _frontier_alt_6131, _unvisited_alt_6147, _unvisited_in_dense_6150, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_473b52a6050b4b34bf393a1dc7bd20e7(__frontier_6107_use_dense_6200, __G_T_6118_stored_6126, __G_T_6118_stored_6223, __G_T_6118_stored_6253, __G_T_6118_stored_6283, __G_T_6118_stored_6314, __frontier_6107_alt_6195, _G_T_6118, _G_stored_6123, _G_stored_6207, _G_stored_6237, _G_stored_6267, _G_stored_6298, _frontier_6107, _frontier_alt_6131, _unvisited_alt_6147, _unvisited_in_dense_6150, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_6107_in_dense_6198)
                    __frontier_6107_use_dense_6200 = glam_release!(__frontier_6107_use_dense_6200, glam_args)
                else
                    _push_pull_condition_6130 = glam_release!(_push_pull_condition_6130, glam_args)
                    ___frontier_6107_alt_6195_size_6216 = glam_size(__frontier_6107_alt_6195, 0)
                    ___frontier_6107_alt_6195_size_6217 = glam_size(__frontier_6107_alt_6195, 1)
                    __frontier_alt_6131_size_6218 = glam_size(_frontier_alt_6131, 0)
                    _unvisited_stored_6219 = glam_nnz(unvisited, _unvisited_nnz_count_6151, 0)
                    __G_T_6118_size_6220 = glam_size(_G_T_6118, 0)
                    _unvisited_stored_6221 = glam_nnz(unvisited, _unvisited_nnz_count_6151, 1)
                    __frontier_alt_6131_size_6222 = glam_size(_frontier_alt_6131, 1)
                    __frontier_6107_est_6224 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    __frontier_6107_use_dense_6215 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_6118_stored_6126, __G_T_6118_stored_6223, __G_T_6118_stored_6253, __G_T_6118_stored_6283, __G_T_6118_stored_6314, __frontier_6107_alt_6195, __frontier_6107_use_dense_6215, _G_T_6118, _G_stored_6123, _G_stored_6207, _G_stored_6237, _G_stored_6267, _G_stored_6298, _frontier_6107, _frontier_alt_6131, _unvisited_alt_6147, _unvisited_in_dense_6150, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_2a6b3666a4154f26bcdc1f5a3f5da718(__frontier_alt_6131_size_6218, _unvisited_stored_6219, __G_T_6118_size_6220, _unvisited_stored_6221, __frontier_alt_6131_size_6222, __G_T_6118_stored_6223, ___frontier_6107_alt_6195_size_6216, ___frontier_6107_alt_6195_size_6217, __G_T_6118_stored_6126, __G_T_6118_stored_6253, __G_T_6118_stored_6283, __G_T_6118_stored_6314, __frontier_6107_alt_6195, _G_T_6118, _G_stored_6123, _G_stored_6207, _G_stored_6237, _G_stored_6267, _G_stored_6298, _frontier_6107, _frontier_alt_6131, _unvisited_alt_6147, _unvisited_in_dense_6150, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_6107_est_6224, __frontier_6107_use_dense_6215)
                    ___frontier_6107_alt_6195_size_6216 = glam_release!(___frontier_6107_alt_6195_size_6216, glam_args)
                    ___frontier_6107_alt_6195_size_6217 = glam_release!(___frontier_6107_alt_6195_size_6217, glam_args)
                    __G_T_6118_size_6220 = glam_release!(__G_T_6118_size_6220, glam_args)
                    __frontier_6107_est_6224 = glam_release!(__frontier_6107_est_6224, glam_args)
                    __frontier_alt_6131_size_6218 = glam_release!(__frontier_alt_6131_size_6218, glam_args)
                    __frontier_alt_6131_size_6222 = glam_release!(__frontier_alt_6131_size_6222, glam_args)
                    _unvisited_stored_6219 = glam_release!(_unvisited_stored_6219, glam_args)
                    _unvisited_stored_6221 = glam_release!(_unvisited_stored_6221, glam_args)
                    if __frontier_6107_use_dense_6215[]
                        ___frontier_6107_alt_6195_nnz_count_6199 = glam_release!(___frontier_6107_alt_6195_nnz_count_6199, glam_args)
                        __frontier_6107_alt_6195 = glam_release!(__frontier_6107_alt_6195, glam_args)
                        __frontier_6107_alt_6195 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_frontier_alt_6131, 0), finch_size(_G_T_6118, 0), ))
                        ___frontier_6107_alt_6195_nnz_count_6199 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        _short_circuit_8506 = Finch.ShortCircuitScalar{0.0, Float64}()
                        (__G_T_6118_stored_6126, __G_T_6118_stored_6223, __G_T_6118_stored_6253, __G_T_6118_stored_6283, __G_T_6118_stored_6314, __frontier_6107_alt_6195, _G_T_6118, _G_stored_6123, _G_stored_6207, _G_stored_6237, _G_stored_6267, _G_stored_6298, _frontier_6107, _frontier_alt_6131, _unvisited_alt_6147, _unvisited_in_dense_6150, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ___frontier_6107_alt_6195_nnz_count_6199, ) = kernel_ab2b8bf001cb4b95b88fcc016e048feb(_frontier_alt_6131, _G_T_6118, unvisited, __G_T_6118_stored_6126, __G_T_6118_stored_6223, __G_T_6118_stored_6253, __G_T_6118_stored_6283, __G_T_6118_stored_6314, _G_stored_6123, _G_stored_6207, _G_stored_6237, _G_stored_6267, _G_stored_6298, _frontier_6107, _unvisited_alt_6147, _unvisited_in_dense_6150, G, H, W, bc_update, d, frontier, nS0, paths, upd, __frontier_6107_alt_6195, ___frontier_6107_alt_6195_nnz_count_6199, _short_circuit_8506, finch_size(_frontier_alt_6131, 0), finch_size(_frontier_alt_6131, 1), finch_size(_G_T_6118, 0))
                        __frontier_6107_use_dense_6215 = glam_release!(__frontier_6107_use_dense_6215, glam_args)
                        _short_circuit_8506 = glam_release!(_short_circuit_8506, glam_args)
                        ___frontier_6107_alt_6195_stored_6225 = glam_nnz(__frontier_6107_alt_6195, ___frontier_6107_alt_6195_nnz_count_6199, 0)
                        ___frontier_6107_alt_6195_stored_6226 = glam_nnz(__frontier_6107_alt_6195, ___frontier_6107_alt_6195_nnz_count_6199, 1)
                        ___frontier_6107_alt_6195_size_6227 = glam_size(__frontier_6107_alt_6195, 0)
                        ___frontier_6107_alt_6195_size_6228 = glam_size(__frontier_6107_alt_6195, 1)
                        __frontier_6107_use_dense_6215 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __frontier_6107_to_sparse_6229 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__G_T_6118_stored_6126, __G_T_6118_stored_6223, __G_T_6118_stored_6253, __G_T_6118_stored_6283, __G_T_6118_stored_6314, __frontier_6107_alt_6195, __frontier_6107_to_sparse_6229, __frontier_6107_use_dense_6215, _G_T_6118, _G_stored_6123, _G_stored_6207, _G_stored_6237, _G_stored_6267, _G_stored_6298, _frontier_6107, _frontier_alt_6131, _unvisited_alt_6147, _unvisited_in_dense_6150, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_59c43828820e4c5395c9509a8e951285(___frontier_6107_alt_6195_stored_6225, ___frontier_6107_alt_6195_stored_6226, ___frontier_6107_alt_6195_size_6227, ___frontier_6107_alt_6195_size_6228, __G_T_6118_stored_6126, __G_T_6118_stored_6223, __G_T_6118_stored_6253, __G_T_6118_stored_6283, __G_T_6118_stored_6314, __frontier_6107_alt_6195, _G_T_6118, _G_stored_6123, _G_stored_6207, _G_stored_6237, _G_stored_6267, _G_stored_6298, _frontier_6107, _frontier_alt_6131, _unvisited_alt_6147, _unvisited_in_dense_6150, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_6107_use_dense_6215, __frontier_6107_to_sparse_6229)
                        ___frontier_6107_alt_6195_size_6227 = glam_release!(___frontier_6107_alt_6195_size_6227, glam_args)
                        ___frontier_6107_alt_6195_size_6228 = glam_release!(___frontier_6107_alt_6195_size_6228, glam_args)
                        ___frontier_6107_alt_6195_stored_6225 = glam_release!(___frontier_6107_alt_6195_stored_6225, glam_args)
                        ___frontier_6107_alt_6195_stored_6226 = glam_release!(___frontier_6107_alt_6195_stored_6226, glam_args)
                        if __frontier_6107_to_sparse_6229[]
                            __frontier_6107_to_sparse_6229 = glam_release!(__frontier_6107_to_sparse_6229, glam_args)
                            _frontier_6107 = glam_release!(_frontier_6107, glam_args)
                            _frontier_6107 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_6107_alt_6195, 0), finch_size(__frontier_6107_alt_6195, 1), ))
                            (__G_T_6118_stored_6126, __G_T_6118_stored_6223, __G_T_6118_stored_6253, __G_T_6118_stored_6283, __G_T_6118_stored_6314, __frontier_6107_alt_6195, __frontier_6107_use_dense_6215, _G_T_6118, _G_stored_6123, _G_stored_6207, _G_stored_6237, _G_stored_6267, _G_stored_6298, _frontier_6107, _frontier_alt_6131, _unvisited_alt_6147, _unvisited_in_dense_6150, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_e093668936d34548939ee4f7206ba324(__frontier_6107_alt_6195, __G_T_6118_stored_6126, __G_T_6118_stored_6223, __G_T_6118_stored_6253, __G_T_6118_stored_6283, __G_T_6118_stored_6314, __frontier_6107_use_dense_6215, _G_T_6118, _G_stored_6123, _G_stored_6207, _G_stored_6237, _G_stored_6267, _G_stored_6298, _frontier_alt_6131, _unvisited_alt_6147, _unvisited_in_dense_6150, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_6107, finch_size(__frontier_6107_alt_6195, 0), finch_size(__frontier_6107_alt_6195, 1))
                        else
                            __frontier_6107_to_sparse_6229 = glam_release!(__frontier_6107_to_sparse_6229, glam_args)
                        end
                    else
                        _frontier_6107 = glam_release!(_frontier_6107, glam_args)
                        _frontier_6107 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_frontier_alt_6131, 0), finch_size(_G_T_6118, 0), ))
                        _short_circuit_8593 = Finch.ShortCircuitScalar{0.0, Float64}()
                        (__G_T_6118_stored_6126, __G_T_6118_stored_6223, __G_T_6118_stored_6253, __G_T_6118_stored_6283, __G_T_6118_stored_6314, __frontier_6107_alt_6195, __frontier_6107_use_dense_6215, _G_T_6118, _G_stored_6123, _G_stored_6207, _G_stored_6237, _G_stored_6267, _G_stored_6298, _frontier_6107, _frontier_alt_6131, _unvisited_alt_6147, _unvisited_in_dense_6150, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_4d1fdea4ae964f5f84bf069cdb574088(_frontier_alt_6131, _G_T_6118, unvisited, __G_T_6118_stored_6126, __G_T_6118_stored_6223, __G_T_6118_stored_6253, __G_T_6118_stored_6283, __G_T_6118_stored_6314, __frontier_6107_alt_6195, __frontier_6107_use_dense_6215, _G_stored_6123, _G_stored_6207, _G_stored_6237, _G_stored_6267, _G_stored_6298, _unvisited_alt_6147, _unvisited_in_dense_6150, G, H, W, bc_update, d, frontier, nS0, paths, upd, _frontier_6107, _short_circuit_8593, finch_size(_frontier_alt_6131, 0), finch_size(_frontier_alt_6131, 1), finch_size(_G_T_6118, 0))
                        _short_circuit_8593 = glam_release!(_short_circuit_8593, glam_args)
                    end
                    __frontier_6107_in_dense_6198 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_6118_stored_6126, __G_T_6118_stored_6223, __G_T_6118_stored_6253, __G_T_6118_stored_6283, __G_T_6118_stored_6314, __frontier_6107_alt_6195, __frontier_6107_in_dense_6198, _G_T_6118, _G_stored_6123, _G_stored_6207, _G_stored_6237, _G_stored_6267, _G_stored_6298, _frontier_6107, _frontier_alt_6131, _unvisited_alt_6147, _unvisited_in_dense_6150, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_473b52a6050b4b34bf393a1dc7bd20e7(__frontier_6107_use_dense_6215, __G_T_6118_stored_6126, __G_T_6118_stored_6223, __G_T_6118_stored_6253, __G_T_6118_stored_6283, __G_T_6118_stored_6314, __frontier_6107_alt_6195, _G_T_6118, _G_stored_6123, _G_stored_6207, _G_stored_6237, _G_stored_6267, _G_stored_6298, _frontier_6107, _frontier_alt_6131, _unvisited_alt_6147, _unvisited_in_dense_6150, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_6107_in_dense_6198)
                    __frontier_6107_use_dense_6215 = glam_release!(__frontier_6107_use_dense_6215, glam_args)
                end
            else
                _unvisited_use_dense_6152 = glam_release!(_unvisited_use_dense_6152, glam_args)
                _unvisited_stored_6120 = glam_dimension_size(_unvisited_alt_6147, 0)
                _frontier_stored_6121 = glam_nnz(_frontier_alt_6131, __frontier_alt_6131_nnz_count_6135, 1)
                _G_size_6122 = glam_size(G, 0)
                _unvisited_stored_6124 = glam_dimension_size(_unvisited_alt_6147, 1)
                __G_T_6118_size_6125 = glam_size(_G_T_6118, 0)
                _frontier_size_6127 = glam_size(_frontier_alt_6131, 1)
                _push_pull_cost_6128 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _push_pull_cost_6129 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _push_pull_condition_6130 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_6118_stored_6126, __G_T_6118_stored_6223, __G_T_6118_stored_6253, __G_T_6118_stored_6283, __G_T_6118_stored_6314, __frontier_6107_alt_6195, _G_T_6118, _G_stored_6123, _G_stored_6207, _G_stored_6237, _G_stored_6267, _G_stored_6298, _frontier_6107, _frontier_alt_6131, _push_pull_condition_6130, _unvisited_alt_6147, _unvisited_in_dense_6150, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_f7f60e2c1a014ae3a2e36d27e8e218d4(_frontier_stored_6119, _unvisited_stored_6120, _frontier_stored_6121, _G_size_6122, _G_stored_6123, _unvisited_stored_6124, __G_T_6118_size_6125, __G_T_6118_stored_6126, _frontier_size_6127, __G_T_6118_stored_6223, __G_T_6118_stored_6253, __G_T_6118_stored_6283, __G_T_6118_stored_6314, __frontier_6107_alt_6195, _G_T_6118, _G_stored_6207, _G_stored_6237, _G_stored_6267, _G_stored_6298, _frontier_6107, _frontier_alt_6131, _unvisited_alt_6147, _unvisited_in_dense_6150, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _push_pull_cost_6128, _push_pull_cost_6129, _push_pull_condition_6130)
                __G_T_6118_size_6125 = glam_release!(__G_T_6118_size_6125, glam_args)
                _G_size_6122 = glam_release!(_G_size_6122, glam_args)
                _frontier_size_6127 = glam_release!(_frontier_size_6127, glam_args)
                _frontier_stored_6119 = glam_release!(_frontier_stored_6119, glam_args)
                _frontier_stored_6121 = glam_release!(_frontier_stored_6121, glam_args)
                _push_pull_cost_6128 = glam_release!(_push_pull_cost_6128, glam_args)
                _push_pull_cost_6129 = glam_release!(_push_pull_cost_6129, glam_args)
                _unvisited_stored_6120 = glam_release!(_unvisited_stored_6120, glam_args)
                _unvisited_stored_6124 = glam_release!(_unvisited_stored_6124, glam_args)
                if _push_pull_condition_6130[]
                    _push_pull_condition_6130 = glam_release!(_push_pull_condition_6130, glam_args)
                    ___frontier_6107_alt_6195_size_6231 = glam_size(__frontier_6107_alt_6195, 0)
                    ___frontier_6107_alt_6195_size_6232 = glam_size(__frontier_6107_alt_6195, 1)
                    __frontier_alt_6131_size_6233 = glam_size(_frontier_alt_6131, 0)
                    __unvisited_alt_6147_size_6234 = glam_size(_unvisited_alt_6147, 0)
                    __frontier_alt_6131_size_6235 = glam_size(_frontier_alt_6131, 1)
                    _G_size_6236 = glam_size(G, 0)
                    __unvisited_alt_6147_stored_6238 = glam_dimension_size(_unvisited_alt_6147, 1)
                    __frontier_6107_est_6239 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    __frontier_6107_use_dense_6230 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_6118_stored_6126, __G_T_6118_stored_6223, __G_T_6118_stored_6253, __G_T_6118_stored_6283, __G_T_6118_stored_6314, __frontier_6107_alt_6195, __frontier_6107_use_dense_6230, _G_T_6118, _G_stored_6123, _G_stored_6207, _G_stored_6237, _G_stored_6267, _G_stored_6298, _frontier_6107, _frontier_alt_6131, _unvisited_alt_6147, _unvisited_in_dense_6150, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_e2627f763ac04fd08e68bf92e4505e46(__frontier_alt_6131_size_6233, __unvisited_alt_6147_size_6234, __frontier_alt_6131_size_6235, _G_size_6236, _G_stored_6237, __unvisited_alt_6147_stored_6238, ___frontier_6107_alt_6195_size_6231, ___frontier_6107_alt_6195_size_6232, __G_T_6118_stored_6126, __G_T_6118_stored_6223, __G_T_6118_stored_6253, __G_T_6118_stored_6283, __G_T_6118_stored_6314, __frontier_6107_alt_6195, _G_T_6118, _G_stored_6123, _G_stored_6207, _G_stored_6267, _G_stored_6298, _frontier_6107, _frontier_alt_6131, _unvisited_alt_6147, _unvisited_in_dense_6150, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_6107_est_6239, __frontier_6107_use_dense_6230)
                    ___frontier_6107_alt_6195_size_6231 = glam_release!(___frontier_6107_alt_6195_size_6231, glam_args)
                    ___frontier_6107_alt_6195_size_6232 = glam_release!(___frontier_6107_alt_6195_size_6232, glam_args)
                    __frontier_6107_est_6239 = glam_release!(__frontier_6107_est_6239, glam_args)
                    __frontier_alt_6131_size_6233 = glam_release!(__frontier_alt_6131_size_6233, glam_args)
                    __frontier_alt_6131_size_6235 = glam_release!(__frontier_alt_6131_size_6235, glam_args)
                    __unvisited_alt_6147_size_6234 = glam_release!(__unvisited_alt_6147_size_6234, glam_args)
                    __unvisited_alt_6147_stored_6238 = glam_release!(__unvisited_alt_6147_stored_6238, glam_args)
                    _G_size_6236 = glam_release!(_G_size_6236, glam_args)
                    if __frontier_6107_use_dense_6230[]
                        ___frontier_6107_alt_6195_nnz_count_6199 = glam_release!(___frontier_6107_alt_6195_nnz_count_6199, glam_args)
                        __frontier_6107_alt_6195 = glam_release!(__frontier_6107_alt_6195, glam_args)
                        __frontier_6107_alt_6195 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_frontier_alt_6131, 0), finch_size(G, 1), ))
                        ___frontier_6107_alt_6195_nnz_count_6199 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (__G_T_6118_stored_6126, __G_T_6118_stored_6223, __G_T_6118_stored_6253, __G_T_6118_stored_6283, __G_T_6118_stored_6314, __frontier_6107_alt_6195, _G_T_6118, _G_stored_6123, _G_stored_6207, _G_stored_6237, _G_stored_6267, _G_stored_6298, _frontier_6107, _frontier_alt_6131, _unvisited_alt_6147, _unvisited_in_dense_6150, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ___frontier_6107_alt_6195_nnz_count_6199, ) = kernel_4655eba8822244029a6dac5c2d7c62e6(_frontier_alt_6131, G, _unvisited_alt_6147, __G_T_6118_stored_6126, __G_T_6118_stored_6223, __G_T_6118_stored_6253, __G_T_6118_stored_6283, __G_T_6118_stored_6314, _G_T_6118, _G_stored_6123, _G_stored_6207, _G_stored_6237, _G_stored_6267, _G_stored_6298, _frontier_6107, _unvisited_in_dense_6150, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_6107_alt_6195, ___frontier_6107_alt_6195_nnz_count_6199, finch_size(_frontier_alt_6131, 0), finch_size(_frontier_alt_6131, 1), finch_size(G, 1))
                        __frontier_6107_use_dense_6230 = glam_release!(__frontier_6107_use_dense_6230, glam_args)
                        ___frontier_6107_alt_6195_stored_6240 = glam_nnz(__frontier_6107_alt_6195, ___frontier_6107_alt_6195_nnz_count_6199, 0)
                        ___frontier_6107_alt_6195_stored_6241 = glam_nnz(__frontier_6107_alt_6195, ___frontier_6107_alt_6195_nnz_count_6199, 1)
                        ___frontier_6107_alt_6195_size_6242 = glam_size(__frontier_6107_alt_6195, 0)
                        ___frontier_6107_alt_6195_size_6243 = glam_size(__frontier_6107_alt_6195, 1)
                        __frontier_6107_use_dense_6230 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __frontier_6107_to_sparse_6244 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__G_T_6118_stored_6126, __G_T_6118_stored_6223, __G_T_6118_stored_6253, __G_T_6118_stored_6283, __G_T_6118_stored_6314, __frontier_6107_alt_6195, __frontier_6107_to_sparse_6244, __frontier_6107_use_dense_6230, _G_T_6118, _G_stored_6123, _G_stored_6207, _G_stored_6237, _G_stored_6267, _G_stored_6298, _frontier_6107, _frontier_alt_6131, _unvisited_alt_6147, _unvisited_in_dense_6150, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_59c43828820e4c5395c9509a8e951285(___frontier_6107_alt_6195_stored_6240, ___frontier_6107_alt_6195_stored_6241, ___frontier_6107_alt_6195_size_6242, ___frontier_6107_alt_6195_size_6243, __G_T_6118_stored_6126, __G_T_6118_stored_6223, __G_T_6118_stored_6253, __G_T_6118_stored_6283, __G_T_6118_stored_6314, __frontier_6107_alt_6195, _G_T_6118, _G_stored_6123, _G_stored_6207, _G_stored_6237, _G_stored_6267, _G_stored_6298, _frontier_6107, _frontier_alt_6131, _unvisited_alt_6147, _unvisited_in_dense_6150, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_6107_use_dense_6230, __frontier_6107_to_sparse_6244)
                        ___frontier_6107_alt_6195_size_6242 = glam_release!(___frontier_6107_alt_6195_size_6242, glam_args)
                        ___frontier_6107_alt_6195_size_6243 = glam_release!(___frontier_6107_alt_6195_size_6243, glam_args)
                        ___frontier_6107_alt_6195_stored_6240 = glam_release!(___frontier_6107_alt_6195_stored_6240, glam_args)
                        ___frontier_6107_alt_6195_stored_6241 = glam_release!(___frontier_6107_alt_6195_stored_6241, glam_args)
                        if __frontier_6107_to_sparse_6244[]
                            __frontier_6107_to_sparse_6244 = glam_release!(__frontier_6107_to_sparse_6244, glam_args)
                            _frontier_6107 = glam_release!(_frontier_6107, glam_args)
                            _frontier_6107 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_6107_alt_6195, 0), finch_size(__frontier_6107_alt_6195, 1), ))
                            (__G_T_6118_stored_6126, __G_T_6118_stored_6223, __G_T_6118_stored_6253, __G_T_6118_stored_6283, __G_T_6118_stored_6314, __frontier_6107_alt_6195, __frontier_6107_use_dense_6230, _G_T_6118, _G_stored_6123, _G_stored_6207, _G_stored_6237, _G_stored_6267, _G_stored_6298, _frontier_6107, _frontier_alt_6131, _unvisited_alt_6147, _unvisited_in_dense_6150, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_e093668936d34548939ee4f7206ba324(__frontier_6107_alt_6195, __G_T_6118_stored_6126, __G_T_6118_stored_6223, __G_T_6118_stored_6253, __G_T_6118_stored_6283, __G_T_6118_stored_6314, __frontier_6107_use_dense_6230, _G_T_6118, _G_stored_6123, _G_stored_6207, _G_stored_6237, _G_stored_6267, _G_stored_6298, _frontier_alt_6131, _unvisited_alt_6147, _unvisited_in_dense_6150, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_6107, finch_size(__frontier_6107_alt_6195, 0), finch_size(__frontier_6107_alt_6195, 1))
                        else
                            __frontier_6107_to_sparse_6244 = glam_release!(__frontier_6107_to_sparse_6244, glam_args)
                        end
                    else
                        _frontier_6107 = glam_release!(_frontier_6107, glam_args)
                        _frontier_6107 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_frontier_alt_6131, 0), finch_size(G, 1), ))
                        (__G_T_6118_stored_6126, __G_T_6118_stored_6223, __G_T_6118_stored_6253, __G_T_6118_stored_6283, __G_T_6118_stored_6314, __frontier_6107_alt_6195, __frontier_6107_use_dense_6230, _G_T_6118, _G_stored_6123, _G_stored_6207, _G_stored_6237, _G_stored_6267, _G_stored_6298, _frontier_6107, _frontier_alt_6131, _unvisited_alt_6147, _unvisited_in_dense_6150, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_61e6591beb90471095f55497bb4b1b4d(_frontier_alt_6131, G, _unvisited_alt_6147, __G_T_6118_stored_6126, __G_T_6118_stored_6223, __G_T_6118_stored_6253, __G_T_6118_stored_6283, __G_T_6118_stored_6314, __frontier_6107_alt_6195, __frontier_6107_use_dense_6230, _G_T_6118, _G_stored_6123, _G_stored_6207, _G_stored_6237, _G_stored_6267, _G_stored_6298, _unvisited_in_dense_6150, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_6107, finch_size(_frontier_alt_6131, 0), finch_size(_frontier_alt_6131, 1), finch_size(G, 1))
                    end
                    __frontier_6107_in_dense_6198 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_6118_stored_6126, __G_T_6118_stored_6223, __G_T_6118_stored_6253, __G_T_6118_stored_6283, __G_T_6118_stored_6314, __frontier_6107_alt_6195, __frontier_6107_in_dense_6198, _G_T_6118, _G_stored_6123, _G_stored_6207, _G_stored_6237, _G_stored_6267, _G_stored_6298, _frontier_6107, _frontier_alt_6131, _unvisited_alt_6147, _unvisited_in_dense_6150, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_473b52a6050b4b34bf393a1dc7bd20e7(__frontier_6107_use_dense_6230, __G_T_6118_stored_6126, __G_T_6118_stored_6223, __G_T_6118_stored_6253, __G_T_6118_stored_6283, __G_T_6118_stored_6314, __frontier_6107_alt_6195, _G_T_6118, _G_stored_6123, _G_stored_6207, _G_stored_6237, _G_stored_6267, _G_stored_6298, _frontier_6107, _frontier_alt_6131, _unvisited_alt_6147, _unvisited_in_dense_6150, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_6107_in_dense_6198)
                    __frontier_6107_use_dense_6230 = glam_release!(__frontier_6107_use_dense_6230, glam_args)
                else
                    _push_pull_condition_6130 = glam_release!(_push_pull_condition_6130, glam_args)
                    ___frontier_6107_alt_6195_size_6246 = glam_size(__frontier_6107_alt_6195, 0)
                    ___frontier_6107_alt_6195_size_6247 = glam_size(__frontier_6107_alt_6195, 1)
                    __frontier_alt_6131_size_6248 = glam_size(_frontier_alt_6131, 0)
                    __unvisited_alt_6147_size_6249 = glam_size(_unvisited_alt_6147, 0)
                    __G_T_6118_size_6250 = glam_size(_G_T_6118, 0)
                    __unvisited_alt_6147_stored_6251 = glam_dimension_size(_unvisited_alt_6147, 1)
                    __frontier_alt_6131_size_6252 = glam_size(_frontier_alt_6131, 1)
                    __frontier_6107_est_6254 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    __frontier_6107_use_dense_6245 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_6118_stored_6126, __G_T_6118_stored_6223, __G_T_6118_stored_6253, __G_T_6118_stored_6283, __G_T_6118_stored_6314, __frontier_6107_alt_6195, __frontier_6107_use_dense_6245, _G_T_6118, _G_stored_6123, _G_stored_6207, _G_stored_6237, _G_stored_6267, _G_stored_6298, _frontier_6107, _frontier_alt_6131, _unvisited_alt_6147, _unvisited_in_dense_6150, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_4fcec86988734a9197235c101ea46a11(__frontier_alt_6131_size_6248, __unvisited_alt_6147_size_6249, __G_T_6118_size_6250, __unvisited_alt_6147_stored_6251, __frontier_alt_6131_size_6252, __G_T_6118_stored_6253, ___frontier_6107_alt_6195_size_6246, ___frontier_6107_alt_6195_size_6247, __G_T_6118_stored_6126, __G_T_6118_stored_6223, __G_T_6118_stored_6283, __G_T_6118_stored_6314, __frontier_6107_alt_6195, _G_T_6118, _G_stored_6123, _G_stored_6207, _G_stored_6237, _G_stored_6267, _G_stored_6298, _frontier_6107, _frontier_alt_6131, _unvisited_alt_6147, _unvisited_in_dense_6150, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_6107_est_6254, __frontier_6107_use_dense_6245)
                    ___frontier_6107_alt_6195_size_6246 = glam_release!(___frontier_6107_alt_6195_size_6246, glam_args)
                    ___frontier_6107_alt_6195_size_6247 = glam_release!(___frontier_6107_alt_6195_size_6247, glam_args)
                    __G_T_6118_size_6250 = glam_release!(__G_T_6118_size_6250, glam_args)
                    __frontier_6107_est_6254 = glam_release!(__frontier_6107_est_6254, glam_args)
                    __frontier_alt_6131_size_6248 = glam_release!(__frontier_alt_6131_size_6248, glam_args)
                    __frontier_alt_6131_size_6252 = glam_release!(__frontier_alt_6131_size_6252, glam_args)
                    __unvisited_alt_6147_size_6249 = glam_release!(__unvisited_alt_6147_size_6249, glam_args)
                    __unvisited_alt_6147_stored_6251 = glam_release!(__unvisited_alt_6147_stored_6251, glam_args)
                    if __frontier_6107_use_dense_6245[]
                        ___frontier_6107_alt_6195_nnz_count_6199 = glam_release!(___frontier_6107_alt_6195_nnz_count_6199, glam_args)
                        __frontier_6107_alt_6195 = glam_release!(__frontier_6107_alt_6195, glam_args)
                        __frontier_6107_alt_6195 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_frontier_alt_6131, 0), finch_size(_G_T_6118, 0), ))
                        ___frontier_6107_alt_6195_nnz_count_6199 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        _short_circuit_9657 = Finch.ShortCircuitScalar{0.0, Float64}()
                        (__G_T_6118_stored_6126, __G_T_6118_stored_6223, __G_T_6118_stored_6253, __G_T_6118_stored_6283, __G_T_6118_stored_6314, __frontier_6107_alt_6195, _G_T_6118, _G_stored_6123, _G_stored_6207, _G_stored_6237, _G_stored_6267, _G_stored_6298, _frontier_6107, _frontier_alt_6131, _unvisited_alt_6147, _unvisited_in_dense_6150, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ___frontier_6107_alt_6195_nnz_count_6199, ) = kernel_cda2bdad038a48b2926485327a8d0f19(_frontier_alt_6131, _G_T_6118, _unvisited_alt_6147, __G_T_6118_stored_6126, __G_T_6118_stored_6223, __G_T_6118_stored_6253, __G_T_6118_stored_6283, __G_T_6118_stored_6314, _G_stored_6123, _G_stored_6207, _G_stored_6237, _G_stored_6267, _G_stored_6298, _frontier_6107, _unvisited_in_dense_6150, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_6107_alt_6195, ___frontier_6107_alt_6195_nnz_count_6199, _short_circuit_9657, finch_size(_frontier_alt_6131, 0), finch_size(_frontier_alt_6131, 1), finch_size(_G_T_6118, 0))
                        __frontier_6107_use_dense_6245 = glam_release!(__frontier_6107_use_dense_6245, glam_args)
                        _short_circuit_9657 = glam_release!(_short_circuit_9657, glam_args)
                        ___frontier_6107_alt_6195_stored_6255 = glam_nnz(__frontier_6107_alt_6195, ___frontier_6107_alt_6195_nnz_count_6199, 0)
                        ___frontier_6107_alt_6195_stored_6256 = glam_nnz(__frontier_6107_alt_6195, ___frontier_6107_alt_6195_nnz_count_6199, 1)
                        ___frontier_6107_alt_6195_size_6257 = glam_size(__frontier_6107_alt_6195, 0)
                        ___frontier_6107_alt_6195_size_6258 = glam_size(__frontier_6107_alt_6195, 1)
                        __frontier_6107_use_dense_6245 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __frontier_6107_to_sparse_6259 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__G_T_6118_stored_6126, __G_T_6118_stored_6223, __G_T_6118_stored_6253, __G_T_6118_stored_6283, __G_T_6118_stored_6314, __frontier_6107_alt_6195, __frontier_6107_to_sparse_6259, __frontier_6107_use_dense_6245, _G_T_6118, _G_stored_6123, _G_stored_6207, _G_stored_6237, _G_stored_6267, _G_stored_6298, _frontier_6107, _frontier_alt_6131, _unvisited_alt_6147, _unvisited_in_dense_6150, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_59c43828820e4c5395c9509a8e951285(___frontier_6107_alt_6195_stored_6255, ___frontier_6107_alt_6195_stored_6256, ___frontier_6107_alt_6195_size_6257, ___frontier_6107_alt_6195_size_6258, __G_T_6118_stored_6126, __G_T_6118_stored_6223, __G_T_6118_stored_6253, __G_T_6118_stored_6283, __G_T_6118_stored_6314, __frontier_6107_alt_6195, _G_T_6118, _G_stored_6123, _G_stored_6207, _G_stored_6237, _G_stored_6267, _G_stored_6298, _frontier_6107, _frontier_alt_6131, _unvisited_alt_6147, _unvisited_in_dense_6150, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_6107_use_dense_6245, __frontier_6107_to_sparse_6259)
                        ___frontier_6107_alt_6195_size_6257 = glam_release!(___frontier_6107_alt_6195_size_6257, glam_args)
                        ___frontier_6107_alt_6195_size_6258 = glam_release!(___frontier_6107_alt_6195_size_6258, glam_args)
                        ___frontier_6107_alt_6195_stored_6255 = glam_release!(___frontier_6107_alt_6195_stored_6255, glam_args)
                        ___frontier_6107_alt_6195_stored_6256 = glam_release!(___frontier_6107_alt_6195_stored_6256, glam_args)
                        if __frontier_6107_to_sparse_6259[]
                            __frontier_6107_to_sparse_6259 = glam_release!(__frontier_6107_to_sparse_6259, glam_args)
                            _frontier_6107 = glam_release!(_frontier_6107, glam_args)
                            _frontier_6107 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_6107_alt_6195, 0), finch_size(__frontier_6107_alt_6195, 1), ))
                            (__G_T_6118_stored_6126, __G_T_6118_stored_6223, __G_T_6118_stored_6253, __G_T_6118_stored_6283, __G_T_6118_stored_6314, __frontier_6107_alt_6195, __frontier_6107_use_dense_6245, _G_T_6118, _G_stored_6123, _G_stored_6207, _G_stored_6237, _G_stored_6267, _G_stored_6298, _frontier_6107, _frontier_alt_6131, _unvisited_alt_6147, _unvisited_in_dense_6150, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_e093668936d34548939ee4f7206ba324(__frontier_6107_alt_6195, __G_T_6118_stored_6126, __G_T_6118_stored_6223, __G_T_6118_stored_6253, __G_T_6118_stored_6283, __G_T_6118_stored_6314, __frontier_6107_use_dense_6245, _G_T_6118, _G_stored_6123, _G_stored_6207, _G_stored_6237, _G_stored_6267, _G_stored_6298, _frontier_alt_6131, _unvisited_alt_6147, _unvisited_in_dense_6150, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_6107, finch_size(__frontier_6107_alt_6195, 0), finch_size(__frontier_6107_alt_6195, 1))
                        else
                            __frontier_6107_to_sparse_6259 = glam_release!(__frontier_6107_to_sparse_6259, glam_args)
                        end
                    else
                        _frontier_6107 = glam_release!(_frontier_6107, glam_args)
                        _frontier_6107 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_frontier_alt_6131, 0), finch_size(_G_T_6118, 0), ))
                        _short_circuit_9744 = Finch.ShortCircuitScalar{0.0, Float64}()
                        (__G_T_6118_stored_6126, __G_T_6118_stored_6223, __G_T_6118_stored_6253, __G_T_6118_stored_6283, __G_T_6118_stored_6314, __frontier_6107_alt_6195, __frontier_6107_use_dense_6245, _G_T_6118, _G_stored_6123, _G_stored_6207, _G_stored_6237, _G_stored_6267, _G_stored_6298, _frontier_6107, _frontier_alt_6131, _unvisited_alt_6147, _unvisited_in_dense_6150, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_116095212e4247e7b3d206bca2d00540(_frontier_alt_6131, _G_T_6118, _unvisited_alt_6147, __G_T_6118_stored_6126, __G_T_6118_stored_6223, __G_T_6118_stored_6253, __G_T_6118_stored_6283, __G_T_6118_stored_6314, __frontier_6107_alt_6195, __frontier_6107_use_dense_6245, _G_stored_6123, _G_stored_6207, _G_stored_6237, _G_stored_6267, _G_stored_6298, _unvisited_in_dense_6150, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_6107, _short_circuit_9744, finch_size(_frontier_alt_6131, 0), finch_size(_frontier_alt_6131, 1), finch_size(_G_T_6118, 0))
                        _short_circuit_9744 = glam_release!(_short_circuit_9744, glam_args)
                    end
                    __frontier_6107_in_dense_6198 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_6118_stored_6126, __G_T_6118_stored_6223, __G_T_6118_stored_6253, __G_T_6118_stored_6283, __G_T_6118_stored_6314, __frontier_6107_alt_6195, __frontier_6107_in_dense_6198, _G_T_6118, _G_stored_6123, _G_stored_6207, _G_stored_6237, _G_stored_6267, _G_stored_6298, _frontier_6107, _frontier_alt_6131, _unvisited_alt_6147, _unvisited_in_dense_6150, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_473b52a6050b4b34bf393a1dc7bd20e7(__frontier_6107_use_dense_6245, __G_T_6118_stored_6126, __G_T_6118_stored_6223, __G_T_6118_stored_6253, __G_T_6118_stored_6283, __G_T_6118_stored_6314, __frontier_6107_alt_6195, _G_T_6118, _G_stored_6123, _G_stored_6207, _G_stored_6237, _G_stored_6267, _G_stored_6298, _frontier_6107, _frontier_alt_6131, _unvisited_alt_6147, _unvisited_in_dense_6150, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_6107_in_dense_6198)
                    __frontier_6107_use_dense_6245 = glam_release!(__frontier_6107_use_dense_6245, glam_args)
                end
            end
        else
            _frontier_in_dense_6134 = glam_release!(_frontier_in_dense_6134, glam_args)
            _init_arg_6114 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (__G_T_6118_stored_6126, __G_T_6118_stored_6223, __G_T_6118_stored_6253, __G_T_6118_stored_6283, __G_T_6118_stored_6314, __frontier_6107_alt_6195, _G_T_6118, _G_stored_6123, _G_stored_6207, _G_stored_6237, _G_stored_6267, _G_stored_6298, _frontier_6107, _frontier_alt_6131, _unvisited_alt_6147, _unvisited_in_dense_6150, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_06786c7b40a947aebd1785214028d740(d, H, frontier, __G_T_6118_stored_6126, __G_T_6118_stored_6223, __G_T_6118_stored_6253, __G_T_6118_stored_6283, __G_T_6118_stored_6314, __frontier_6107_alt_6195, _G_T_6118, _G_stored_6123, _G_stored_6207, _G_stored_6237, _G_stored_6267, _G_stored_6298, _frontier_6107, _frontier_alt_6131, _unvisited_alt_6147, _unvisited_in_dense_6150, G, W, bc_update, nS0, paths, unvisited, upd, _init_arg_6114, finch_size(frontier, 0), finch_size(frontier, 1))
            _init_arg_6114 = glam_release!(_init_arg_6114, glam_args)
            if _unvisited_in_dense_6150[]
                _unvisited_in_dense_6150 = glam_release!(_unvisited_in_dense_6150, glam_args)
                _unvisited_size_6174 = glam_size(unvisited, 0)
                _unvisited_size_6175 = glam_size(unvisited, 1)
                _unvisited_stored_6176 = glam_nnz(unvisited, _unvisited_nnz_count_6151, 0)
                _unvisited_stored_6177 = glam_nnz(unvisited, _unvisited_nnz_count_6151, 1)
                _unvisited_est_6178 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _unvisited_use_dense_6173 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_6118_stored_6126, __G_T_6118_stored_6223, __G_T_6118_stored_6253, __G_T_6118_stored_6283, __G_T_6118_stored_6314, __frontier_6107_alt_6195, _G_T_6118, _G_stored_6123, _G_stored_6207, _G_stored_6237, _G_stored_6267, _G_stored_6298, _frontier_6107, _frontier_alt_6131, _unvisited_alt_6147, _unvisited_use_dense_6173, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_5a76077f2e7f4a5eb3750e51d2da2e3a(_unvisited_stored_6176, _unvisited_stored_6177, _unvisited_size_6174, _unvisited_size_6175, __G_T_6118_stored_6126, __G_T_6118_stored_6223, __G_T_6118_stored_6253, __G_T_6118_stored_6283, __G_T_6118_stored_6314, __frontier_6107_alt_6195, _G_T_6118, _G_stored_6123, _G_stored_6207, _G_stored_6237, _G_stored_6267, _G_stored_6298, _frontier_6107, _frontier_alt_6131, _unvisited_alt_6147, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_est_6178, _unvisited_use_dense_6173)
                _unvisited_est_6178 = glam_release!(_unvisited_est_6178, glam_args)
                _unvisited_size_6174 = glam_release!(_unvisited_size_6174, glam_args)
                _unvisited_size_6175 = glam_release!(_unvisited_size_6175, glam_args)
                _unvisited_stored_6176 = glam_release!(_unvisited_stored_6176, glam_args)
                _unvisited_stored_6177 = glam_release!(_unvisited_stored_6177, glam_args)
                if _unvisited_use_dense_6173[]
                    _unvisited_nnz_delta_10258 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_6118_stored_6126, __G_T_6118_stored_6223, __G_T_6118_stored_6253, __G_T_6118_stored_6283, __G_T_6118_stored_6314, __frontier_6107_alt_6195, _G_T_6118, _G_stored_6123, _G_stored_6207, _G_stored_6237, _G_stored_6267, _G_stored_6298, _frontier_6107, _frontier_alt_6131, _unvisited_alt_6147, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_nnz_count_6151, ) = kernel_9db612f9bda5416eba8eef48c1803883(paths, frontier, unvisited, __G_T_6118_stored_6126, __G_T_6118_stored_6223, __G_T_6118_stored_6253, __G_T_6118_stored_6283, __G_T_6118_stored_6314, __frontier_6107_alt_6195, _G_T_6118, _G_stored_6123, _G_stored_6207, _G_stored_6237, _G_stored_6267, _G_stored_6298, _frontier_6107, _frontier_alt_6131, _unvisited_alt_6147, G, H, W, bc_update, d, nS0, upd, _unvisited_nnz_count_6151, _unvisited_nnz_delta_10258, finch_size(paths, 0), finch_size(paths, 1))
                    _unvisited_nnz_delta_10258 = glam_release!(_unvisited_nnz_delta_10258, glam_args)
                    _unvisited_use_dense_6173 = glam_release!(_unvisited_use_dense_6173, glam_args)
                    _unvisited_stored_6179 = glam_nnz(unvisited, _unvisited_nnz_count_6151, 0)
                    _unvisited_stored_6180 = glam_nnz(unvisited, _unvisited_nnz_count_6151, 1)
                    _unvisited_size_6181 = glam_size(unvisited, 0)
                    _unvisited_size_6182 = glam_size(unvisited, 1)
                    _unvisited_use_dense_6173 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _unvisited_to_sparse_6183 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_6118_stored_6126, __G_T_6118_stored_6223, __G_T_6118_stored_6253, __G_T_6118_stored_6283, __G_T_6118_stored_6314, __frontier_6107_alt_6195, _G_T_6118, _G_stored_6123, _G_stored_6207, _G_stored_6237, _G_stored_6267, _G_stored_6298, _frontier_6107, _frontier_alt_6131, _unvisited_alt_6147, _unvisited_to_sparse_6183, _unvisited_use_dense_6173, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_1f570c898b2e4ac895629fa5c9e0c289(_unvisited_stored_6179, _unvisited_stored_6180, _unvisited_size_6181, _unvisited_size_6182, __G_T_6118_stored_6126, __G_T_6118_stored_6223, __G_T_6118_stored_6253, __G_T_6118_stored_6283, __G_T_6118_stored_6314, __frontier_6107_alt_6195, _G_T_6118, _G_stored_6123, _G_stored_6207, _G_stored_6237, _G_stored_6267, _G_stored_6298, _frontier_6107, _frontier_alt_6131, _unvisited_alt_6147, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_use_dense_6173, _unvisited_to_sparse_6183)
                    _unvisited_size_6181 = glam_release!(_unvisited_size_6181, glam_args)
                    _unvisited_size_6182 = glam_release!(_unvisited_size_6182, glam_args)
                    _unvisited_stored_6179 = glam_release!(_unvisited_stored_6179, glam_args)
                    _unvisited_stored_6180 = glam_release!(_unvisited_stored_6180, glam_args)
                    if _unvisited_to_sparse_6183[]
                        _unvisited_to_sparse_6183 = glam_release!(_unvisited_to_sparse_6183, glam_args)
                        _unvisited_alt_6147 = glam_release!(_unvisited_alt_6147, glam_args)
                        _unvisited_alt_6147 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(unvisited, 0), finch_size(unvisited, 1), ))
                        (__G_T_6118_stored_6126, __G_T_6118_stored_6223, __G_T_6118_stored_6253, __G_T_6118_stored_6283, __G_T_6118_stored_6314, __frontier_6107_alt_6195, _G_T_6118, _G_stored_6123, _G_stored_6207, _G_stored_6237, _G_stored_6267, _G_stored_6298, _frontier_6107, _frontier_alt_6131, _unvisited_alt_6147, _unvisited_use_dense_6173, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_b3ed8dc72e704bceb7d3d5b04d92398e(unvisited, __G_T_6118_stored_6126, __G_T_6118_stored_6223, __G_T_6118_stored_6253, __G_T_6118_stored_6283, __G_T_6118_stored_6314, __frontier_6107_alt_6195, _G_T_6118, _G_stored_6123, _G_stored_6207, _G_stored_6237, _G_stored_6267, _G_stored_6298, _frontier_6107, _frontier_alt_6131, _unvisited_use_dense_6173, G, H, W, bc_update, d, frontier, nS0, paths, upd, _unvisited_alt_6147, finch_size(unvisited, 0), finch_size(unvisited, 1))
                    else
                        _unvisited_to_sparse_6183 = glam_release!(_unvisited_to_sparse_6183, glam_args)
                    end
                else
                    _unvisited_alt_6147 = glam_release!(_unvisited_alt_6147, glam_args)
                    _unvisited_alt_6147 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(paths, 0), finch_size(paths, 1), ))
                    (__G_T_6118_stored_6126, __G_T_6118_stored_6223, __G_T_6118_stored_6253, __G_T_6118_stored_6283, __G_T_6118_stored_6314, __frontier_6107_alt_6195, _G_T_6118, _G_stored_6123, _G_stored_6207, _G_stored_6237, _G_stored_6267, _G_stored_6298, _frontier_6107, _frontier_alt_6131, _unvisited_alt_6147, _unvisited_use_dense_6173, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_5fed955a08704d9bb5b1cd1deb314332(paths, frontier, unvisited, __G_T_6118_stored_6126, __G_T_6118_stored_6223, __G_T_6118_stored_6253, __G_T_6118_stored_6283, __G_T_6118_stored_6314, __frontier_6107_alt_6195, _G_T_6118, _G_stored_6123, _G_stored_6207, _G_stored_6237, _G_stored_6267, _G_stored_6298, _frontier_6107, _frontier_alt_6131, _unvisited_use_dense_6173, G, H, W, bc_update, d, nS0, upd, _unvisited_alt_6147, finch_size(paths, 0), finch_size(paths, 1))
                end
            else
                _unvisited_in_dense_6150 = glam_release!(_unvisited_in_dense_6150, glam_args)
                _unvisited_size_6184 = glam_size(unvisited, 0)
                _unvisited_size_6185 = glam_size(unvisited, 1)
                __unvisited_alt_6147_stored_6186 = glam_dimension_size(_unvisited_alt_6147, 0)
                __unvisited_alt_6147_stored_6187 = glam_dimension_size(_unvisited_alt_6147, 1)
                _unvisited_est_6188 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _unvisited_use_dense_6173 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_6118_stored_6126, __G_T_6118_stored_6223, __G_T_6118_stored_6253, __G_T_6118_stored_6283, __G_T_6118_stored_6314, __frontier_6107_alt_6195, _G_T_6118, _G_stored_6123, _G_stored_6207, _G_stored_6237, _G_stored_6267, _G_stored_6298, _frontier_6107, _frontier_alt_6131, _unvisited_alt_6147, _unvisited_use_dense_6173, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_5a76077f2e7f4a5eb3750e51d2da2e3a(__unvisited_alt_6147_stored_6186, __unvisited_alt_6147_stored_6187, _unvisited_size_6184, _unvisited_size_6185, __G_T_6118_stored_6126, __G_T_6118_stored_6223, __G_T_6118_stored_6253, __G_T_6118_stored_6283, __G_T_6118_stored_6314, __frontier_6107_alt_6195, _G_T_6118, _G_stored_6123, _G_stored_6207, _G_stored_6237, _G_stored_6267, _G_stored_6298, _frontier_6107, _frontier_alt_6131, _unvisited_alt_6147, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_est_6188, _unvisited_use_dense_6173)
                __unvisited_alt_6147_stored_6186 = glam_release!(__unvisited_alt_6147_stored_6186, glam_args)
                __unvisited_alt_6147_stored_6187 = glam_release!(__unvisited_alt_6147_stored_6187, glam_args)
                _unvisited_est_6188 = glam_release!(_unvisited_est_6188, glam_args)
                _unvisited_size_6184 = glam_release!(_unvisited_size_6184, glam_args)
                _unvisited_size_6185 = glam_release!(_unvisited_size_6185, glam_args)
                if _unvisited_use_dense_6173[]
                    _unvisited_nnz_count_6151 = glam_release!(_unvisited_nnz_count_6151, glam_args)
                    unvisited = glam_release!(unvisited, glam_args)
                    unvisited = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(paths, 0), finch_size(paths, 1), ))
                    _unvisited_nnz_count_6151 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_6118_stored_6126, __G_T_6118_stored_6223, __G_T_6118_stored_6253, __G_T_6118_stored_6283, __G_T_6118_stored_6314, __frontier_6107_alt_6195, _G_T_6118, _G_stored_6123, _G_stored_6207, _G_stored_6237, _G_stored_6267, _G_stored_6298, _frontier_6107, _frontier_alt_6131, _unvisited_alt_6147, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_nnz_count_6151, ) = kernel_26f49b218c3c4b989e6b023b832be1e4(paths, frontier, _unvisited_alt_6147, __G_T_6118_stored_6126, __G_T_6118_stored_6223, __G_T_6118_stored_6253, __G_T_6118_stored_6283, __G_T_6118_stored_6314, __frontier_6107_alt_6195, _G_T_6118, _G_stored_6123, _G_stored_6207, _G_stored_6237, _G_stored_6267, _G_stored_6298, _frontier_6107, _frontier_alt_6131, G, H, W, bc_update, d, nS0, upd, unvisited, _unvisited_nnz_count_6151, finch_size(paths, 0), finch_size(paths, 1))
                    _unvisited_use_dense_6173 = glam_release!(_unvisited_use_dense_6173, glam_args)
                    _unvisited_stored_6189 = glam_nnz(unvisited, _unvisited_nnz_count_6151, 0)
                    _unvisited_stored_6190 = glam_nnz(unvisited, _unvisited_nnz_count_6151, 1)
                    _unvisited_size_6191 = glam_size(unvisited, 0)
                    _unvisited_size_6192 = glam_size(unvisited, 1)
                    _unvisited_use_dense_6173 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _unvisited_to_sparse_6193 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_6118_stored_6126, __G_T_6118_stored_6223, __G_T_6118_stored_6253, __G_T_6118_stored_6283, __G_T_6118_stored_6314, __frontier_6107_alt_6195, _G_T_6118, _G_stored_6123, _G_stored_6207, _G_stored_6237, _G_stored_6267, _G_stored_6298, _frontier_6107, _frontier_alt_6131, _unvisited_alt_6147, _unvisited_to_sparse_6193, _unvisited_use_dense_6173, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_1f570c898b2e4ac895629fa5c9e0c289(_unvisited_stored_6189, _unvisited_stored_6190, _unvisited_size_6191, _unvisited_size_6192, __G_T_6118_stored_6126, __G_T_6118_stored_6223, __G_T_6118_stored_6253, __G_T_6118_stored_6283, __G_T_6118_stored_6314, __frontier_6107_alt_6195, _G_T_6118, _G_stored_6123, _G_stored_6207, _G_stored_6237, _G_stored_6267, _G_stored_6298, _frontier_6107, _frontier_alt_6131, _unvisited_alt_6147, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_use_dense_6173, _unvisited_to_sparse_6193)
                    _unvisited_size_6191 = glam_release!(_unvisited_size_6191, glam_args)
                    _unvisited_size_6192 = glam_release!(_unvisited_size_6192, glam_args)
                    _unvisited_stored_6189 = glam_release!(_unvisited_stored_6189, glam_args)
                    _unvisited_stored_6190 = glam_release!(_unvisited_stored_6190, glam_args)
                    if _unvisited_to_sparse_6193[]
                        _unvisited_to_sparse_6193 = glam_release!(_unvisited_to_sparse_6193, glam_args)
                        _unvisited_alt_6147 = glam_release!(_unvisited_alt_6147, glam_args)
                        _unvisited_alt_6147 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(unvisited, 0), finch_size(unvisited, 1), ))
                        (__G_T_6118_stored_6126, __G_T_6118_stored_6223, __G_T_6118_stored_6253, __G_T_6118_stored_6283, __G_T_6118_stored_6314, __frontier_6107_alt_6195, _G_T_6118, _G_stored_6123, _G_stored_6207, _G_stored_6237, _G_stored_6267, _G_stored_6298, _frontier_6107, _frontier_alt_6131, _unvisited_alt_6147, _unvisited_use_dense_6173, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_b3ed8dc72e704bceb7d3d5b04d92398e(unvisited, __G_T_6118_stored_6126, __G_T_6118_stored_6223, __G_T_6118_stored_6253, __G_T_6118_stored_6283, __G_T_6118_stored_6314, __frontier_6107_alt_6195, _G_T_6118, _G_stored_6123, _G_stored_6207, _G_stored_6237, _G_stored_6267, _G_stored_6298, _frontier_6107, _frontier_alt_6131, _unvisited_use_dense_6173, G, H, W, bc_update, d, frontier, nS0, paths, upd, _unvisited_alt_6147, finch_size(unvisited, 0), finch_size(unvisited, 1))
                    else
                        _unvisited_to_sparse_6193 = glam_release!(_unvisited_to_sparse_6193, glam_args)
                    end
                else
                    (__G_T_6118_stored_6126, __G_T_6118_stored_6223, __G_T_6118_stored_6253, __G_T_6118_stored_6283, __G_T_6118_stored_6314, __frontier_6107_alt_6195, _G_T_6118, _G_stored_6123, _G_stored_6207, _G_stored_6237, _G_stored_6267, _G_stored_6298, _frontier_6107, _frontier_alt_6131, _unvisited_alt_6147, _unvisited_use_dense_6173, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_d817693e3dbb4469ba5b83461992cd15(paths, frontier, _unvisited_alt_6147, __G_T_6118_stored_6126, __G_T_6118_stored_6223, __G_T_6118_stored_6253, __G_T_6118_stored_6283, __G_T_6118_stored_6314, __frontier_6107_alt_6195, _G_T_6118, _G_stored_6123, _G_stored_6207, _G_stored_6237, _G_stored_6267, _G_stored_6298, _frontier_6107, _frontier_alt_6131, _unvisited_use_dense_6173, G, H, W, bc_update, d, nS0, unvisited, upd, finch_size(paths, 0), finch_size(paths, 1))
                end
            end
            _unvisited_in_dense_6150 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__G_T_6118_stored_6126, __G_T_6118_stored_6223, __G_T_6118_stored_6253, __G_T_6118_stored_6283, __G_T_6118_stored_6314, __frontier_6107_alt_6195, _G_T_6118, _G_stored_6123, _G_stored_6207, _G_stored_6237, _G_stored_6267, _G_stored_6298, _frontier_6107, _frontier_alt_6131, _unvisited_alt_6147, _unvisited_in_dense_6150, _unvisited_use_dense_6173, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_a04f542b42e142e88354acd114cf459d(_unvisited_use_dense_6173, __G_T_6118_stored_6126, __G_T_6118_stored_6223, __G_T_6118_stored_6253, __G_T_6118_stored_6283, __G_T_6118_stored_6314, __frontier_6107_alt_6195, _G_T_6118, _G_stored_6123, _G_stored_6207, _G_stored_6237, _G_stored_6267, _G_stored_6298, _frontier_6107, _frontier_alt_6131, _unvisited_alt_6147, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_in_dense_6150)
            _frontier_stored_6119 = glam_dimension_size(frontier, 0)
            if _unvisited_use_dense_6173[]
                _unvisited_use_dense_6173 = glam_release!(_unvisited_use_dense_6173, glam_args)
                _unvisited_stored_6120 = glam_nnz(unvisited, _unvisited_nnz_count_6151, 0)
                _frontier_stored_6121 = glam_dimension_size(frontier, 1)
                _G_size_6122 = glam_size(G, 0)
                _unvisited_stored_6124 = glam_nnz(unvisited, _unvisited_nnz_count_6151, 1)
                __G_T_6118_size_6125 = glam_size(_G_T_6118, 0)
                _frontier_size_6127 = glam_size(frontier, 1)
                _push_pull_cost_6128 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _push_pull_cost_6129 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _push_pull_condition_6130 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_6118_stored_6126, __G_T_6118_stored_6223, __G_T_6118_stored_6253, __G_T_6118_stored_6283, __G_T_6118_stored_6314, __frontier_6107_alt_6195, _G_T_6118, _G_stored_6123, _G_stored_6207, _G_stored_6237, _G_stored_6267, _G_stored_6298, _frontier_6107, _frontier_alt_6131, _push_pull_condition_6130, _unvisited_alt_6147, _unvisited_in_dense_6150, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_f7f60e2c1a014ae3a2e36d27e8e218d4(_frontier_stored_6119, _unvisited_stored_6120, _frontier_stored_6121, _G_size_6122, _G_stored_6123, _unvisited_stored_6124, __G_T_6118_size_6125, __G_T_6118_stored_6126, _frontier_size_6127, __G_T_6118_stored_6223, __G_T_6118_stored_6253, __G_T_6118_stored_6283, __G_T_6118_stored_6314, __frontier_6107_alt_6195, _G_T_6118, _G_stored_6207, _G_stored_6237, _G_stored_6267, _G_stored_6298, _frontier_6107, _frontier_alt_6131, _unvisited_alt_6147, _unvisited_in_dense_6150, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _push_pull_cost_6128, _push_pull_cost_6129, _push_pull_condition_6130)
                __G_T_6118_size_6125 = glam_release!(__G_T_6118_size_6125, glam_args)
                _G_size_6122 = glam_release!(_G_size_6122, glam_args)
                _frontier_size_6127 = glam_release!(_frontier_size_6127, glam_args)
                _frontier_stored_6119 = glam_release!(_frontier_stored_6119, glam_args)
                _frontier_stored_6121 = glam_release!(_frontier_stored_6121, glam_args)
                _push_pull_cost_6128 = glam_release!(_push_pull_cost_6128, glam_args)
                _push_pull_cost_6129 = glam_release!(_push_pull_cost_6129, glam_args)
                _unvisited_stored_6120 = glam_release!(_unvisited_stored_6120, glam_args)
                _unvisited_stored_6124 = glam_release!(_unvisited_stored_6124, glam_args)
                if _push_pull_condition_6130[]
                    _push_pull_condition_6130 = glam_release!(_push_pull_condition_6130, glam_args)
                    ___frontier_6107_alt_6195_size_6261 = glam_size(__frontier_6107_alt_6195, 0)
                    ___frontier_6107_alt_6195_size_6262 = glam_size(__frontier_6107_alt_6195, 1)
                    _frontier_stored_6263 = glam_dimension_size(frontier, 0)
                    _unvisited_stored_6264 = glam_nnz(unvisited, _unvisited_nnz_count_6151, 0)
                    _frontier_stored_6265 = glam_dimension_size(frontier, 1)
                    _G_size_6266 = glam_size(G, 0)
                    _unvisited_stored_6268 = glam_nnz(unvisited, _unvisited_nnz_count_6151, 1)
                    __frontier_6107_est_6269 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    __frontier_6107_use_dense_6260 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_6118_stored_6126, __G_T_6118_stored_6223, __G_T_6118_stored_6253, __G_T_6118_stored_6283, __G_T_6118_stored_6314, __frontier_6107_alt_6195, __frontier_6107_use_dense_6260, _G_T_6118, _G_stored_6123, _G_stored_6207, _G_stored_6237, _G_stored_6267, _G_stored_6298, _frontier_6107, _frontier_alt_6131, _unvisited_alt_6147, _unvisited_in_dense_6150, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_f2db3e10a9414932b3acbf5f876dcd66(_frontier_stored_6263, _unvisited_stored_6264, _frontier_stored_6265, _G_size_6266, _G_stored_6267, _unvisited_stored_6268, ___frontier_6107_alt_6195_size_6261, ___frontier_6107_alt_6195_size_6262, __G_T_6118_stored_6126, __G_T_6118_stored_6223, __G_T_6118_stored_6253, __G_T_6118_stored_6283, __G_T_6118_stored_6314, __frontier_6107_alt_6195, _G_T_6118, _G_stored_6123, _G_stored_6207, _G_stored_6237, _G_stored_6298, _frontier_6107, _frontier_alt_6131, _unvisited_alt_6147, _unvisited_in_dense_6150, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_6107_est_6269, __frontier_6107_use_dense_6260)
                    ___frontier_6107_alt_6195_size_6261 = glam_release!(___frontier_6107_alt_6195_size_6261, glam_args)
                    ___frontier_6107_alt_6195_size_6262 = glam_release!(___frontier_6107_alt_6195_size_6262, glam_args)
                    __frontier_6107_est_6269 = glam_release!(__frontier_6107_est_6269, glam_args)
                    _G_size_6266 = glam_release!(_G_size_6266, glam_args)
                    _frontier_stored_6263 = glam_release!(_frontier_stored_6263, glam_args)
                    _frontier_stored_6265 = glam_release!(_frontier_stored_6265, glam_args)
                    _unvisited_stored_6264 = glam_release!(_unvisited_stored_6264, glam_args)
                    _unvisited_stored_6268 = glam_release!(_unvisited_stored_6268, glam_args)
                    if __frontier_6107_use_dense_6260[]
                        ___frontier_6107_alt_6195_nnz_count_6199 = glam_release!(___frontier_6107_alt_6195_nnz_count_6199, glam_args)
                        __frontier_6107_alt_6195 = glam_release!(__frontier_6107_alt_6195, glam_args)
                        __frontier_6107_alt_6195 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(frontier, 0), finch_size(G, 1), ))
                        ___frontier_6107_alt_6195_nnz_count_6199 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (__G_T_6118_stored_6126, __G_T_6118_stored_6223, __G_T_6118_stored_6253, __G_T_6118_stored_6283, __G_T_6118_stored_6314, __frontier_6107_alt_6195, _G_T_6118, _G_stored_6123, _G_stored_6207, _G_stored_6237, _G_stored_6267, _G_stored_6298, _frontier_6107, _frontier_alt_6131, _unvisited_alt_6147, _unvisited_in_dense_6150, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ___frontier_6107_alt_6195_nnz_count_6199, ) = kernel_5770d9a033d6414b8cbae6bbdbc90006(frontier, G, unvisited, __G_T_6118_stored_6126, __G_T_6118_stored_6223, __G_T_6118_stored_6253, __G_T_6118_stored_6283, __G_T_6118_stored_6314, _G_T_6118, _G_stored_6123, _G_stored_6207, _G_stored_6237, _G_stored_6267, _G_stored_6298, _frontier_6107, _frontier_alt_6131, _unvisited_alt_6147, _unvisited_in_dense_6150, H, W, bc_update, d, nS0, paths, upd, __frontier_6107_alt_6195, ___frontier_6107_alt_6195_nnz_count_6199, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(G, 1))
                        __frontier_6107_use_dense_6260 = glam_release!(__frontier_6107_use_dense_6260, glam_args)
                        ___frontier_6107_alt_6195_stored_6270 = glam_nnz(__frontier_6107_alt_6195, ___frontier_6107_alt_6195_nnz_count_6199, 0)
                        ___frontier_6107_alt_6195_stored_6271 = glam_nnz(__frontier_6107_alt_6195, ___frontier_6107_alt_6195_nnz_count_6199, 1)
                        ___frontier_6107_alt_6195_size_6272 = glam_size(__frontier_6107_alt_6195, 0)
                        ___frontier_6107_alt_6195_size_6273 = glam_size(__frontier_6107_alt_6195, 1)
                        __frontier_6107_use_dense_6260 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __frontier_6107_to_sparse_6274 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__G_T_6118_stored_6126, __G_T_6118_stored_6223, __G_T_6118_stored_6253, __G_T_6118_stored_6283, __G_T_6118_stored_6314, __frontier_6107_alt_6195, __frontier_6107_to_sparse_6274, __frontier_6107_use_dense_6260, _G_T_6118, _G_stored_6123, _G_stored_6207, _G_stored_6237, _G_stored_6267, _G_stored_6298, _frontier_6107, _frontier_alt_6131, _unvisited_alt_6147, _unvisited_in_dense_6150, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_59c43828820e4c5395c9509a8e951285(___frontier_6107_alt_6195_stored_6270, ___frontier_6107_alt_6195_stored_6271, ___frontier_6107_alt_6195_size_6272, ___frontier_6107_alt_6195_size_6273, __G_T_6118_stored_6126, __G_T_6118_stored_6223, __G_T_6118_stored_6253, __G_T_6118_stored_6283, __G_T_6118_stored_6314, __frontier_6107_alt_6195, _G_T_6118, _G_stored_6123, _G_stored_6207, _G_stored_6237, _G_stored_6267, _G_stored_6298, _frontier_6107, _frontier_alt_6131, _unvisited_alt_6147, _unvisited_in_dense_6150, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_6107_use_dense_6260, __frontier_6107_to_sparse_6274)
                        ___frontier_6107_alt_6195_size_6272 = glam_release!(___frontier_6107_alt_6195_size_6272, glam_args)
                        ___frontier_6107_alt_6195_size_6273 = glam_release!(___frontier_6107_alt_6195_size_6273, glam_args)
                        ___frontier_6107_alt_6195_stored_6270 = glam_release!(___frontier_6107_alt_6195_stored_6270, glam_args)
                        ___frontier_6107_alt_6195_stored_6271 = glam_release!(___frontier_6107_alt_6195_stored_6271, glam_args)
                        if __frontier_6107_to_sparse_6274[]
                            __frontier_6107_to_sparse_6274 = glam_release!(__frontier_6107_to_sparse_6274, glam_args)
                            _frontier_6107 = glam_release!(_frontier_6107, glam_args)
                            _frontier_6107 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_6107_alt_6195, 0), finch_size(__frontier_6107_alt_6195, 1), ))
                            (__G_T_6118_stored_6126, __G_T_6118_stored_6223, __G_T_6118_stored_6253, __G_T_6118_stored_6283, __G_T_6118_stored_6314, __frontier_6107_alt_6195, __frontier_6107_use_dense_6260, _G_T_6118, _G_stored_6123, _G_stored_6207, _G_stored_6237, _G_stored_6267, _G_stored_6298, _frontier_6107, _frontier_alt_6131, _unvisited_alt_6147, _unvisited_in_dense_6150, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_e093668936d34548939ee4f7206ba324(__frontier_6107_alt_6195, __G_T_6118_stored_6126, __G_T_6118_stored_6223, __G_T_6118_stored_6253, __G_T_6118_stored_6283, __G_T_6118_stored_6314, __frontier_6107_use_dense_6260, _G_T_6118, _G_stored_6123, _G_stored_6207, _G_stored_6237, _G_stored_6267, _G_stored_6298, _frontier_alt_6131, _unvisited_alt_6147, _unvisited_in_dense_6150, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_6107, finch_size(__frontier_6107_alt_6195, 0), finch_size(__frontier_6107_alt_6195, 1))
                        else
                            __frontier_6107_to_sparse_6274 = glam_release!(__frontier_6107_to_sparse_6274, glam_args)
                        end
                    else
                        _frontier_6107 = glam_release!(_frontier_6107, glam_args)
                        _frontier_6107 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(frontier, 0), finch_size(G, 1), ))
                        (__G_T_6118_stored_6126, __G_T_6118_stored_6223, __G_T_6118_stored_6253, __G_T_6118_stored_6283, __G_T_6118_stored_6314, __frontier_6107_alt_6195, __frontier_6107_use_dense_6260, _G_T_6118, _G_stored_6123, _G_stored_6207, _G_stored_6237, _G_stored_6267, _G_stored_6298, _frontier_6107, _frontier_alt_6131, _unvisited_alt_6147, _unvisited_in_dense_6150, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_9eb6016a5457423bb90be293d132e4e3(frontier, G, unvisited, __G_T_6118_stored_6126, __G_T_6118_stored_6223, __G_T_6118_stored_6253, __G_T_6118_stored_6283, __G_T_6118_stored_6314, __frontier_6107_alt_6195, __frontier_6107_use_dense_6260, _G_T_6118, _G_stored_6123, _G_stored_6207, _G_stored_6237, _G_stored_6267, _G_stored_6298, _frontier_alt_6131, _unvisited_alt_6147, _unvisited_in_dense_6150, H, W, bc_update, d, nS0, paths, upd, _frontier_6107, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(G, 1))
                    end
                    __frontier_6107_in_dense_6198 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_6118_stored_6126, __G_T_6118_stored_6223, __G_T_6118_stored_6253, __G_T_6118_stored_6283, __G_T_6118_stored_6314, __frontier_6107_alt_6195, __frontier_6107_in_dense_6198, _G_T_6118, _G_stored_6123, _G_stored_6207, _G_stored_6237, _G_stored_6267, _G_stored_6298, _frontier_6107, _frontier_alt_6131, _unvisited_alt_6147, _unvisited_in_dense_6150, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_473b52a6050b4b34bf393a1dc7bd20e7(__frontier_6107_use_dense_6260, __G_T_6118_stored_6126, __G_T_6118_stored_6223, __G_T_6118_stored_6253, __G_T_6118_stored_6283, __G_T_6118_stored_6314, __frontier_6107_alt_6195, _G_T_6118, _G_stored_6123, _G_stored_6207, _G_stored_6237, _G_stored_6267, _G_stored_6298, _frontier_6107, _frontier_alt_6131, _unvisited_alt_6147, _unvisited_in_dense_6150, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_6107_in_dense_6198)
                    __frontier_6107_use_dense_6260 = glam_release!(__frontier_6107_use_dense_6260, glam_args)
                else
                    _push_pull_condition_6130 = glam_release!(_push_pull_condition_6130, glam_args)
                    ___frontier_6107_alt_6195_size_6276 = glam_size(__frontier_6107_alt_6195, 0)
                    ___frontier_6107_alt_6195_size_6277 = glam_size(__frontier_6107_alt_6195, 1)
                    _frontier_stored_6278 = glam_dimension_size(frontier, 0)
                    _unvisited_stored_6279 = glam_nnz(unvisited, _unvisited_nnz_count_6151, 0)
                    __G_T_6118_size_6280 = glam_size(_G_T_6118, 0)
                    _unvisited_stored_6281 = glam_nnz(unvisited, _unvisited_nnz_count_6151, 1)
                    _frontier_stored_6282 = glam_dimension_size(frontier, 1)
                    _frontier_size_6284 = glam_size(frontier, 1)
                    __frontier_6107_est_6285 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    __frontier_6107_use_dense_6275 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_6118_stored_6126, __G_T_6118_stored_6223, __G_T_6118_stored_6253, __G_T_6118_stored_6283, __G_T_6118_stored_6314, __frontier_6107_alt_6195, __frontier_6107_use_dense_6275, _G_T_6118, _G_stored_6123, _G_stored_6207, _G_stored_6237, _G_stored_6267, _G_stored_6298, _frontier_6107, _frontier_alt_6131, _unvisited_alt_6147, _unvisited_in_dense_6150, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_e10cb86c9dc146b6a7b11e94d9b51514(_frontier_stored_6278, _unvisited_stored_6279, __G_T_6118_size_6280, _unvisited_stored_6281, _frontier_stored_6282, __G_T_6118_stored_6283, _frontier_size_6284, ___frontier_6107_alt_6195_size_6276, ___frontier_6107_alt_6195_size_6277, __G_T_6118_stored_6126, __G_T_6118_stored_6223, __G_T_6118_stored_6253, __G_T_6118_stored_6314, __frontier_6107_alt_6195, _G_T_6118, _G_stored_6123, _G_stored_6207, _G_stored_6237, _G_stored_6267, _G_stored_6298, _frontier_6107, _frontier_alt_6131, _unvisited_alt_6147, _unvisited_in_dense_6150, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_6107_est_6285, __frontier_6107_use_dense_6275)
                    ___frontier_6107_alt_6195_size_6276 = glam_release!(___frontier_6107_alt_6195_size_6276, glam_args)
                    ___frontier_6107_alt_6195_size_6277 = glam_release!(___frontier_6107_alt_6195_size_6277, glam_args)
                    __G_T_6118_size_6280 = glam_release!(__G_T_6118_size_6280, glam_args)
                    __frontier_6107_est_6285 = glam_release!(__frontier_6107_est_6285, glam_args)
                    _frontier_size_6284 = glam_release!(_frontier_size_6284, glam_args)
                    _frontier_stored_6278 = glam_release!(_frontier_stored_6278, glam_args)
                    _frontier_stored_6282 = glam_release!(_frontier_stored_6282, glam_args)
                    _unvisited_stored_6279 = glam_release!(_unvisited_stored_6279, glam_args)
                    _unvisited_stored_6281 = glam_release!(_unvisited_stored_6281, glam_args)
                    if __frontier_6107_use_dense_6275[]
                        ___frontier_6107_alt_6195_nnz_count_6199 = glam_release!(___frontier_6107_alt_6195_nnz_count_6199, glam_args)
                        __frontier_6107_alt_6195 = glam_release!(__frontier_6107_alt_6195, glam_args)
                        __frontier_6107_alt_6195 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(frontier, 0), finch_size(_G_T_6118, 0), ))
                        ___frontier_6107_alt_6195_nnz_count_6199 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        _short_circuit_11746 = Finch.ShortCircuitScalar{0.0, Float64}()
                        (__G_T_6118_stored_6126, __G_T_6118_stored_6223, __G_T_6118_stored_6253, __G_T_6118_stored_6283, __G_T_6118_stored_6314, __frontier_6107_alt_6195, _G_T_6118, _G_stored_6123, _G_stored_6207, _G_stored_6237, _G_stored_6267, _G_stored_6298, _frontier_6107, _frontier_alt_6131, _unvisited_alt_6147, _unvisited_in_dense_6150, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ___frontier_6107_alt_6195_nnz_count_6199, ) = kernel_3c16e8b05b1d4638bf740d8c312b197b(frontier, _G_T_6118, unvisited, __G_T_6118_stored_6126, __G_T_6118_stored_6223, __G_T_6118_stored_6253, __G_T_6118_stored_6283, __G_T_6118_stored_6314, _G_stored_6123, _G_stored_6207, _G_stored_6237, _G_stored_6267, _G_stored_6298, _frontier_6107, _frontier_alt_6131, _unvisited_alt_6147, _unvisited_in_dense_6150, G, H, W, bc_update, d, nS0, paths, upd, __frontier_6107_alt_6195, ___frontier_6107_alt_6195_nnz_count_6199, _short_circuit_11746, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(_G_T_6118, 0))
                        __frontier_6107_use_dense_6275 = glam_release!(__frontier_6107_use_dense_6275, glam_args)
                        _short_circuit_11746 = glam_release!(_short_circuit_11746, glam_args)
                        ___frontier_6107_alt_6195_stored_6286 = glam_nnz(__frontier_6107_alt_6195, ___frontier_6107_alt_6195_nnz_count_6199, 0)
                        ___frontier_6107_alt_6195_stored_6287 = glam_nnz(__frontier_6107_alt_6195, ___frontier_6107_alt_6195_nnz_count_6199, 1)
                        ___frontier_6107_alt_6195_size_6288 = glam_size(__frontier_6107_alt_6195, 0)
                        ___frontier_6107_alt_6195_size_6289 = glam_size(__frontier_6107_alt_6195, 1)
                        __frontier_6107_use_dense_6275 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __frontier_6107_to_sparse_6290 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__G_T_6118_stored_6126, __G_T_6118_stored_6223, __G_T_6118_stored_6253, __G_T_6118_stored_6283, __G_T_6118_stored_6314, __frontier_6107_alt_6195, __frontier_6107_to_sparse_6290, __frontier_6107_use_dense_6275, _G_T_6118, _G_stored_6123, _G_stored_6207, _G_stored_6237, _G_stored_6267, _G_stored_6298, _frontier_6107, _frontier_alt_6131, _unvisited_alt_6147, _unvisited_in_dense_6150, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_59c43828820e4c5395c9509a8e951285(___frontier_6107_alt_6195_stored_6286, ___frontier_6107_alt_6195_stored_6287, ___frontier_6107_alt_6195_size_6288, ___frontier_6107_alt_6195_size_6289, __G_T_6118_stored_6126, __G_T_6118_stored_6223, __G_T_6118_stored_6253, __G_T_6118_stored_6283, __G_T_6118_stored_6314, __frontier_6107_alt_6195, _G_T_6118, _G_stored_6123, _G_stored_6207, _G_stored_6237, _G_stored_6267, _G_stored_6298, _frontier_6107, _frontier_alt_6131, _unvisited_alt_6147, _unvisited_in_dense_6150, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_6107_use_dense_6275, __frontier_6107_to_sparse_6290)
                        ___frontier_6107_alt_6195_size_6288 = glam_release!(___frontier_6107_alt_6195_size_6288, glam_args)
                        ___frontier_6107_alt_6195_size_6289 = glam_release!(___frontier_6107_alt_6195_size_6289, glam_args)
                        ___frontier_6107_alt_6195_stored_6286 = glam_release!(___frontier_6107_alt_6195_stored_6286, glam_args)
                        ___frontier_6107_alt_6195_stored_6287 = glam_release!(___frontier_6107_alt_6195_stored_6287, glam_args)
                        if __frontier_6107_to_sparse_6290[]
                            __frontier_6107_to_sparse_6290 = glam_release!(__frontier_6107_to_sparse_6290, glam_args)
                            _frontier_6107 = glam_release!(_frontier_6107, glam_args)
                            _frontier_6107 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_6107_alt_6195, 0), finch_size(__frontier_6107_alt_6195, 1), ))
                            (__G_T_6118_stored_6126, __G_T_6118_stored_6223, __G_T_6118_stored_6253, __G_T_6118_stored_6283, __G_T_6118_stored_6314, __frontier_6107_alt_6195, __frontier_6107_use_dense_6275, _G_T_6118, _G_stored_6123, _G_stored_6207, _G_stored_6237, _G_stored_6267, _G_stored_6298, _frontier_6107, _frontier_alt_6131, _unvisited_alt_6147, _unvisited_in_dense_6150, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_e093668936d34548939ee4f7206ba324(__frontier_6107_alt_6195, __G_T_6118_stored_6126, __G_T_6118_stored_6223, __G_T_6118_stored_6253, __G_T_6118_stored_6283, __G_T_6118_stored_6314, __frontier_6107_use_dense_6275, _G_T_6118, _G_stored_6123, _G_stored_6207, _G_stored_6237, _G_stored_6267, _G_stored_6298, _frontier_alt_6131, _unvisited_alt_6147, _unvisited_in_dense_6150, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_6107, finch_size(__frontier_6107_alt_6195, 0), finch_size(__frontier_6107_alt_6195, 1))
                        else
                            __frontier_6107_to_sparse_6290 = glam_release!(__frontier_6107_to_sparse_6290, glam_args)
                        end
                    else
                        _frontier_6107 = glam_release!(_frontier_6107, glam_args)
                        _frontier_6107 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(frontier, 0), finch_size(_G_T_6118, 0), ))
                        _short_circuit_11833 = Finch.ShortCircuitScalar{0.0, Float64}()
                        (__G_T_6118_stored_6126, __G_T_6118_stored_6223, __G_T_6118_stored_6253, __G_T_6118_stored_6283, __G_T_6118_stored_6314, __frontier_6107_alt_6195, __frontier_6107_use_dense_6275, _G_T_6118, _G_stored_6123, _G_stored_6207, _G_stored_6237, _G_stored_6267, _G_stored_6298, _frontier_6107, _frontier_alt_6131, _unvisited_alt_6147, _unvisited_in_dense_6150, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_f68da8f8484f4278a0069ad34ba97b94(frontier, _G_T_6118, unvisited, __G_T_6118_stored_6126, __G_T_6118_stored_6223, __G_T_6118_stored_6253, __G_T_6118_stored_6283, __G_T_6118_stored_6314, __frontier_6107_alt_6195, __frontier_6107_use_dense_6275, _G_stored_6123, _G_stored_6207, _G_stored_6237, _G_stored_6267, _G_stored_6298, _frontier_alt_6131, _unvisited_alt_6147, _unvisited_in_dense_6150, G, H, W, bc_update, d, nS0, paths, upd, _frontier_6107, _short_circuit_11833, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(_G_T_6118, 0))
                        _short_circuit_11833 = glam_release!(_short_circuit_11833, glam_args)
                    end
                    __frontier_6107_in_dense_6198 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_6118_stored_6126, __G_T_6118_stored_6223, __G_T_6118_stored_6253, __G_T_6118_stored_6283, __G_T_6118_stored_6314, __frontier_6107_alt_6195, __frontier_6107_in_dense_6198, _G_T_6118, _G_stored_6123, _G_stored_6207, _G_stored_6237, _G_stored_6267, _G_stored_6298, _frontier_6107, _frontier_alt_6131, _unvisited_alt_6147, _unvisited_in_dense_6150, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_473b52a6050b4b34bf393a1dc7bd20e7(__frontier_6107_use_dense_6275, __G_T_6118_stored_6126, __G_T_6118_stored_6223, __G_T_6118_stored_6253, __G_T_6118_stored_6283, __G_T_6118_stored_6314, __frontier_6107_alt_6195, _G_T_6118, _G_stored_6123, _G_stored_6207, _G_stored_6237, _G_stored_6267, _G_stored_6298, _frontier_6107, _frontier_alt_6131, _unvisited_alt_6147, _unvisited_in_dense_6150, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_6107_in_dense_6198)
                    __frontier_6107_use_dense_6275 = glam_release!(__frontier_6107_use_dense_6275, glam_args)
                end
            else
                _unvisited_use_dense_6173 = glam_release!(_unvisited_use_dense_6173, glam_args)
                _unvisited_stored_6120 = glam_dimension_size(_unvisited_alt_6147, 0)
                _frontier_stored_6121 = glam_dimension_size(frontier, 1)
                _G_size_6122 = glam_size(G, 0)
                _unvisited_stored_6124 = glam_dimension_size(_unvisited_alt_6147, 1)
                __G_T_6118_size_6125 = glam_size(_G_T_6118, 0)
                _frontier_size_6127 = glam_size(frontier, 1)
                _push_pull_cost_6128 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _push_pull_cost_6129 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _push_pull_condition_6130 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_6118_stored_6126, __G_T_6118_stored_6223, __G_T_6118_stored_6253, __G_T_6118_stored_6283, __G_T_6118_stored_6314, __frontier_6107_alt_6195, _G_T_6118, _G_stored_6123, _G_stored_6207, _G_stored_6237, _G_stored_6267, _G_stored_6298, _frontier_6107, _frontier_alt_6131, _push_pull_condition_6130, _unvisited_alt_6147, _unvisited_in_dense_6150, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_f7f60e2c1a014ae3a2e36d27e8e218d4(_frontier_stored_6119, _unvisited_stored_6120, _frontier_stored_6121, _G_size_6122, _G_stored_6123, _unvisited_stored_6124, __G_T_6118_size_6125, __G_T_6118_stored_6126, _frontier_size_6127, __G_T_6118_stored_6223, __G_T_6118_stored_6253, __G_T_6118_stored_6283, __G_T_6118_stored_6314, __frontier_6107_alt_6195, _G_T_6118, _G_stored_6207, _G_stored_6237, _G_stored_6267, _G_stored_6298, _frontier_6107, _frontier_alt_6131, _unvisited_alt_6147, _unvisited_in_dense_6150, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _push_pull_cost_6128, _push_pull_cost_6129, _push_pull_condition_6130)
                __G_T_6118_size_6125 = glam_release!(__G_T_6118_size_6125, glam_args)
                _G_size_6122 = glam_release!(_G_size_6122, glam_args)
                _frontier_size_6127 = glam_release!(_frontier_size_6127, glam_args)
                _frontier_stored_6119 = glam_release!(_frontier_stored_6119, glam_args)
                _frontier_stored_6121 = glam_release!(_frontier_stored_6121, glam_args)
                _push_pull_cost_6128 = glam_release!(_push_pull_cost_6128, glam_args)
                _push_pull_cost_6129 = glam_release!(_push_pull_cost_6129, glam_args)
                _unvisited_stored_6120 = glam_release!(_unvisited_stored_6120, glam_args)
                _unvisited_stored_6124 = glam_release!(_unvisited_stored_6124, glam_args)
                if _push_pull_condition_6130[]
                    _push_pull_condition_6130 = glam_release!(_push_pull_condition_6130, glam_args)
                    ___frontier_6107_alt_6195_size_6292 = glam_size(__frontier_6107_alt_6195, 0)
                    ___frontier_6107_alt_6195_size_6293 = glam_size(__frontier_6107_alt_6195, 1)
                    _frontier_stored_6294 = glam_dimension_size(frontier, 0)
                    __unvisited_alt_6147_size_6295 = glam_size(_unvisited_alt_6147, 0)
                    _frontier_stored_6296 = glam_dimension_size(frontier, 1)
                    _G_size_6297 = glam_size(G, 0)
                    __unvisited_alt_6147_stored_6299 = glam_dimension_size(_unvisited_alt_6147, 1)
                    __frontier_6107_est_6300 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    __frontier_6107_use_dense_6291 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_6118_stored_6126, __G_T_6118_stored_6223, __G_T_6118_stored_6253, __G_T_6118_stored_6283, __G_T_6118_stored_6314, __frontier_6107_alt_6195, __frontier_6107_use_dense_6291, _G_T_6118, _G_stored_6123, _G_stored_6207, _G_stored_6237, _G_stored_6267, _G_stored_6298, _frontier_6107, _frontier_alt_6131, _unvisited_alt_6147, _unvisited_in_dense_6150, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_6914e93c6b5d421ab7dfa2b3b92a5723(_frontier_stored_6294, __unvisited_alt_6147_size_6295, _frontier_stored_6296, _G_size_6297, _G_stored_6298, __unvisited_alt_6147_stored_6299, ___frontier_6107_alt_6195_size_6292, ___frontier_6107_alt_6195_size_6293, __G_T_6118_stored_6126, __G_T_6118_stored_6223, __G_T_6118_stored_6253, __G_T_6118_stored_6283, __G_T_6118_stored_6314, __frontier_6107_alt_6195, _G_T_6118, _G_stored_6123, _G_stored_6207, _G_stored_6237, _G_stored_6267, _frontier_6107, _frontier_alt_6131, _unvisited_alt_6147, _unvisited_in_dense_6150, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_6107_est_6300, __frontier_6107_use_dense_6291)
                    ___frontier_6107_alt_6195_size_6292 = glam_release!(___frontier_6107_alt_6195_size_6292, glam_args)
                    ___frontier_6107_alt_6195_size_6293 = glam_release!(___frontier_6107_alt_6195_size_6293, glam_args)
                    __frontier_6107_est_6300 = glam_release!(__frontier_6107_est_6300, glam_args)
                    __unvisited_alt_6147_size_6295 = glam_release!(__unvisited_alt_6147_size_6295, glam_args)
                    __unvisited_alt_6147_stored_6299 = glam_release!(__unvisited_alt_6147_stored_6299, glam_args)
                    _G_size_6297 = glam_release!(_G_size_6297, glam_args)
                    _frontier_stored_6294 = glam_release!(_frontier_stored_6294, glam_args)
                    _frontier_stored_6296 = glam_release!(_frontier_stored_6296, glam_args)
                    if __frontier_6107_use_dense_6291[]
                        ___frontier_6107_alt_6195_nnz_count_6199 = glam_release!(___frontier_6107_alt_6195_nnz_count_6199, glam_args)
                        __frontier_6107_alt_6195 = glam_release!(__frontier_6107_alt_6195, glam_args)
                        __frontier_6107_alt_6195 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(frontier, 0), finch_size(G, 1), ))
                        ___frontier_6107_alt_6195_nnz_count_6199 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (__G_T_6118_stored_6126, __G_T_6118_stored_6223, __G_T_6118_stored_6253, __G_T_6118_stored_6283, __G_T_6118_stored_6314, __frontier_6107_alt_6195, _G_T_6118, _G_stored_6123, _G_stored_6207, _G_stored_6237, _G_stored_6267, _G_stored_6298, _frontier_6107, _frontier_alt_6131, _unvisited_alt_6147, _unvisited_in_dense_6150, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ___frontier_6107_alt_6195_nnz_count_6199, ) = kernel_4cc3309692e14efe813ceefe4dfcae27(frontier, G, _unvisited_alt_6147, __G_T_6118_stored_6126, __G_T_6118_stored_6223, __G_T_6118_stored_6253, __G_T_6118_stored_6283, __G_T_6118_stored_6314, _G_T_6118, _G_stored_6123, _G_stored_6207, _G_stored_6237, _G_stored_6267, _G_stored_6298, _frontier_6107, _frontier_alt_6131, _unvisited_in_dense_6150, H, W, bc_update, d, nS0, paths, unvisited, upd, __frontier_6107_alt_6195, ___frontier_6107_alt_6195_nnz_count_6199, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(G, 1))
                        __frontier_6107_use_dense_6291 = glam_release!(__frontier_6107_use_dense_6291, glam_args)
                        ___frontier_6107_alt_6195_stored_6301 = glam_nnz(__frontier_6107_alt_6195, ___frontier_6107_alt_6195_nnz_count_6199, 0)
                        ___frontier_6107_alt_6195_stored_6302 = glam_nnz(__frontier_6107_alt_6195, ___frontier_6107_alt_6195_nnz_count_6199, 1)
                        ___frontier_6107_alt_6195_size_6303 = glam_size(__frontier_6107_alt_6195, 0)
                        ___frontier_6107_alt_6195_size_6304 = glam_size(__frontier_6107_alt_6195, 1)
                        __frontier_6107_use_dense_6291 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __frontier_6107_to_sparse_6305 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__G_T_6118_stored_6126, __G_T_6118_stored_6223, __G_T_6118_stored_6253, __G_T_6118_stored_6283, __G_T_6118_stored_6314, __frontier_6107_alt_6195, __frontier_6107_to_sparse_6305, __frontier_6107_use_dense_6291, _G_T_6118, _G_stored_6123, _G_stored_6207, _G_stored_6237, _G_stored_6267, _G_stored_6298, _frontier_6107, _frontier_alt_6131, _unvisited_alt_6147, _unvisited_in_dense_6150, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_59c43828820e4c5395c9509a8e951285(___frontier_6107_alt_6195_stored_6301, ___frontier_6107_alt_6195_stored_6302, ___frontier_6107_alt_6195_size_6303, ___frontier_6107_alt_6195_size_6304, __G_T_6118_stored_6126, __G_T_6118_stored_6223, __G_T_6118_stored_6253, __G_T_6118_stored_6283, __G_T_6118_stored_6314, __frontier_6107_alt_6195, _G_T_6118, _G_stored_6123, _G_stored_6207, _G_stored_6237, _G_stored_6267, _G_stored_6298, _frontier_6107, _frontier_alt_6131, _unvisited_alt_6147, _unvisited_in_dense_6150, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_6107_use_dense_6291, __frontier_6107_to_sparse_6305)
                        ___frontier_6107_alt_6195_size_6303 = glam_release!(___frontier_6107_alt_6195_size_6303, glam_args)
                        ___frontier_6107_alt_6195_size_6304 = glam_release!(___frontier_6107_alt_6195_size_6304, glam_args)
                        ___frontier_6107_alt_6195_stored_6301 = glam_release!(___frontier_6107_alt_6195_stored_6301, glam_args)
                        ___frontier_6107_alt_6195_stored_6302 = glam_release!(___frontier_6107_alt_6195_stored_6302, glam_args)
                        if __frontier_6107_to_sparse_6305[]
                            __frontier_6107_to_sparse_6305 = glam_release!(__frontier_6107_to_sparse_6305, glam_args)
                            _frontier_6107 = glam_release!(_frontier_6107, glam_args)
                            _frontier_6107 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_6107_alt_6195, 0), finch_size(__frontier_6107_alt_6195, 1), ))
                            (__G_T_6118_stored_6126, __G_T_6118_stored_6223, __G_T_6118_stored_6253, __G_T_6118_stored_6283, __G_T_6118_stored_6314, __frontier_6107_alt_6195, __frontier_6107_use_dense_6291, _G_T_6118, _G_stored_6123, _G_stored_6207, _G_stored_6237, _G_stored_6267, _G_stored_6298, _frontier_6107, _frontier_alt_6131, _unvisited_alt_6147, _unvisited_in_dense_6150, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_e093668936d34548939ee4f7206ba324(__frontier_6107_alt_6195, __G_T_6118_stored_6126, __G_T_6118_stored_6223, __G_T_6118_stored_6253, __G_T_6118_stored_6283, __G_T_6118_stored_6314, __frontier_6107_use_dense_6291, _G_T_6118, _G_stored_6123, _G_stored_6207, _G_stored_6237, _G_stored_6267, _G_stored_6298, _frontier_alt_6131, _unvisited_alt_6147, _unvisited_in_dense_6150, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_6107, finch_size(__frontier_6107_alt_6195, 0), finch_size(__frontier_6107_alt_6195, 1))
                        else
                            __frontier_6107_to_sparse_6305 = glam_release!(__frontier_6107_to_sparse_6305, glam_args)
                        end
                    else
                        _frontier_6107 = glam_release!(_frontier_6107, glam_args)
                        _frontier_6107 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(frontier, 0), finch_size(G, 1), ))
                        (__G_T_6118_stored_6126, __G_T_6118_stored_6223, __G_T_6118_stored_6253, __G_T_6118_stored_6283, __G_T_6118_stored_6314, __frontier_6107_alt_6195, __frontier_6107_use_dense_6291, _G_T_6118, _G_stored_6123, _G_stored_6207, _G_stored_6237, _G_stored_6267, _G_stored_6298, _frontier_6107, _frontier_alt_6131, _unvisited_alt_6147, _unvisited_in_dense_6150, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_8b2fc4e194d74059adb98ad8de2ea79b(frontier, G, _unvisited_alt_6147, __G_T_6118_stored_6126, __G_T_6118_stored_6223, __G_T_6118_stored_6253, __G_T_6118_stored_6283, __G_T_6118_stored_6314, __frontier_6107_alt_6195, __frontier_6107_use_dense_6291, _G_T_6118, _G_stored_6123, _G_stored_6207, _G_stored_6237, _G_stored_6267, _G_stored_6298, _frontier_alt_6131, _unvisited_in_dense_6150, H, W, bc_update, d, nS0, paths, unvisited, upd, _frontier_6107, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(G, 1))
                    end
                    __frontier_6107_in_dense_6198 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_6118_stored_6126, __G_T_6118_stored_6223, __G_T_6118_stored_6253, __G_T_6118_stored_6283, __G_T_6118_stored_6314, __frontier_6107_alt_6195, __frontier_6107_in_dense_6198, _G_T_6118, _G_stored_6123, _G_stored_6207, _G_stored_6237, _G_stored_6267, _G_stored_6298, _frontier_6107, _frontier_alt_6131, _unvisited_alt_6147, _unvisited_in_dense_6150, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_473b52a6050b4b34bf393a1dc7bd20e7(__frontier_6107_use_dense_6291, __G_T_6118_stored_6126, __G_T_6118_stored_6223, __G_T_6118_stored_6253, __G_T_6118_stored_6283, __G_T_6118_stored_6314, __frontier_6107_alt_6195, _G_T_6118, _G_stored_6123, _G_stored_6207, _G_stored_6237, _G_stored_6267, _G_stored_6298, _frontier_6107, _frontier_alt_6131, _unvisited_alt_6147, _unvisited_in_dense_6150, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_6107_in_dense_6198)
                    __frontier_6107_use_dense_6291 = glam_release!(__frontier_6107_use_dense_6291, glam_args)
                else
                    _push_pull_condition_6130 = glam_release!(_push_pull_condition_6130, glam_args)
                    ___frontier_6107_alt_6195_size_6307 = glam_size(__frontier_6107_alt_6195, 0)
                    ___frontier_6107_alt_6195_size_6308 = glam_size(__frontier_6107_alt_6195, 1)
                    _frontier_stored_6309 = glam_dimension_size(frontier, 0)
                    __unvisited_alt_6147_size_6310 = glam_size(_unvisited_alt_6147, 0)
                    __G_T_6118_size_6311 = glam_size(_G_T_6118, 0)
                    __unvisited_alt_6147_stored_6312 = glam_dimension_size(_unvisited_alt_6147, 1)
                    _frontier_stored_6313 = glam_dimension_size(frontier, 1)
                    _frontier_size_6315 = glam_size(frontier, 1)
                    __frontier_6107_est_6316 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    __frontier_6107_use_dense_6306 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_6118_stored_6126, __G_T_6118_stored_6223, __G_T_6118_stored_6253, __G_T_6118_stored_6283, __G_T_6118_stored_6314, __frontier_6107_alt_6195, __frontier_6107_use_dense_6306, _G_T_6118, _G_stored_6123, _G_stored_6207, _G_stored_6237, _G_stored_6267, _G_stored_6298, _frontier_6107, _frontier_alt_6131, _unvisited_alt_6147, _unvisited_in_dense_6150, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_293a58641104406b992246cb553fb321(_frontier_stored_6309, __unvisited_alt_6147_size_6310, __G_T_6118_size_6311, __unvisited_alt_6147_stored_6312, _frontier_stored_6313, __G_T_6118_stored_6314, _frontier_size_6315, ___frontier_6107_alt_6195_size_6307, ___frontier_6107_alt_6195_size_6308, __G_T_6118_stored_6126, __G_T_6118_stored_6223, __G_T_6118_stored_6253, __G_T_6118_stored_6283, __frontier_6107_alt_6195, _G_T_6118, _G_stored_6123, _G_stored_6207, _G_stored_6237, _G_stored_6267, _G_stored_6298, _frontier_6107, _frontier_alt_6131, _unvisited_alt_6147, _unvisited_in_dense_6150, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_6107_est_6316, __frontier_6107_use_dense_6306)
                    ___frontier_6107_alt_6195_size_6307 = glam_release!(___frontier_6107_alt_6195_size_6307, glam_args)
                    ___frontier_6107_alt_6195_size_6308 = glam_release!(___frontier_6107_alt_6195_size_6308, glam_args)
                    __G_T_6118_size_6311 = glam_release!(__G_T_6118_size_6311, glam_args)
                    __frontier_6107_est_6316 = glam_release!(__frontier_6107_est_6316, glam_args)
                    __unvisited_alt_6147_size_6310 = glam_release!(__unvisited_alt_6147_size_6310, glam_args)
                    __unvisited_alt_6147_stored_6312 = glam_release!(__unvisited_alt_6147_stored_6312, glam_args)
                    _frontier_size_6315 = glam_release!(_frontier_size_6315, glam_args)
                    _frontier_stored_6309 = glam_release!(_frontier_stored_6309, glam_args)
                    _frontier_stored_6313 = glam_release!(_frontier_stored_6313, glam_args)
                    if __frontier_6107_use_dense_6306[]
                        ___frontier_6107_alt_6195_nnz_count_6199 = glam_release!(___frontier_6107_alt_6195_nnz_count_6199, glam_args)
                        __frontier_6107_alt_6195 = glam_release!(__frontier_6107_alt_6195, glam_args)
                        __frontier_6107_alt_6195 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(frontier, 0), finch_size(_G_T_6118, 0), ))
                        ___frontier_6107_alt_6195_nnz_count_6199 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        _short_circuit_12899 = Finch.ShortCircuitScalar{0.0, Float64}()
                        (__G_T_6118_stored_6126, __G_T_6118_stored_6223, __G_T_6118_stored_6253, __G_T_6118_stored_6283, __G_T_6118_stored_6314, __frontier_6107_alt_6195, _G_T_6118, _G_stored_6123, _G_stored_6207, _G_stored_6237, _G_stored_6267, _G_stored_6298, _frontier_6107, _frontier_alt_6131, _unvisited_alt_6147, _unvisited_in_dense_6150, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ___frontier_6107_alt_6195_nnz_count_6199, ) = kernel_f41f735ac7254cb7af2b5b4e627ecf37(frontier, _G_T_6118, _unvisited_alt_6147, __G_T_6118_stored_6126, __G_T_6118_stored_6223, __G_T_6118_stored_6253, __G_T_6118_stored_6283, __G_T_6118_stored_6314, _G_stored_6123, _G_stored_6207, _G_stored_6237, _G_stored_6267, _G_stored_6298, _frontier_6107, _frontier_alt_6131, _unvisited_in_dense_6150, G, H, W, bc_update, d, nS0, paths, unvisited, upd, __frontier_6107_alt_6195, ___frontier_6107_alt_6195_nnz_count_6199, _short_circuit_12899, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(_G_T_6118, 0))
                        __frontier_6107_use_dense_6306 = glam_release!(__frontier_6107_use_dense_6306, glam_args)
                        _short_circuit_12899 = glam_release!(_short_circuit_12899, glam_args)
                        ___frontier_6107_alt_6195_stored_6317 = glam_nnz(__frontier_6107_alt_6195, ___frontier_6107_alt_6195_nnz_count_6199, 0)
                        ___frontier_6107_alt_6195_stored_6318 = glam_nnz(__frontier_6107_alt_6195, ___frontier_6107_alt_6195_nnz_count_6199, 1)
                        ___frontier_6107_alt_6195_size_6319 = glam_size(__frontier_6107_alt_6195, 0)
                        ___frontier_6107_alt_6195_size_6320 = glam_size(__frontier_6107_alt_6195, 1)
                        __frontier_6107_use_dense_6306 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __frontier_6107_to_sparse_6321 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__G_T_6118_stored_6126, __G_T_6118_stored_6223, __G_T_6118_stored_6253, __G_T_6118_stored_6283, __G_T_6118_stored_6314, __frontier_6107_alt_6195, __frontier_6107_to_sparse_6321, __frontier_6107_use_dense_6306, _G_T_6118, _G_stored_6123, _G_stored_6207, _G_stored_6237, _G_stored_6267, _G_stored_6298, _frontier_6107, _frontier_alt_6131, _unvisited_alt_6147, _unvisited_in_dense_6150, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_59c43828820e4c5395c9509a8e951285(___frontier_6107_alt_6195_stored_6317, ___frontier_6107_alt_6195_stored_6318, ___frontier_6107_alt_6195_size_6319, ___frontier_6107_alt_6195_size_6320, __G_T_6118_stored_6126, __G_T_6118_stored_6223, __G_T_6118_stored_6253, __G_T_6118_stored_6283, __G_T_6118_stored_6314, __frontier_6107_alt_6195, _G_T_6118, _G_stored_6123, _G_stored_6207, _G_stored_6237, _G_stored_6267, _G_stored_6298, _frontier_6107, _frontier_alt_6131, _unvisited_alt_6147, _unvisited_in_dense_6150, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_6107_use_dense_6306, __frontier_6107_to_sparse_6321)
                        ___frontier_6107_alt_6195_size_6319 = glam_release!(___frontier_6107_alt_6195_size_6319, glam_args)
                        ___frontier_6107_alt_6195_size_6320 = glam_release!(___frontier_6107_alt_6195_size_6320, glam_args)
                        ___frontier_6107_alt_6195_stored_6317 = glam_release!(___frontier_6107_alt_6195_stored_6317, glam_args)
                        ___frontier_6107_alt_6195_stored_6318 = glam_release!(___frontier_6107_alt_6195_stored_6318, glam_args)
                        if __frontier_6107_to_sparse_6321[]
                            __frontier_6107_to_sparse_6321 = glam_release!(__frontier_6107_to_sparse_6321, glam_args)
                            _frontier_6107 = glam_release!(_frontier_6107, glam_args)
                            _frontier_6107 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_6107_alt_6195, 0), finch_size(__frontier_6107_alt_6195, 1), ))
                            (__G_T_6118_stored_6126, __G_T_6118_stored_6223, __G_T_6118_stored_6253, __G_T_6118_stored_6283, __G_T_6118_stored_6314, __frontier_6107_alt_6195, __frontier_6107_use_dense_6306, _G_T_6118, _G_stored_6123, _G_stored_6207, _G_stored_6237, _G_stored_6267, _G_stored_6298, _frontier_6107, _frontier_alt_6131, _unvisited_alt_6147, _unvisited_in_dense_6150, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_e093668936d34548939ee4f7206ba324(__frontier_6107_alt_6195, __G_T_6118_stored_6126, __G_T_6118_stored_6223, __G_T_6118_stored_6253, __G_T_6118_stored_6283, __G_T_6118_stored_6314, __frontier_6107_use_dense_6306, _G_T_6118, _G_stored_6123, _G_stored_6207, _G_stored_6237, _G_stored_6267, _G_stored_6298, _frontier_alt_6131, _unvisited_alt_6147, _unvisited_in_dense_6150, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_6107, finch_size(__frontier_6107_alt_6195, 0), finch_size(__frontier_6107_alt_6195, 1))
                        else
                            __frontier_6107_to_sparse_6321 = glam_release!(__frontier_6107_to_sparse_6321, glam_args)
                        end
                    else
                        _frontier_6107 = glam_release!(_frontier_6107, glam_args)
                        _frontier_6107 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(frontier, 0), finch_size(_G_T_6118, 0), ))
                        _short_circuit_12986 = Finch.ShortCircuitScalar{0.0, Float64}()
                        (__G_T_6118_stored_6126, __G_T_6118_stored_6223, __G_T_6118_stored_6253, __G_T_6118_stored_6283, __G_T_6118_stored_6314, __frontier_6107_alt_6195, __frontier_6107_use_dense_6306, _G_T_6118, _G_stored_6123, _G_stored_6207, _G_stored_6237, _G_stored_6267, _G_stored_6298, _frontier_6107, _frontier_alt_6131, _unvisited_alt_6147, _unvisited_in_dense_6150, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_e482b1598c5143bcae3311c31e85a738(frontier, _G_T_6118, _unvisited_alt_6147, __G_T_6118_stored_6126, __G_T_6118_stored_6223, __G_T_6118_stored_6253, __G_T_6118_stored_6283, __G_T_6118_stored_6314, __frontier_6107_alt_6195, __frontier_6107_use_dense_6306, _G_stored_6123, _G_stored_6207, _G_stored_6237, _G_stored_6267, _G_stored_6298, _frontier_alt_6131, _unvisited_in_dense_6150, G, H, W, bc_update, d, nS0, paths, unvisited, upd, _frontier_6107, _short_circuit_12986, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(_G_T_6118, 0))
                        _short_circuit_12986 = glam_release!(_short_circuit_12986, glam_args)
                    end
                    __frontier_6107_in_dense_6198 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_6118_stored_6126, __G_T_6118_stored_6223, __G_T_6118_stored_6253, __G_T_6118_stored_6283, __G_T_6118_stored_6314, __frontier_6107_alt_6195, __frontier_6107_in_dense_6198, _G_T_6118, _G_stored_6123, _G_stored_6207, _G_stored_6237, _G_stored_6267, _G_stored_6298, _frontier_6107, _frontier_alt_6131, _unvisited_alt_6147, _unvisited_in_dense_6150, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_473b52a6050b4b34bf393a1dc7bd20e7(__frontier_6107_use_dense_6306, __G_T_6118_stored_6126, __G_T_6118_stored_6223, __G_T_6118_stored_6253, __G_T_6118_stored_6283, __G_T_6118_stored_6314, __frontier_6107_alt_6195, _G_T_6118, _G_stored_6123, _G_stored_6207, _G_stored_6237, _G_stored_6267, _G_stored_6298, _frontier_6107, _frontier_alt_6131, _unvisited_alt_6147, _unvisited_in_dense_6150, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_6107_in_dense_6198)
                    __frontier_6107_use_dense_6306 = glam_release!(__frontier_6107_use_dense_6306, glam_args)
                end
            end
        end
        __frontier_alt_6131_size_6137 = glam_size(_frontier_alt_6131, 0)
        __frontier_alt_6131_size_6138 = glam_size(_frontier_alt_6131, 1)
        if __frontier_6107_in_dense_6198[]
            __frontier_6107_stored_6139 = glam_nnz(__frontier_6107_alt_6195, ___frontier_6107_alt_6195_nnz_count_6199, 0)
            __frontier_6107_stored_6140 = glam_nnz(__frontier_6107_alt_6195, ___frontier_6107_alt_6195_nnz_count_6199, 1)
            _frontier_est_6141 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _frontier_use_dense_6136 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__G_T_6118_stored_6126, __G_T_6118_stored_6223, __G_T_6118_stored_6253, __G_T_6118_stored_6283, __G_T_6118_stored_6314, __frontier_6107_alt_6195, __frontier_6107_in_dense_6198, _G_T_6118, _G_stored_6123, _G_stored_6207, _G_stored_6237, _G_stored_6267, _G_stored_6298, _frontier_6107, _frontier_alt_6131, _frontier_use_dense_6136, _unvisited_alt_6147, _unvisited_in_dense_6150, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_0c3c8a5942a14d6e8ee9be1066339cd4(__frontier_6107_stored_6139, __frontier_6107_stored_6140, __frontier_alt_6131_size_6137, __frontier_alt_6131_size_6138, __G_T_6118_stored_6126, __G_T_6118_stored_6223, __G_T_6118_stored_6253, __G_T_6118_stored_6283, __G_T_6118_stored_6314, __frontier_6107_alt_6195, __frontier_6107_in_dense_6198, _G_T_6118, _G_stored_6123, _G_stored_6207, _G_stored_6237, _G_stored_6267, _G_stored_6298, _frontier_6107, _frontier_alt_6131, _unvisited_alt_6147, _unvisited_in_dense_6150, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_est_6141, _frontier_use_dense_6136)
            __frontier_6107_stored_6139 = glam_release!(__frontier_6107_stored_6139, glam_args)
            __frontier_6107_stored_6140 = glam_release!(__frontier_6107_stored_6140, glam_args)
            __frontier_alt_6131_size_6137 = glam_release!(__frontier_alt_6131_size_6137, glam_args)
            __frontier_alt_6131_size_6138 = glam_release!(__frontier_alt_6131_size_6138, glam_args)
            _frontier_est_6141 = glam_release!(_frontier_est_6141, glam_args)
            if _frontier_use_dense_6136[]
                __frontier_alt_6131_nnz_count_6135 = glam_release!(__frontier_alt_6131_nnz_count_6135, glam_args)
                _frontier_alt_6131 = glam_release!(_frontier_alt_6131, glam_args)
                _frontier_alt_6131 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__frontier_6107_alt_6195, 0), finch_size(__frontier_6107_alt_6195, 1), ))
                __frontier_alt_6131_nnz_count_6135 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__G_T_6118_stored_6126, __G_T_6118_stored_6223, __G_T_6118_stored_6253, __G_T_6118_stored_6283, __G_T_6118_stored_6314, __frontier_6107_alt_6195, __frontier_6107_in_dense_6198, _G_T_6118, _G_stored_6123, _G_stored_6207, _G_stored_6237, _G_stored_6267, _G_stored_6298, _frontier_6107, _frontier_alt_6131, _unvisited_alt_6147, _unvisited_in_dense_6150, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_alt_6131_nnz_count_6135, ) = kernel_8fe49290b4c24a19a2e41808ac30c0e6(__frontier_6107_alt_6195, __G_T_6118_stored_6126, __G_T_6118_stored_6223, __G_T_6118_stored_6253, __G_T_6118_stored_6283, __G_T_6118_stored_6314, __frontier_6107_in_dense_6198, _G_T_6118, _G_stored_6123, _G_stored_6207, _G_stored_6237, _G_stored_6267, _G_stored_6298, _frontier_6107, _unvisited_alt_6147, _unvisited_in_dense_6150, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_alt_6131, __frontier_alt_6131_nnz_count_6135, finch_size(__frontier_6107_alt_6195, 0), finch_size(__frontier_6107_alt_6195, 1))
                _frontier_use_dense_6136 = glam_release!(_frontier_use_dense_6136, glam_args)
                __frontier_alt_6131_stored_6142 = glam_nnz(_frontier_alt_6131, __frontier_alt_6131_nnz_count_6135, 0)
                __frontier_alt_6131_stored_6143 = glam_nnz(_frontier_alt_6131, __frontier_alt_6131_nnz_count_6135, 1)
                __frontier_alt_6131_size_6144 = glam_size(_frontier_alt_6131, 0)
                __frontier_alt_6131_size_6145 = glam_size(_frontier_alt_6131, 1)
                _frontier_use_dense_6136 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _frontier_to_sparse_6146 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_6118_stored_6126, __G_T_6118_stored_6223, __G_T_6118_stored_6253, __G_T_6118_stored_6283, __G_T_6118_stored_6314, __frontier_6107_alt_6195, __frontier_6107_in_dense_6198, _G_T_6118, _G_stored_6123, _G_stored_6207, _G_stored_6237, _G_stored_6267, _G_stored_6298, _frontier_6107, _frontier_alt_6131, _frontier_to_sparse_6146, _frontier_use_dense_6136, _unvisited_alt_6147, _unvisited_in_dense_6150, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_0ef54d8c1bfe4809876d982317a72365(__frontier_alt_6131_stored_6142, __frontier_alt_6131_stored_6143, __frontier_alt_6131_size_6144, __frontier_alt_6131_size_6145, __G_T_6118_stored_6126, __G_T_6118_stored_6223, __G_T_6118_stored_6253, __G_T_6118_stored_6283, __G_T_6118_stored_6314, __frontier_6107_alt_6195, __frontier_6107_in_dense_6198, _G_T_6118, _G_stored_6123, _G_stored_6207, _G_stored_6237, _G_stored_6267, _G_stored_6298, _frontier_6107, _frontier_alt_6131, _unvisited_alt_6147, _unvisited_in_dense_6150, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_use_dense_6136, _frontier_to_sparse_6146)
                __frontier_alt_6131_size_6144 = glam_release!(__frontier_alt_6131_size_6144, glam_args)
                __frontier_alt_6131_size_6145 = glam_release!(__frontier_alt_6131_size_6145, glam_args)
                __frontier_alt_6131_stored_6142 = glam_release!(__frontier_alt_6131_stored_6142, glam_args)
                __frontier_alt_6131_stored_6143 = glam_release!(__frontier_alt_6131_stored_6143, glam_args)
                if _frontier_to_sparse_6146[]
                    _frontier_to_sparse_6146 = glam_release!(_frontier_to_sparse_6146, glam_args)
                    frontier = glam_release!(frontier, glam_args)
                    frontier = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_6107_alt_6195, 0), finch_size(__frontier_6107_alt_6195, 1), ))
                    (__G_T_6118_stored_6126, __G_T_6118_stored_6223, __G_T_6118_stored_6253, __G_T_6118_stored_6283, __G_T_6118_stored_6314, __frontier_6107_alt_6195, __frontier_6107_in_dense_6198, _G_T_6118, _G_stored_6123, _G_stored_6207, _G_stored_6237, _G_stored_6267, _G_stored_6298, _frontier_6107, _frontier_alt_6131, _frontier_use_dense_6136, _unvisited_alt_6147, _unvisited_in_dense_6150, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_f3eea4af22724ef0858a35a315fd9804(__frontier_6107_alt_6195, __G_T_6118_stored_6126, __G_T_6118_stored_6223, __G_T_6118_stored_6253, __G_T_6118_stored_6283, __G_T_6118_stored_6314, __frontier_6107_in_dense_6198, _G_T_6118, _G_stored_6123, _G_stored_6207, _G_stored_6237, _G_stored_6267, _G_stored_6298, _frontier_6107, _frontier_alt_6131, _frontier_use_dense_6136, _unvisited_alt_6147, _unvisited_in_dense_6150, G, H, W, bc_update, d, nS0, paths, unvisited, upd, frontier, finch_size(__frontier_6107_alt_6195, 0), finch_size(__frontier_6107_alt_6195, 1))
                else
                    _frontier_to_sparse_6146 = glam_release!(_frontier_to_sparse_6146, glam_args)
                end
            else
                frontier = glam_release!(frontier, glam_args)
                frontier = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_6107_alt_6195, 0), finch_size(__frontier_6107_alt_6195, 1), ))
                (__G_T_6118_stored_6126, __G_T_6118_stored_6223, __G_T_6118_stored_6253, __G_T_6118_stored_6283, __G_T_6118_stored_6314, __frontier_6107_alt_6195, __frontier_6107_in_dense_6198, _G_T_6118, _G_stored_6123, _G_stored_6207, _G_stored_6237, _G_stored_6267, _G_stored_6298, _frontier_6107, _frontier_alt_6131, _frontier_use_dense_6136, _unvisited_alt_6147, _unvisited_in_dense_6150, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_f3eea4af22724ef0858a35a315fd9804(__frontier_6107_alt_6195, __G_T_6118_stored_6126, __G_T_6118_stored_6223, __G_T_6118_stored_6253, __G_T_6118_stored_6283, __G_T_6118_stored_6314, __frontier_6107_in_dense_6198, _G_T_6118, _G_stored_6123, _G_stored_6207, _G_stored_6237, _G_stored_6267, _G_stored_6298, _frontier_6107, _frontier_alt_6131, _frontier_use_dense_6136, _unvisited_alt_6147, _unvisited_in_dense_6150, G, H, W, bc_update, d, nS0, paths, unvisited, upd, frontier, finch_size(__frontier_6107_alt_6195, 0), finch_size(__frontier_6107_alt_6195, 1))
            end
        else
            __frontier_6107_stored_6139 = glam_dimension_size(_frontier_6107, 0)
            __frontier_6107_stored_6140 = glam_dimension_size(_frontier_6107, 1)
            _frontier_est_6141 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _frontier_use_dense_6136 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__G_T_6118_stored_6126, __G_T_6118_stored_6223, __G_T_6118_stored_6253, __G_T_6118_stored_6283, __G_T_6118_stored_6314, __frontier_6107_alt_6195, __frontier_6107_in_dense_6198, _G_T_6118, _G_stored_6123, _G_stored_6207, _G_stored_6237, _G_stored_6267, _G_stored_6298, _frontier_6107, _frontier_alt_6131, _frontier_use_dense_6136, _unvisited_alt_6147, _unvisited_in_dense_6150, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_0c3c8a5942a14d6e8ee9be1066339cd4(__frontier_6107_stored_6139, __frontier_6107_stored_6140, __frontier_alt_6131_size_6137, __frontier_alt_6131_size_6138, __G_T_6118_stored_6126, __G_T_6118_stored_6223, __G_T_6118_stored_6253, __G_T_6118_stored_6283, __G_T_6118_stored_6314, __frontier_6107_alt_6195, __frontier_6107_in_dense_6198, _G_T_6118, _G_stored_6123, _G_stored_6207, _G_stored_6237, _G_stored_6267, _G_stored_6298, _frontier_6107, _frontier_alt_6131, _unvisited_alt_6147, _unvisited_in_dense_6150, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_est_6141, _frontier_use_dense_6136)
            __frontier_6107_stored_6139 = glam_release!(__frontier_6107_stored_6139, glam_args)
            __frontier_6107_stored_6140 = glam_release!(__frontier_6107_stored_6140, glam_args)
            __frontier_alt_6131_size_6137 = glam_release!(__frontier_alt_6131_size_6137, glam_args)
            __frontier_alt_6131_size_6138 = glam_release!(__frontier_alt_6131_size_6138, glam_args)
            _frontier_est_6141 = glam_release!(_frontier_est_6141, glam_args)
            if _frontier_use_dense_6136[]
                __frontier_alt_6131_nnz_count_6135 = glam_release!(__frontier_alt_6131_nnz_count_6135, glam_args)
                _frontier_alt_6131 = glam_release!(_frontier_alt_6131, glam_args)
                _frontier_alt_6131 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_frontier_6107, 0), finch_size(_frontier_6107, 1), ))
                __frontier_alt_6131_nnz_count_6135 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__G_T_6118_stored_6126, __G_T_6118_stored_6223, __G_T_6118_stored_6253, __G_T_6118_stored_6283, __G_T_6118_stored_6314, __frontier_6107_alt_6195, __frontier_6107_in_dense_6198, _G_T_6118, _G_stored_6123, _G_stored_6207, _G_stored_6237, _G_stored_6267, _G_stored_6298, _frontier_6107, _frontier_alt_6131, _unvisited_alt_6147, _unvisited_in_dense_6150, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_alt_6131_nnz_count_6135, ) = kernel_8c48a3c7cbc442338da3cf7ca3ff7d61(_frontier_6107, __G_T_6118_stored_6126, __G_T_6118_stored_6223, __G_T_6118_stored_6253, __G_T_6118_stored_6283, __G_T_6118_stored_6314, __frontier_6107_alt_6195, __frontier_6107_in_dense_6198, _G_T_6118, _G_stored_6123, _G_stored_6207, _G_stored_6237, _G_stored_6267, _G_stored_6298, _unvisited_alt_6147, _unvisited_in_dense_6150, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_alt_6131, __frontier_alt_6131_nnz_count_6135, finch_size(_frontier_6107, 0), finch_size(_frontier_6107, 1))
                _frontier_use_dense_6136 = glam_release!(_frontier_use_dense_6136, glam_args)
                __frontier_alt_6131_stored_6142 = glam_nnz(_frontier_alt_6131, __frontier_alt_6131_nnz_count_6135, 0)
                __frontier_alt_6131_stored_6143 = glam_nnz(_frontier_alt_6131, __frontier_alt_6131_nnz_count_6135, 1)
                __frontier_alt_6131_size_6144 = glam_size(_frontier_alt_6131, 0)
                __frontier_alt_6131_size_6145 = glam_size(_frontier_alt_6131, 1)
                _frontier_use_dense_6136 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _frontier_to_sparse_6146 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_6118_stored_6126, __G_T_6118_stored_6223, __G_T_6118_stored_6253, __G_T_6118_stored_6283, __G_T_6118_stored_6314, __frontier_6107_alt_6195, __frontier_6107_in_dense_6198, _G_T_6118, _G_stored_6123, _G_stored_6207, _G_stored_6237, _G_stored_6267, _G_stored_6298, _frontier_6107, _frontier_alt_6131, _frontier_to_sparse_6146, _frontier_use_dense_6136, _unvisited_alt_6147, _unvisited_in_dense_6150, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_0ef54d8c1bfe4809876d982317a72365(__frontier_alt_6131_stored_6142, __frontier_alt_6131_stored_6143, __frontier_alt_6131_size_6144, __frontier_alt_6131_size_6145, __G_T_6118_stored_6126, __G_T_6118_stored_6223, __G_T_6118_stored_6253, __G_T_6118_stored_6283, __G_T_6118_stored_6314, __frontier_6107_alt_6195, __frontier_6107_in_dense_6198, _G_T_6118, _G_stored_6123, _G_stored_6207, _G_stored_6237, _G_stored_6267, _G_stored_6298, _frontier_6107, _frontier_alt_6131, _unvisited_alt_6147, _unvisited_in_dense_6150, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_use_dense_6136, _frontier_to_sparse_6146)
                __frontier_alt_6131_size_6144 = glam_release!(__frontier_alt_6131_size_6144, glam_args)
                __frontier_alt_6131_size_6145 = glam_release!(__frontier_alt_6131_size_6145, glam_args)
                __frontier_alt_6131_stored_6142 = glam_release!(__frontier_alt_6131_stored_6142, glam_args)
                __frontier_alt_6131_stored_6143 = glam_release!(__frontier_alt_6131_stored_6143, glam_args)
                if _frontier_to_sparse_6146[]
                    _frontier_to_sparse_6146 = glam_release!(_frontier_to_sparse_6146, glam_args)
                    frontier = glam_release!(frontier, glam_args)
                    frontier = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_frontier_alt_6131, 0), finch_size(_frontier_alt_6131, 1), ))
                    (__G_T_6118_stored_6126, __G_T_6118_stored_6223, __G_T_6118_stored_6253, __G_T_6118_stored_6283, __G_T_6118_stored_6314, __frontier_6107_alt_6195, __frontier_6107_in_dense_6198, _G_T_6118, _G_stored_6123, _G_stored_6207, _G_stored_6237, _G_stored_6267, _G_stored_6298, _frontier_6107, _frontier_alt_6131, _frontier_use_dense_6136, _unvisited_alt_6147, _unvisited_in_dense_6150, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_a3feea1cbcfe4830936716c74074b85a(_frontier_alt_6131, __G_T_6118_stored_6126, __G_T_6118_stored_6223, __G_T_6118_stored_6253, __G_T_6118_stored_6283, __G_T_6118_stored_6314, __frontier_6107_alt_6195, __frontier_6107_in_dense_6198, _G_T_6118, _G_stored_6123, _G_stored_6207, _G_stored_6237, _G_stored_6267, _G_stored_6298, _frontier_6107, _frontier_use_dense_6136, _unvisited_alt_6147, _unvisited_in_dense_6150, G, H, W, bc_update, d, nS0, paths, unvisited, upd, frontier, finch_size(_frontier_alt_6131, 0), finch_size(_frontier_alt_6131, 1))
                else
                    _frontier_to_sparse_6146 = glam_release!(_frontier_to_sparse_6146, glam_args)
                end
            else
                frontier = glam_release!(frontier, glam_args)
                frontier = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_frontier_6107, 0), finch_size(_frontier_6107, 1), ))
                (__G_T_6118_stored_6126, __G_T_6118_stored_6223, __G_T_6118_stored_6253, __G_T_6118_stored_6283, __G_T_6118_stored_6314, __frontier_6107_alt_6195, __frontier_6107_in_dense_6198, _G_T_6118, _G_stored_6123, _G_stored_6207, _G_stored_6237, _G_stored_6267, _G_stored_6298, _frontier_6107, _frontier_alt_6131, _frontier_use_dense_6136, _unvisited_alt_6147, _unvisited_in_dense_6150, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_d8c83f2c43de4e2798d5fd7c3c609c04(_frontier_6107, __G_T_6118_stored_6126, __G_T_6118_stored_6223, __G_T_6118_stored_6253, __G_T_6118_stored_6283, __G_T_6118_stored_6314, __frontier_6107_alt_6195, __frontier_6107_in_dense_6198, _G_T_6118, _G_stored_6123, _G_stored_6207, _G_stored_6237, _G_stored_6267, _G_stored_6298, _frontier_alt_6131, _frontier_use_dense_6136, _unvisited_alt_6147, _unvisited_in_dense_6150, G, H, W, bc_update, d, nS0, paths, unvisited, upd, frontier, finch_size(_frontier_6107, 0), finch_size(_frontier_6107, 1))
            end
        end
        _frontier_in_dense_6134 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (__G_T_6118_stored_6126, __G_T_6118_stored_6223, __G_T_6118_stored_6253, __G_T_6118_stored_6283, __G_T_6118_stored_6314, __frontier_6107_alt_6195, __frontier_6107_in_dense_6198, _G_T_6118, _G_stored_6123, _G_stored_6207, _G_stored_6237, _G_stored_6267, _G_stored_6298, _frontier_6107, _frontier_alt_6131, _frontier_in_dense_6134, _frontier_use_dense_6136, _unvisited_alt_6147, _unvisited_in_dense_6150, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_cb0fcc6f8623466f8f18f06bc12d52a7(_frontier_use_dense_6136, __G_T_6118_stored_6126, __G_T_6118_stored_6223, __G_T_6118_stored_6253, __G_T_6118_stored_6283, __G_T_6118_stored_6314, __frontier_6107_alt_6195, __frontier_6107_in_dense_6198, _G_T_6118, _G_stored_6123, _G_stored_6207, _G_stored_6237, _G_stored_6267, _G_stored_6298, _frontier_6107, _frontier_alt_6131, _unvisited_alt_6147, _unvisited_in_dense_6150, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_in_dense_6134)
        if _frontier_use_dense_6136[]
            _frontier_use_dense_6136 = glam_release!(_frontier_use_dense_6136, glam_args)
            nonempty = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__G_T_6118_stored_6126, __G_T_6118_stored_6223, __G_T_6118_stored_6253, __G_T_6118_stored_6283, __G_T_6118_stored_6314, __frontier_6107_alt_6195, __frontier_6107_in_dense_6198, _G_T_6118, _G_stored_6123, _G_stored_6207, _G_stored_6237, _G_stored_6267, _G_stored_6298, _frontier_6107, _frontier_alt_6131, _frontier_in_dense_6134, _unvisited_alt_6147, _unvisited_in_dense_6150, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, ) = kernel_7a4019c93afe402c9a00b3de42d14b47(_frontier_alt_6131, __G_T_6118_stored_6126, __G_T_6118_stored_6223, __G_T_6118_stored_6253, __G_T_6118_stored_6283, __G_T_6118_stored_6314, __frontier_6107_alt_6195, __frontier_6107_in_dense_6198, _G_T_6118, _G_stored_6123, _G_stored_6207, _G_stored_6237, _G_stored_6267, _G_stored_6298, _frontier_6107, _frontier_in_dense_6134, _unvisited_alt_6147, _unvisited_in_dense_6150, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, nonempty, finch_size(_frontier_alt_6131, 0), finch_size(_frontier_alt_6131, 1))
        else
            _frontier_use_dense_6136 = glam_release!(_frontier_use_dense_6136, glam_args)
            nonempty = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__G_T_6118_stored_6126, __G_T_6118_stored_6223, __G_T_6118_stored_6253, __G_T_6118_stored_6283, __G_T_6118_stored_6314, __frontier_6107_alt_6195, __frontier_6107_in_dense_6198, _G_T_6118, _G_stored_6123, _G_stored_6207, _G_stored_6237, _G_stored_6267, _G_stored_6298, _frontier_6107, _frontier_alt_6131, _frontier_in_dense_6134, _unvisited_alt_6147, _unvisited_in_dense_6150, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, ) = kernel_4e4c886d8c254b3a87713ea28c17d555(frontier, __G_T_6118_stored_6126, __G_T_6118_stored_6223, __G_T_6118_stored_6253, __G_T_6118_stored_6283, __G_T_6118_stored_6314, __frontier_6107_alt_6195, __frontier_6107_in_dense_6198, _G_T_6118, _G_stored_6123, _G_stored_6207, _G_stored_6237, _G_stored_6267, _G_stored_6298, _frontier_6107, _frontier_alt_6131, _frontier_in_dense_6134, _unvisited_alt_6147, _unvisited_in_dense_6150, G, H, W, bc_update, d, nS0, paths, unvisited, upd, nonempty, finch_size(frontier, 0), finch_size(frontier, 1))
        end
    end
    nonempty = glam_release!(nonempty, glam_args)
    ___frontier_6107_alt_6195_nnz_count_6199 = glam_release!(___frontier_6107_alt_6195_nnz_count_6199, glam_args)
    __G_T_6118_stored_6126 = glam_release!(__G_T_6118_stored_6126, glam_args)
    __G_T_6118_stored_6223 = glam_release!(__G_T_6118_stored_6223, glam_args)
    __G_T_6118_stored_6253 = glam_release!(__G_T_6118_stored_6253, glam_args)
    __G_T_6118_stored_6283 = glam_release!(__G_T_6118_stored_6283, glam_args)
    __G_T_6118_stored_6314 = glam_release!(__G_T_6118_stored_6314, glam_args)
    __frontier_6107_alt_6195 = glam_release!(__frontier_6107_alt_6195, glam_args)
    __frontier_alt_6131_nnz_count_6135 = glam_release!(__frontier_alt_6131_nnz_count_6135, glam_args)
    _G_T_6118 = glam_release!(_G_T_6118, glam_args)
    _G_stored_6123 = glam_release!(_G_stored_6123, glam_args)
    _G_stored_6207 = glam_release!(_G_stored_6207, glam_args)
    _G_stored_6237 = glam_release!(_G_stored_6237, glam_args)
    _G_stored_6267 = glam_release!(_G_stored_6267, glam_args)
    _G_stored_6298 = glam_release!(_G_stored_6298, glam_args)
    _frontier_6107 = glam_release!(_frontier_6107, glam_args)
    _frontier_alt_6131 = glam_release!(_frontier_alt_6131, glam_args)
    _unvisited_alt_6147 = glam_release!(_unvisited_alt_6147, glam_args)
    _unvisited_nnz_count_6151 = glam_release!(_unvisited_nnz_count_6151, glam_args)
    frontier = glam_release!(frontier, glam_args)
    unvisited = glam_release!(unvisited, glam_args)
    if _frontier_in_dense_6134[]
        _frontier_in_dense_6134 = glam_release!(_frontier_in_dense_6134, glam_args)
    else
        _frontier_in_dense_6134 = glam_release!(_frontier_in_dense_6134, glam_args)
    end
    _unvisited_in_alt_6194 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (__frontier_6107_in_dense_6198, _unvisited_in_alt_6194, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_add5591c92594ac6bddefea334992afa(_unvisited_in_dense_6150, __frontier_6107_in_dense_6198, G, H, W, bc_update, d, nS0, paths, upd, _unvisited_in_alt_6194)
    _unvisited_in_dense_6150 = glam_release!(_unvisited_in_dense_6150, glam_args)
    if _unvisited_in_alt_6194[]
        _unvisited_in_alt_6194 = glam_release!(_unvisited_in_alt_6194, glam_args)
    else
        _unvisited_in_alt_6194 = glam_release!(_unvisited_in_alt_6194, glam_args)
    end
    if __frontier_6107_in_dense_6198[]
        __frontier_6107_in_dense_6198 = glam_release!(__frontier_6107_in_dense_6198, glam_args)
    else
        __frontier_6107_in_dense_6198 = glam_release!(__frontier_6107_in_dense_6198, glam_args)
    end
    _condition_6115 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (_condition_6115, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_d3a9507b710d450d91ee0a0449f40ef5(bc_update, d, G, H, W, nS0, paths, upd, _condition_6115, finch_size(bc_update, 0), finch_size(bc_update, 1))
    _init_arg_6323 = glam_size(W, 0)
    _init_arg_6324 = glam_size(W, 1)
    _W_alt_6322 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(_init_arg_6323[]) * Int(_init_arg_6324[]))), Int(_init_arg_6324[])), Int(_init_arg_6323[])))
    _init_arg_6323 = glam_release!(_init_arg_6323, glam_args)
    _init_arg_6324 = glam_release!(_init_arg_6324, glam_args)
    __W_alt_6322_nnz_count_6326 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
    __W_alt_6322_nnz_count_6326 = glam_release!(__W_alt_6322_nnz_count_6326, glam_args)
    _W_in_dense_6325 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (_W_alt_6322, _W_in_dense_6325, _condition_6115, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_17e0f9c69af64d5b8d1cca47e011e452(_W_alt_6322, _condition_6115, G, H, W, bc_update, d, nS0, paths, upd, _W_in_dense_6325)
    _init_arg_6339 = glam_size(upd, 0)
    _init_arg_6340 = glam_size(upd, 1)
    _upd_alt_6338 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(_init_arg_6339[]) * Int(_init_arg_6340[]))), Int(_init_arg_6340[])), Int(_init_arg_6339[])))
    _init_arg_6339 = glam_release!(_init_arg_6339, glam_args)
    _init_arg_6340 = glam_release!(_init_arg_6340, glam_args)
    __upd_alt_6338_nnz_count_6342 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
    __upd_alt_6338_nnz_count_6342 = glam_release!(__upd_alt_6338_nnz_count_6342, glam_args)
    _upd_in_dense_6341 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (_W_alt_6322, _W_in_dense_6325, _condition_6115, _upd_alt_6338, _upd_in_dense_6341, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_fc54df0d04b447d5a45dc820d768f880(_W_alt_6322, _W_in_dense_6325, _condition_6115, _upd_alt_6338, G, H, W, bc_update, d, nS0, paths, upd, _upd_in_dense_6341)
    while _condition_6115[]
        _condition_6115 = glam_release!(_condition_6115, glam_args)
        _H_size_6102 = glam_size(H, 1)
        _W_in_dense_6325 = glam_release!(_W_in_dense_6325, glam_args)
        _upd_in_dense_6341 = glam_release!(_upd_in_dense_6341, glam_args)
        _H_size_6103 = glam_size(H, 2)
        _H_slice_6101 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, fill(Bool(false), 0)), Int(_H_size_6103[]), Finch.PlusOneVector(zeros(Int64, Int(_H_size_6102[]) + 1)), Finch.PlusOneVector(Int64[])), Int(_H_size_6102[])))
        _init_arg_6116 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        (_H_size_6102, _H_size_6103, _H_slice_6101, _W_alt_6322, _upd_alt_6338, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_f7ce1d39631a4921959cc6c6cee64681(d, _H_slice_6101, H, _H_size_6102, _H_size_6103, _W_alt_6322, _upd_alt_6338, G, W, bc_update, nS0, paths, upd, _init_arg_6116, finch_size(H, 1), finch_size(H, 2))
        _init_arg_6116 = glam_release!(_init_arg_6116, glam_args)
        __W_alt_6322_size_6328 = glam_size(_W_alt_6322, 0)
        __W_alt_6322_size_6329 = glam_size(_W_alt_6322, 1)
        __H_slice_6101_stored_6330 = glam_dimension_size(_H_slice_6101, 0)
        __H_slice_6101_stored_6331 = glam_dimension_size(_H_slice_6101, 1)
        _W_est_6332 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        _W_use_dense_6327 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (_H_size_6102, _H_size_6103, _H_slice_6101, _W_alt_6322, _W_use_dense_6327, _upd_alt_6338, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_e2fcf597bea742dda39983d8236b048b(__H_slice_6101_stored_6330, __H_slice_6101_stored_6331, __W_alt_6322_size_6328, __W_alt_6322_size_6329, _H_size_6102, _H_size_6103, _H_slice_6101, _W_alt_6322, _upd_alt_6338, G, H, W, bc_update, d, nS0, paths, upd, _W_est_6332, _W_use_dense_6327)
        __H_slice_6101_stored_6330 = glam_release!(__H_slice_6101_stored_6330, glam_args)
        __H_slice_6101_stored_6331 = glam_release!(__H_slice_6101_stored_6331, glam_args)
        __W_alt_6322_size_6328 = glam_release!(__W_alt_6322_size_6328, glam_args)
        __W_alt_6322_size_6329 = glam_release!(__W_alt_6322_size_6329, glam_args)
        _W_est_6332 = glam_release!(_W_est_6332, glam_args)
        if _W_use_dense_6327[]
            _W_alt_6322 = glam_release!(_W_alt_6322, glam_args)
            _W_alt_6322 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_H_slice_6101, 0), finch_size(_H_slice_6101, 1), ))
            __W_alt_6322_nnz_count_6326 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (_H_size_6102, _H_size_6103, _W_alt_6322, _upd_alt_6338, G, H, W, bc_update, d, nS0, paths, upd, __W_alt_6322_nnz_count_6326, ) = kernel_46a69bbd8da94a42a99c75f3c9412b10(_H_slice_6101, bc_update, paths, _H_size_6102, _H_size_6103, _upd_alt_6338, G, H, W, d, nS0, upd, _W_alt_6322, __W_alt_6322_nnz_count_6326, finch_size(_H_slice_6101, 0), finch_size(_H_slice_6101, 1))
            _H_slice_6101 = glam_release!(_H_slice_6101, glam_args)
            _W_use_dense_6327 = glam_release!(_W_use_dense_6327, glam_args)
            __W_alt_6322_stored_6333 = glam_nnz(_W_alt_6322, __W_alt_6322_nnz_count_6326, 0)
            __W_alt_6322_stored_6334 = glam_nnz(_W_alt_6322, __W_alt_6322_nnz_count_6326, 1)
            __W_alt_6322_nnz_count_6326 = glam_release!(__W_alt_6322_nnz_count_6326, glam_args)
            __W_alt_6322_size_6335 = glam_size(_W_alt_6322, 0)
            __W_alt_6322_size_6336 = glam_size(_W_alt_6322, 1)
            _W_use_dense_6327 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            _W_to_sparse_6337 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_H_size_6102, _H_size_6103, _W_alt_6322, _W_to_sparse_6337, _W_use_dense_6327, _upd_alt_6338, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_597be9aabf7e40b0ba0b741f245b6729(__W_alt_6322_stored_6333, __W_alt_6322_stored_6334, __W_alt_6322_size_6335, __W_alt_6322_size_6336, _H_size_6102, _H_size_6103, _W_alt_6322, _upd_alt_6338, G, H, W, bc_update, d, nS0, paths, upd, _W_use_dense_6327, _W_to_sparse_6337)
            __W_alt_6322_size_6335 = glam_release!(__W_alt_6322_size_6335, glam_args)
            __W_alt_6322_size_6336 = glam_release!(__W_alt_6322_size_6336, glam_args)
            __W_alt_6322_stored_6333 = glam_release!(__W_alt_6322_stored_6333, glam_args)
            __W_alt_6322_stored_6334 = glam_release!(__W_alt_6322_stored_6334, glam_args)
            if _W_to_sparse_6337[]
                _W_to_sparse_6337 = glam_release!(_W_to_sparse_6337, glam_args)
                W = glam_release!(W, glam_args)
                W = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_W_alt_6322, 0), finch_size(_W_alt_6322, 1), ))
                (_H_size_6102, _H_size_6103, _W_alt_6322, _W_use_dense_6327, _upd_alt_6338, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_e29bf20a491446dc9430e2a99c1b31d9(_W_alt_6322, _H_size_6102, _H_size_6103, _W_use_dense_6327, _upd_alt_6338, G, H, bc_update, d, nS0, paths, upd, W, finch_size(_W_alt_6322, 0), finch_size(_W_alt_6322, 1))
            else
                _W_to_sparse_6337 = glam_release!(_W_to_sparse_6337, glam_args)
            end
        else
            W = glam_release!(W, glam_args)
            W = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_H_slice_6101, 0), finch_size(_H_slice_6101, 1), ))
            (_H_size_6102, _H_size_6103, _W_alt_6322, _W_use_dense_6327, _upd_alt_6338, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_d4f13c75406b4a56b539115a87010d5c(_H_slice_6101, bc_update, paths, _H_size_6102, _H_size_6103, _W_alt_6322, _W_use_dense_6327, _upd_alt_6338, G, H, d, nS0, upd, W, finch_size(_H_slice_6101, 0), finch_size(_H_slice_6101, 1))
            _H_slice_6101 = glam_release!(_H_slice_6101, glam_args)
        end
        _W_in_dense_6325 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (_H_size_6102, _H_size_6103, _W_alt_6322, _W_in_dense_6325, _W_use_dense_6327, _upd_alt_6338, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_dd51cc3847814c0ebfbc652cd92472da(_W_use_dense_6327, _H_size_6102, _H_size_6103, _W_alt_6322, _upd_alt_6338, G, H, W, bc_update, d, nS0, paths, upd, _W_in_dense_6325)
        _H_slice_6104 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, fill(Bool(false), 0)), Int(_H_size_6103[]), Finch.PlusOneVector(zeros(Int64, Int(_H_size_6102[]) + 1)), Finch.PlusOneVector(Int64[])), Int(_H_size_6102[])))
        _H_size_6102 = glam_release!(_H_size_6102, glam_args)
        _H_size_6103 = glam_release!(_H_size_6103, glam_args)
        _init_arg_6117 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        (_H_slice_6104, _W_alt_6322, _W_in_dense_6325, _W_use_dense_6327, _upd_alt_6338, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_32feb9b5dbb943998c1f01aff1ba2f00(d, _H_slice_6104, H, _W_alt_6322, _W_in_dense_6325, _W_use_dense_6327, _upd_alt_6338, G, W, bc_update, nS0, paths, upd, _init_arg_6117, finch_size(H, 1), finch_size(H, 2))
        _init_arg_6117 = glam_release!(_init_arg_6117, glam_args)
        if _W_use_dense_6327[]
            _W_use_dense_6327 = glam_release!(_W_use_dense_6327, glam_args)
            __upd_alt_6338_size_6344 = glam_size(_upd_alt_6338, 0)
            __upd_alt_6338_size_6345 = glam_size(_upd_alt_6338, 1)
            __H_slice_6104_stored_6346 = glam_dimension_size(_H_slice_6104, 0)
            __H_slice_6104_stored_6347 = glam_dimension_size(_H_slice_6104, 1)
            _upd_est_6348 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _upd_use_dense_6343 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_H_slice_6104, _W_alt_6322, _W_in_dense_6325, _upd_alt_6338, _upd_use_dense_6343, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_36e60bd195af479f8a026716669e26fb(__H_slice_6104_stored_6346, __H_slice_6104_stored_6347, __upd_alt_6338_size_6344, __upd_alt_6338_size_6345, _H_slice_6104, _W_alt_6322, _W_in_dense_6325, _upd_alt_6338, G, H, W, bc_update, d, nS0, paths, upd, _upd_est_6348, _upd_use_dense_6343)
            __H_slice_6104_stored_6346 = glam_release!(__H_slice_6104_stored_6346, glam_args)
            __H_slice_6104_stored_6347 = glam_release!(__H_slice_6104_stored_6347, glam_args)
            __upd_alt_6338_size_6344 = glam_release!(__upd_alt_6338_size_6344, glam_args)
            __upd_alt_6338_size_6345 = glam_release!(__upd_alt_6338_size_6345, glam_args)
            _upd_est_6348 = glam_release!(_upd_est_6348, glam_args)
            if _upd_use_dense_6343[]
                _upd_alt_6338 = glam_release!(_upd_alt_6338, glam_args)
                _upd_alt_6338 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_H_slice_6104, 0), finch_size(_H_slice_6104, 1), ))
                __upd_alt_6338_nnz_count_6342 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (_W_alt_6322, _W_in_dense_6325, _upd_alt_6338, G, H, W, bc_update, d, nS0, paths, upd, __upd_alt_6338_nnz_count_6342, ) = kernel_d267022dcf4741e9bd82a09671c23976(_H_slice_6104, G, _W_alt_6322, _W_in_dense_6325, H, W, bc_update, d, nS0, paths, upd, _upd_alt_6338, __upd_alt_6338_nnz_count_6342, finch_size(_H_slice_6104, 0), finch_size(_H_slice_6104, 1), finch_size(G, 1))
                _H_slice_6104 = glam_release!(_H_slice_6104, glam_args)
                _upd_use_dense_6343 = glam_release!(_upd_use_dense_6343, glam_args)
                __upd_alt_6338_stored_6349 = glam_nnz(_upd_alt_6338, __upd_alt_6338_nnz_count_6342, 0)
                __upd_alt_6338_stored_6350 = glam_nnz(_upd_alt_6338, __upd_alt_6338_nnz_count_6342, 1)
                __upd_alt_6338_nnz_count_6342 = glam_release!(__upd_alt_6338_nnz_count_6342, glam_args)
                __upd_alt_6338_size_6351 = glam_size(_upd_alt_6338, 0)
                __upd_alt_6338_size_6352 = glam_size(_upd_alt_6338, 1)
                _upd_use_dense_6343 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _upd_to_sparse_6353 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_W_alt_6322, _W_in_dense_6325, _upd_alt_6338, _upd_to_sparse_6353, _upd_use_dense_6343, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_f2ca96118c9a4c7abdc155695817f576(__upd_alt_6338_stored_6349, __upd_alt_6338_stored_6350, __upd_alt_6338_size_6351, __upd_alt_6338_size_6352, _W_alt_6322, _W_in_dense_6325, _upd_alt_6338, G, H, W, bc_update, d, nS0, paths, upd, _upd_use_dense_6343, _upd_to_sparse_6353)
                __upd_alt_6338_size_6351 = glam_release!(__upd_alt_6338_size_6351, glam_args)
                __upd_alt_6338_size_6352 = glam_release!(__upd_alt_6338_size_6352, glam_args)
                __upd_alt_6338_stored_6349 = glam_release!(__upd_alt_6338_stored_6349, glam_args)
                __upd_alt_6338_stored_6350 = glam_release!(__upd_alt_6338_stored_6350, glam_args)
                if _upd_to_sparse_6353[]
                    _upd_to_sparse_6353 = glam_release!(_upd_to_sparse_6353, glam_args)
                    upd = glam_release!(upd, glam_args)
                    upd = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_upd_alt_6338, 0), finch_size(_upd_alt_6338, 1), ))
                    (_W_alt_6322, _W_in_dense_6325, _upd_alt_6338, _upd_use_dense_6343, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_8a7cea5d1c5d4cf3a91bbfc2b2443778(_upd_alt_6338, _W_alt_6322, _W_in_dense_6325, _upd_use_dense_6343, G, H, W, bc_update, d, nS0, paths, upd, finch_size(_upd_alt_6338, 0), finch_size(_upd_alt_6338, 1))
                else
                    _upd_to_sparse_6353 = glam_release!(_upd_to_sparse_6353, glam_args)
                end
            else
                upd = glam_release!(upd, glam_args)
                upd = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_H_slice_6104, 0), finch_size(_H_slice_6104, 1), ))
                (_W_alt_6322, _W_in_dense_6325, _upd_alt_6338, _upd_use_dense_6343, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_091e1aab25f347439bb9dfd54ff4aa21(_H_slice_6104, G, _W_alt_6322, _W_in_dense_6325, _upd_alt_6338, _upd_use_dense_6343, H, W, bc_update, d, nS0, paths, upd, finch_size(_H_slice_6104, 0), finch_size(_H_slice_6104, 1), finch_size(G, 1))
                _H_slice_6104 = glam_release!(_H_slice_6104, glam_args)
            end
            _upd_in_dense_6341 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_W_alt_6322, _W_in_dense_6325, _upd_alt_6338, _upd_in_dense_6341, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_c17d4c4cb07c40ba9a897f9bb3980897(_upd_use_dense_6343, _W_alt_6322, _W_in_dense_6325, _upd_alt_6338, G, H, W, bc_update, d, nS0, paths, upd, _upd_in_dense_6341)
            _upd_use_dense_6343 = glam_release!(_upd_use_dense_6343, glam_args)
        else
            _W_use_dense_6327 = glam_release!(_W_use_dense_6327, glam_args)
            __upd_alt_6338_size_6355 = glam_size(_upd_alt_6338, 0)
            __upd_alt_6338_size_6356 = glam_size(_upd_alt_6338, 1)
            __H_slice_6104_stored_6357 = glam_dimension_size(_H_slice_6104, 0)
            __H_slice_6104_stored_6358 = glam_dimension_size(_H_slice_6104, 1)
            _upd_est_6359 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _upd_use_dense_6354 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_H_slice_6104, _W_alt_6322, _W_in_dense_6325, _upd_alt_6338, _upd_use_dense_6354, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_36e60bd195af479f8a026716669e26fb(__H_slice_6104_stored_6357, __H_slice_6104_stored_6358, __upd_alt_6338_size_6355, __upd_alt_6338_size_6356, _H_slice_6104, _W_alt_6322, _W_in_dense_6325, _upd_alt_6338, G, H, W, bc_update, d, nS0, paths, upd, _upd_est_6359, _upd_use_dense_6354)
            __H_slice_6104_stored_6357 = glam_release!(__H_slice_6104_stored_6357, glam_args)
            __H_slice_6104_stored_6358 = glam_release!(__H_slice_6104_stored_6358, glam_args)
            __upd_alt_6338_size_6355 = glam_release!(__upd_alt_6338_size_6355, glam_args)
            __upd_alt_6338_size_6356 = glam_release!(__upd_alt_6338_size_6356, glam_args)
            _upd_est_6359 = glam_release!(_upd_est_6359, glam_args)
            if _upd_use_dense_6354[]
                _upd_alt_6338 = glam_release!(_upd_alt_6338, glam_args)
                _upd_alt_6338 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_H_slice_6104, 0), finch_size(_H_slice_6104, 1), ))
                __upd_alt_6338_nnz_count_6342 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (_W_alt_6322, _W_in_dense_6325, _upd_alt_6338, G, H, W, bc_update, d, nS0, paths, upd, __upd_alt_6338_nnz_count_6342, ) = kernel_990a5448091c4f6392155cd223ed1a9c(_H_slice_6104, G, W, _W_alt_6322, _W_in_dense_6325, H, bc_update, d, nS0, paths, upd, _upd_alt_6338, __upd_alt_6338_nnz_count_6342, finch_size(_H_slice_6104, 0), finch_size(_H_slice_6104, 1), finch_size(G, 1))
                _H_slice_6104 = glam_release!(_H_slice_6104, glam_args)
                _upd_use_dense_6354 = glam_release!(_upd_use_dense_6354, glam_args)
                __upd_alt_6338_stored_6360 = glam_nnz(_upd_alt_6338, __upd_alt_6338_nnz_count_6342, 0)
                __upd_alt_6338_stored_6361 = glam_nnz(_upd_alt_6338, __upd_alt_6338_nnz_count_6342, 1)
                __upd_alt_6338_nnz_count_6342 = glam_release!(__upd_alt_6338_nnz_count_6342, glam_args)
                __upd_alt_6338_size_6362 = glam_size(_upd_alt_6338, 0)
                __upd_alt_6338_size_6363 = glam_size(_upd_alt_6338, 1)
                _upd_use_dense_6354 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _upd_to_sparse_6364 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_W_alt_6322, _W_in_dense_6325, _upd_alt_6338, _upd_to_sparse_6364, _upd_use_dense_6354, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_f2ca96118c9a4c7abdc155695817f576(__upd_alt_6338_stored_6360, __upd_alt_6338_stored_6361, __upd_alt_6338_size_6362, __upd_alt_6338_size_6363, _W_alt_6322, _W_in_dense_6325, _upd_alt_6338, G, H, W, bc_update, d, nS0, paths, upd, _upd_use_dense_6354, _upd_to_sparse_6364)
                __upd_alt_6338_size_6362 = glam_release!(__upd_alt_6338_size_6362, glam_args)
                __upd_alt_6338_size_6363 = glam_release!(__upd_alt_6338_size_6363, glam_args)
                __upd_alt_6338_stored_6360 = glam_release!(__upd_alt_6338_stored_6360, glam_args)
                __upd_alt_6338_stored_6361 = glam_release!(__upd_alt_6338_stored_6361, glam_args)
                if _upd_to_sparse_6364[]
                    _upd_to_sparse_6364 = glam_release!(_upd_to_sparse_6364, glam_args)
                    upd = glam_release!(upd, glam_args)
                    upd = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_upd_alt_6338, 0), finch_size(_upd_alt_6338, 1), ))
                    (_W_alt_6322, _W_in_dense_6325, _upd_alt_6338, _upd_use_dense_6354, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_8a7cea5d1c5d4cf3a91bbfc2b2443778(_upd_alt_6338, _W_alt_6322, _W_in_dense_6325, _upd_use_dense_6354, G, H, W, bc_update, d, nS0, paths, upd, finch_size(_upd_alt_6338, 0), finch_size(_upd_alt_6338, 1))
                else
                    _upd_to_sparse_6364 = glam_release!(_upd_to_sparse_6364, glam_args)
                end
            else
                upd = glam_release!(upd, glam_args)
                upd = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_H_slice_6104, 0), finch_size(_H_slice_6104, 1), ))
                (_W_alt_6322, _W_in_dense_6325, _upd_alt_6338, _upd_use_dense_6354, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_3ece5ebc4c434025b56c6fa3f3b1c043(_H_slice_6104, G, W, _W_alt_6322, _W_in_dense_6325, _upd_alt_6338, _upd_use_dense_6354, H, bc_update, d, nS0, paths, upd, finch_size(_H_slice_6104, 0), finch_size(_H_slice_6104, 1), finch_size(G, 1))
                _H_slice_6104 = glam_release!(_H_slice_6104, glam_args)
            end
            _upd_in_dense_6341 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_W_alt_6322, _W_in_dense_6325, _upd_alt_6338, _upd_in_dense_6341, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_c17d4c4cb07c40ba9a897f9bb3980897(_upd_use_dense_6354, _W_alt_6322, _W_in_dense_6325, _upd_alt_6338, G, H, W, bc_update, d, nS0, paths, upd, _upd_in_dense_6341)
            _upd_use_dense_6354 = glam_release!(_upd_use_dense_6354, glam_args)
        end
        if _upd_in_dense_6341[]
            (_W_alt_6322, _W_in_dense_6325, _upd_alt_6338, _upd_in_dense_6341, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_a43d9e76c26a42c1bd616a29229fd684(bc_update, _upd_alt_6338, paths, _W_alt_6322, _W_in_dense_6325, _upd_in_dense_6341, G, H, W, d, nS0, upd, finch_size(bc_update, 0), finch_size(bc_update, 1))
        else
            (_W_alt_6322, _W_in_dense_6325, _upd_alt_6338, _upd_in_dense_6341, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_f5596a34181f4a27b3692264b0adb54b(bc_update, upd, paths, _W_alt_6322, _W_in_dense_6325, _upd_alt_6338, _upd_in_dense_6341, G, H, W, d, nS0, finch_size(bc_update, 0), finch_size(bc_update, 1))
        end
        _d_6112 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        _condition_6115 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        glam_release!(d, glam_args)
        (_W_alt_6322, _W_in_dense_6325, _condition_6115, _upd_alt_6338, _upd_in_dense_6341, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_1e9845cefa464fea9a07014750460930(d, _W_alt_6322, _W_in_dense_6325, _upd_alt_6338, _upd_in_dense_6341, G, H, W, bc_update, nS0, paths, upd, _d_6112, _condition_6115)
    end
    _condition_6115 = glam_release!(_condition_6115, glam_args)
    _W_alt_6322 = glam_release!(_W_alt_6322, glam_args)
    _upd_alt_6338 = glam_release!(_upd_alt_6338, glam_args)
    H = glam_release!(H, glam_args)
    W = glam_release!(W, glam_args)
    d = glam_release!(d, glam_args)
    paths = glam_release!(paths, glam_args)
    upd = glam_release!(upd, glam_args)
    if _W_in_dense_6325[]
        _W_in_dense_6325 = glam_release!(_W_in_dense_6325, glam_args)
    else
        _W_in_dense_6325 = glam_release!(_W_in_dense_6325, glam_args)
    end
    if _upd_in_dense_6341[]
        _upd_in_dense_6341 = glam_release!(_upd_in_dense_6341, glam_args)
    else
        _upd_in_dense_6341 = glam_release!(_upd_in_dense_6341, glam_args)
    end
    centrality = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(bc_update, 1), ))
    _centrality_6110 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(bc_update, 1), ))
    glam_release!(centrality, glam_args)
    (centrality, ) = kernel_7034953aa34f4a9486a3baea8f82c18d(bc_update, nS0, centrality, _centrality_6110, finch_size(bc_update, 0), finch_size(bc_update, 1))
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
