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
# arguments: S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_nnz_count#30705 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, #unvisited_nnz_count#30705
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
    Finch.@finch_kernel function kernel_eee169715289438abaec219c316afddf_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v17,v18)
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

function kernel_eee169715289438abaec219c316afddf(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v17, v18)
    glam_s_v7 = Finch.Scalar{0, Int64}(glam_scalar_value(v7))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_results = kernel_eee169715289438abaec219c316afddf_scalars(v0, v1, v2, v3, v4, v5, v6, glam_s_v7, v8, v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, v17, v18)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    return map(x -> x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v7 ? v7 : x, glam_results)
end

# block kernel 1
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #frontier#30661 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30672 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_T#30672_staged#30971 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: #G_T#30672, #frontier#30661, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v5 = Finch.Scalar{0, Int64}(0)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Scalar{0, Int64}(0)
        v8 = Finch.Scalar{false, Bool}(false)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v14 = 1
        v15 = 1
        v35 = 1
        v36 = 1
    Finch.@finch_kernel function kernel_145d5e5bbeaf4b14a640eb8e48208c25_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v35,v36)
        v13 .= false
        for v37 = 1:v14
            for v38 = 1:v15
                let v39 = v0[v38,v37]
                    if !isequal(v39,false)
                        v13[v37,v38] <<Finch.initwrite(false)>>= v39
                    end
                end
            end
        end
        v12 .= false
        for v40 = 1:v35
            for v41 = 1:v36
                let v42 = v13[v41,v40]
                    if !isequal(v42,false)
                        v12[v41,v40] <<Finch.initwrite(false)>>= v42
                    end
                end
            end
        end
        return v12,v1,v0,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11
    end
end)

function kernel_145d5e5bbeaf4b14a640eb8e48208c25(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v35, v36)
    glam_s_v5 = Finch.Scalar{0, Int64}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{0, Int64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{false, Bool}(glam_scalar_value(v8))
    glam_results = kernel_145d5e5bbeaf4b14a640eb8e48208c25_scalars(v0, v1, v2, v3, v4, glam_s_v5, v6, glam_s_v7, glam_s_v8, v9, v10, v11, v12, v13, v14, v15, v35, v36)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    return map(x -> x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v5 ? v5 : x, glam_results)
end

# block kernel 2
# arguments: ##G_T#30672_stored#30680 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#30672 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30677 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30661 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30685 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_in_dense#30688 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30672_stored#30680, #G_T#30672, #G_stored#30677, #frontier#30661, #frontier_alt#30685, #frontier_in_dense#30688, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_4570a7cf7cf3438fb9722d1b5bb1ae8d_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v16[] := false
        return v0,v1,v2,v3,v4,v16,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

function kernel_4570a7cf7cf3438fb9722d1b5bb1ae8d(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{false, Bool}(glam_scalar_value(v12))
    glam_s_v16 = Finch.Scalar{false, Bool}(glam_scalar_value(v16))
    glam_results = kernel_4570a7cf7cf3438fb9722d1b5bb1ae8d_scalars(glam_s_v0, v1, glam_s_v2, v3, v4, v5, v6, v7, v8, glam_s_v9, v10, glam_s_v11, glam_s_v12, v13, v14, v15, glam_s_v16)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v16, glam_s_v16)
    return map(x -> x === glam_s_v16 ? v16 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v9 ? v9 : x === glam_s_v2 ? v2 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 3
# arguments: ##G_T#30672_stored#30680 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#30672 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30677 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30661 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30685 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_in_dense#30688 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#30701 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_dense#30704 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30672_stored#30680, #G_T#30672, #G_stored#30677, #frontier#30661, #frontier_alt#30685, #frontier_in_dense#30688, #unvisited_alt#30701, #unvisited_in_dense#30704, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_550ee04d0cf24906941bf4aa1f414778_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v18[] := true
        return v0,v1,v2,v3,v4,v5,v6,v18,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17
    end
end)

function kernel_550ee04d0cf24906941bf4aa1f414778(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{false, Bool}(glam_scalar_value(v14))
    glam_s_v18 = Finch.Scalar{false, Bool}(glam_scalar_value(v18))
    glam_results = kernel_550ee04d0cf24906941bf4aa1f414778_scalars(glam_s_v0, v1, glam_s_v2, v3, v4, glam_s_v5, v6, v7, v8, v9, v10, glam_s_v11, v12, glam_s_v13, glam_s_v14, v15, v16, v17, glam_s_v18)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v18, glam_s_v18)
    return map(x -> x === glam_s_v18 ? v18 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v11 ? v11 : x === glam_s_v5 ? v5 : x === glam_s_v2 ? v2 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 4
# arguments: ##G_T#30672_stored#30680 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30661_alt#30749 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30672 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30677 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30661 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30685 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_in_dense#30688 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#30701 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30704 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30661_in_dense#30752 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30672_stored#30680, ##frontier#30661_alt#30749, ##frontier#30661_in_dense#30752, #G_T#30672, #G_stored#30677, #frontier#30661, #frontier_alt#30685, #frontier_in_dense#30688, #unvisited_alt#30701, #unvisited_in_dense#30704, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_da3d2f1e8dc54c30aa2a865a2bf7d083_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v20[] := false
        return v0,v1,v20,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19
    end
end)

function kernel_da3d2f1e8dc54c30aa2a865a2bf7d083(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v8 = Finch.Scalar{false, Bool}(glam_scalar_value(v8))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_s_v15 = Finch.Scalar{0, Int64}(glam_scalar_value(v15))
    glam_s_v16 = Finch.Scalar{false, Bool}(glam_scalar_value(v16))
    glam_s_v20 = Finch.Scalar{false, Bool}(glam_scalar_value(v20))
    glam_results = kernel_da3d2f1e8dc54c30aa2a865a2bf7d083_scalars(glam_s_v0, v1, v2, glam_s_v3, v4, v5, glam_s_v6, v7, glam_s_v8, v9, v10, v11, v12, glam_s_v13, v14, glam_s_v15, glam_s_v16, v17, v18, v19, glam_s_v20)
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

# block kernel 5
# arguments: d :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#30672_stored#30680 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30777 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30807 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30837 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30868 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30661_alt#30749 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30672 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30677 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30761 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30791 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30821 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30852 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30661 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30685 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_in_dense#30688 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#30701 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30704 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#30672_stored#30680, ##G_T#30672_stored#30777, ##G_T#30672_stored#30807, ##G_T#30672_stored#30837, ##G_T#30672_stored#30868, ##frontier#30661_alt#30749, #G_T#30672, #G_stored#30677, #G_stored#30761, #G_stored#30791, #G_stored#30821, #G_stored#30852, #frontier#30661, #frontier_alt#30685, #frontier_in_dense#30688, #unvisited_alt#30701, #unvisited_in_dense#30704, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_8d8017c18cdb445987df528e56d75479_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26)
        v0[] += 1
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v0,v22,v23,v24,v25,v26
    end
end)

function kernel_8d8017c18cdb445987df528e56d75479(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26)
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
    glam_results = kernel_8d8017c18cdb445987df528e56d75479_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, glam_s_v15, v16, glam_s_v17, v18, v19, v20, v21, v22, glam_s_v23, v24, v25, v26)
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

# block kernel 6
# arguments: d :: FiberTensorFType(ElementLevelFType(fv=0)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), #frontier_alt#30685 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#30672_stored#30680 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30777 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30807 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30837 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30868 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30661_alt#30749 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30672 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30677 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30761 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30791 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30821 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30852 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30661 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30701 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30704 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #init_arg#30668 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#30672_stored#30680, ##G_T#30672_stored#30777, ##G_T#30672_stored#30807, ##G_T#30672_stored#30837, ##G_T#30672_stored#30868, ##frontier#30661_alt#30749, #G_T#30672, #G_stored#30677, #G_stored#30761, #G_stored#30791, #G_stored#30821, #G_stored#30852, #frontier#30661, #frontier_alt#30685, #unvisited_alt#30701, #unvisited_in_dense#30704, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_f6cbb92e2d4e489fa848d18a5ddde261_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v30,v31)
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

function kernel_f6cbb92e2d4e489fa848d18a5ddde261(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v30, v31)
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
    glam_results = kernel_f6cbb92e2d4e489fa848d18a5ddde261_scalars(glam_s_v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, v16, glam_s_v17, v18, v19, v20, v21, glam_s_v22, v23, v24, v25, glam_s_v26, v30, v31)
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

# block kernel 7
# arguments: #unvisited_stored#30709 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#30710 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#30707 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#30708 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#30672_stored#30680 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30777 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30807 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30837 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30868 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30661_alt#30749 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30672 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30677 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30761 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30791 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30821 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30852 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30661 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30685 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30701 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_est#30711 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_use_dense#30706 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30672_stored#30680, ##G_T#30672_stored#30777, ##G_T#30672_stored#30807, ##G_T#30672_stored#30837, ##G_T#30672_stored#30868, ##frontier#30661_alt#30749, #G_T#30672, #G_stored#30677, #G_stored#30761, #G_stored#30791, #G_stored#30821, #G_stored#30852, #frontier#30661, #frontier_alt#30685, #unvisited_alt#30701, #unvisited_use_dense#30706, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_ecac311955724d0697487a02ddc60aad_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30)
        v29[] := min((v0[] * v1[]),(v2[] * v3[]))
        v30[] := (v29[] > (0.04 * (v2[] * v3[])))
        return v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v30,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28
    end
end)

function kernel_ecac311955724d0697487a02ddc60aad(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v29, v30)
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
    glam_results = kernel_ecac311955724d0697487a02ddc60aad_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, v9, v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, v16, v17, v18, v19, v20, v21, v22, glam_s_v23, v24, glam_s_v25, v26, v27, v28, glam_s_v29, glam_s_v30)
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

# block kernel 8
# arguments: paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30685 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#30672_stored#30680 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30777 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30807 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30837 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30868 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30661_alt#30749 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30672 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30677 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30761 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30791 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30821 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30852 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30661 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30701 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_nnz_count#30705 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_nnz_delta#31633 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#30672_stored#30680, ##G_T#30672_stored#30777, ##G_T#30672_stored#30807, ##G_T#30672_stored#30837, ##G_T#30672_stored#30868, ##frontier#30661_alt#30749, #G_T#30672, #G_stored#30677, #G_stored#30761, #G_stored#30791, #G_stored#30821, #G_stored#30852, #frontier#30661, #frontier_alt#30685, #unvisited_alt#30701, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, #unvisited_nnz_count#30705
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
    Finch.@finch_kernel function kernel_fd9127565bc64265ab9f8784eb21968f_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28)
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

function kernel_fd9127565bc64265ab9f8784eb21968f(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28)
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
    glam_results = kernel_fd9127565bc64265ab9f8784eb21968f_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, v16, v17, v18, v19, v20, glam_s_v21, v22, glam_s_v23, v24, glam_s_v25, glam_s_v26, v27, v28)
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

# block kernel 9
# arguments: #unvisited_stored#30712 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#30713 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#30714 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#30715 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#30672_stored#30680 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30777 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30807 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30837 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30868 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30661_alt#30749 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30672 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30677 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30761 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30791 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30821 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30852 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30661 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30685 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30701 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#30706 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_to_sparse#30716 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30672_stored#30680, ##G_T#30672_stored#30777, ##G_T#30672_stored#30807, ##G_T#30672_stored#30837, ##G_T#30672_stored#30868, ##frontier#30661_alt#30749, #G_T#30672, #G_stored#30677, #G_stored#30761, #G_stored#30791, #G_stored#30821, #G_stored#30852, #frontier#30661, #frontier_alt#30685, #unvisited_alt#30701, #unvisited_to_sparse#30716, #unvisited_use_dense#30706, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_905dce36a30b484f908d62d156738f3f_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30)
        v29[] := ((v0[] * v1[]) > (0.04 * (v2[] * v3[])))
        v30 .= false
        v30[] <<Finch.initwrite(false)>>= !(v29[])
        return v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v30,v29,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28
    end
end)

function kernel_905dce36a30b484f908d62d156738f3f(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v29, v30)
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
    glam_results = kernel_905dce36a30b484f908d62d156738f3f_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, v9, v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, v16, v17, v18, v19, v20, v21, v22, glam_s_v23, v24, glam_s_v25, v26, v27, v28, glam_s_v29, glam_s_v30)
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

# block kernel 10
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#30672_stored#30680 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30777 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30807 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30837 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30868 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30661_alt#30749 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30672 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30677 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30761 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30791 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30821 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30852 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30661 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30685 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#30706 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30701 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#30672_stored#30680, ##G_T#30672_stored#30777, ##G_T#30672_stored#30807, ##G_T#30672_stored#30837, ##G_T#30672_stored#30868, ##frontier#30661_alt#30749, #G_T#30672, #G_stored#30677, #G_stored#30761, #G_stored#30791, #G_stored#30821, #G_stored#30852, #frontier#30661, #frontier_alt#30685, #unvisited_alt#30701, #unvisited_use_dense#30706, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_eb04776c34d343519e805cc74c418d52_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27)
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

function kernel_eb04776c34d343519e805cc74c418d52(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27)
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
    glam_results = kernel_eb04776c34d343519e805cc74c418d52_scalars(v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, glam_s_v15, v16, v17, v18, v19, glam_s_v20, v21, glam_s_v22, v23, v24, v25, v26, v27)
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

# block kernel 11
# arguments: paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30685 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#30672_stored#30680 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30777 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30807 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30837 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30868 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30661_alt#30749 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30672 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30677 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30761 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30791 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30821 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30852 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30661 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#30706 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30701 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#30672_stored#30680, ##G_T#30672_stored#30777, ##G_T#30672_stored#30807, ##G_T#30672_stored#30837, ##G_T#30672_stored#30868, ##frontier#30661_alt#30749, #G_T#30672, #G_stored#30677, #G_stored#30761, #G_stored#30791, #G_stored#30821, #G_stored#30852, #frontier#30661, #frontier_alt#30685, #unvisited_alt#30701, #unvisited_use_dense#30706, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_86c64e8862b24904b947da27b52a75cd_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27)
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

function kernel_86c64e8862b24904b947da27b52a75cd(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27)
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
    glam_results = kernel_86c64e8862b24904b947da27b52a75cd_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, glam_s_v16, v17, v18, v19, v20, glam_s_v21, v22, glam_s_v23, v24, v25, v26, v27)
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

# block kernel 12
# arguments: ##unvisited_alt#30701_stored#30719 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##unvisited_alt#30701_stored#30720 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#30717 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#30718 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#30672_stored#30680 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30777 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30807 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30837 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30868 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30661_alt#30749 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30672 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30677 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30761 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30791 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30821 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30852 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30661 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30685 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30701 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_est#30721 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_use_dense#30706 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30672_stored#30680, ##G_T#30672_stored#30777, ##G_T#30672_stored#30807, ##G_T#30672_stored#30837, ##G_T#30672_stored#30868, ##frontier#30661_alt#30749, #G_T#30672, #G_stored#30677, #G_stored#30761, #G_stored#30791, #G_stored#30821, #G_stored#30852, #frontier#30661, #frontier_alt#30685, #unvisited_alt#30701, #unvisited_use_dense#30706, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_ecac311955724d0697487a02ddc60aad

# block kernel 13
# arguments: paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30685 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30701 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#30672_stored#30680 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30777 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30807 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30837 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30868 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30661_alt#30749 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30672 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30677 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30761 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30791 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30821 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30852 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30661 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #unvisited_nnz_count#30705 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#30672_stored#30680, ##G_T#30672_stored#30777, ##G_T#30672_stored#30807, ##G_T#30672_stored#30837, ##G_T#30672_stored#30868, ##frontier#30661_alt#30749, #G_T#30672, #G_stored#30677, #G_stored#30761, #G_stored#30791, #G_stored#30821, #G_stored#30852, #frontier#30661, #frontier_alt#30685, #unvisited_alt#30701, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, #unvisited_nnz_count#30705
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
    Finch.@finch_kernel function kernel_7e6a48c966d5445586d1e9e190163247_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27)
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

function kernel_7e6a48c966d5445586d1e9e190163247(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27)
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
    glam_results = kernel_7e6a48c966d5445586d1e9e190163247_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, v16, v17, v18, v19, glam_s_v20, v21, glam_s_v22, v23, v24, glam_s_v25, v26, v27)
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

# block kernel 14
# arguments: #unvisited_stored#30722 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#30723 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#30724 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#30725 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#30672_stored#30680 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30777 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30807 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30837 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30868 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30661_alt#30749 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30672 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30677 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30761 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30791 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30821 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30852 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30661 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30685 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30701 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#30706 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_to_sparse#30726 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30672_stored#30680, ##G_T#30672_stored#30777, ##G_T#30672_stored#30807, ##G_T#30672_stored#30837, ##G_T#30672_stored#30868, ##frontier#30661_alt#30749, #G_T#30672, #G_stored#30677, #G_stored#30761, #G_stored#30791, #G_stored#30821, #G_stored#30852, #frontier#30661, #frontier_alt#30685, #unvisited_alt#30701, #unvisited_to_sparse#30726, #unvisited_use_dense#30706, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_905dce36a30b484f908d62d156738f3f

# block kernel 15
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#30672_stored#30680 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30777 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30807 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30837 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30868 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30661_alt#30749 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30672 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30677 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30761 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30791 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30821 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30852 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30661 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30685 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#30706 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30701 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#30672_stored#30680, ##G_T#30672_stored#30777, ##G_T#30672_stored#30807, ##G_T#30672_stored#30837, ##G_T#30672_stored#30868, ##frontier#30661_alt#30749, #G_T#30672, #G_stored#30677, #G_stored#30761, #G_stored#30791, #G_stored#30821, #G_stored#30852, #frontier#30661, #frontier_alt#30685, #unvisited_alt#30701, #unvisited_use_dense#30706, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_eb04776c34d343519e805cc74c418d52

# block kernel 16
# arguments: paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30685 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30701 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#30672_stored#30680 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30777 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30807 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30837 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30868 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30661_alt#30749 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30672 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30677 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30761 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30791 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30821 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30852 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30661 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#30706 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#30672_stored#30680, ##G_T#30672_stored#30777, ##G_T#30672_stored#30807, ##G_T#30672_stored#30837, ##G_T#30672_stored#30868, ##frontier#30661_alt#30749, #G_T#30672, #G_stored#30677, #G_stored#30761, #G_stored#30791, #G_stored#30821, #G_stored#30852, #frontier#30661, #frontier_alt#30685, #unvisited_alt#30701, #unvisited_use_dense#30706, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_219baa6572584084b85f8fd14b167cb4_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27)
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

function kernel_219baa6572584084b85f8fd14b167cb4(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27)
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
    glam_results = kernel_219baa6572584084b85f8fd14b167cb4_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, glam_s_v16, v17, v18, v19, v20, glam_s_v21, v22, glam_s_v23, v24, v25, v26, v27)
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

# block kernel 17
# arguments: #unvisited_use_dense#30706 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#30672_stored#30680 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30777 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30807 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30837 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30868 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30661_alt#30749 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30672 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30677 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30761 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30791 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30821 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30852 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30661 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30685 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30701 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_dense#30704 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30672_stored#30680, ##G_T#30672_stored#30777, ##G_T#30672_stored#30807, ##G_T#30672_stored#30837, ##G_T#30672_stored#30868, ##frontier#30661_alt#30749, #G_T#30672, #G_stored#30677, #G_stored#30761, #G_stored#30791, #G_stored#30821, #G_stored#30852, #frontier#30661, #frontier_alt#30685, #unvisited_alt#30701, #unvisited_in_dense#30704, #unvisited_use_dense#30706, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_4cbae305c12f4f268a8f1969a850f834_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26)
        v26 .= false
        v26[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v26,v0,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25
    end
end)

function kernel_4cbae305c12f4f268a8f1969a850f834(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26)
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
    glam_results = kernel_4cbae305c12f4f268a8f1969a850f834_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, v15, v16, v17, v18, v19, glam_s_v20, v21, glam_s_v22, v23, v24, v25, glam_s_v26)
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

# block kernel 18
# arguments: #frontier_stored#30673 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#30674 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_stored#30675 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_size#30676 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#30677 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#30678 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_size#30679 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#30672_stored#30680 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_size#30681 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#30672_stored#30777 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30807 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30837 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30868 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30661_alt#30749 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30672 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30761 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30791 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30821 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30852 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30661 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30685 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30701 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30704 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #push_pull_cost#30682 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#30683 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#30684 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30672_stored#30680, ##G_T#30672_stored#30777, ##G_T#30672_stored#30807, ##G_T#30672_stored#30837, ##G_T#30672_stored#30868, ##frontier#30661_alt#30749, #G_T#30672, #G_stored#30677, #G_stored#30761, #G_stored#30791, #G_stored#30821, #G_stored#30852, #frontier#30661, #frontier_alt#30685, #push_pull_condition#30684, #unvisited_alt#30701, #unvisited_in_dense#30704, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_9a350cd656e94599a269e90ea3eb4c08_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35)
        v33[] := ((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)) * max(min(v4[],v5[]),1))
        v34[] := ((max(min(v0[],v1[]),1) * max(min(v6[],v5[]),1)) * max(min(min(v2[],v7[]),(v8[] / max(max(v2[],v7[]),1))),1))
        v35[] := (v33[] <= v34[])
        return v7,v9,v10,v11,v12,v13,v14,v4,v15,v16,v17,v18,v19,v20,v35,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32
    end
end)

function kernel_9a350cd656e94599a269e90ea3eb4c08(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v29, v30, v31, v32, v33, v34, v35)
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
    glam_results = kernel_9a350cd656e94599a269e90ea3eb4c08_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, glam_s_v15, glam_s_v16, glam_s_v17, glam_s_v18, v19, v20, v21, glam_s_v22, v23, v24, v25, v26, glam_s_v27, v28, glam_s_v29, v30, v31, v32, glam_s_v33, glam_s_v34, glam_s_v35)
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

# block kernel 19
# arguments: ##frontier_alt#30685_size#30757 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_stored#30758 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#30685_size#30759 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_size#30760 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#30761 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#30762 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#30661_alt#30749_size#30755 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#30661_alt#30749_size#30756 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#30672_stored#30680 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30777 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30807 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30837 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30868 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30661_alt#30749 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30672 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30677 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30791 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30821 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30852 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30661 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30685 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30701 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30704 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30661_est#30763 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30661_use_dense#30754 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30672_stored#30680, ##G_T#30672_stored#30777, ##G_T#30672_stored#30807, ##G_T#30672_stored#30837, ##G_T#30672_stored#30868, ##frontier#30661_alt#30749, ##frontier#30661_use_dense#30754, #G_T#30672, #G_stored#30677, #G_stored#30761, #G_stored#30791, #G_stored#30821, #G_stored#30852, #frontier#30661, #frontier_alt#30685, #unvisited_alt#30701, #unvisited_in_dense#30704, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_d255692751714744a349ead5e43ed6c3_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34)
        v33[] := min(((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)) * max(min(v4[],v5[]),1)),(v6[] * v7[]))
        v34[] := (v33[] > (0.04 * (v6[] * v7[])))
        return v8,v9,v10,v11,v12,v13,v34,v14,v15,v4,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32
    end
end)

function kernel_d255692751714744a349ead5e43ed6c3(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v29, v30, v31, v32, v33, v34)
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
    glam_results = kernel_d255692751714744a349ead5e43ed6c3_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, glam_s_v15, glam_s_v16, glam_s_v17, glam_s_v18, v19, v20, v21, glam_s_v22, v23, v24, v25, v26, glam_s_v27, v28, glam_s_v29, v30, v31, v32, glam_s_v33, glam_s_v34)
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

# block kernel 20
# arguments: #frontier_alt#30685 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#30672_stored#30680 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30777 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30807 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30837 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30868 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#30672 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30677 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30761 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30791 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30821 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30852 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30661 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30701 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30704 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30661_alt#30749 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ###frontier#30661_alt#30749_nnz_count#30753 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#30672_stored#30680, ##G_T#30672_stored#30777, ##G_T#30672_stored#30807, ##G_T#30672_stored#30837, ##G_T#30672_stored#30868, ##frontier#30661_alt#30749, #G_T#30672, #G_stored#30677, #G_stored#30761, #G_stored#30791, #G_stored#30821, #G_stored#30852, #frontier#30661, #frontier_alt#30685, #unvisited_alt#30701, #unvisited_in_dense#30704, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ###frontier#30661_alt#30749_nnz_count#30753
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
    Finch.@finch_kernel function kernel_efddc7dd82b042d49c72dae770fd599a_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v30)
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

function kernel_efddc7dd82b042d49c72dae770fd599a(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v30)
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
    glam_results = kernel_efddc7dd82b042d49c72dae770fd599a_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, v15, glam_s_v16, v17, v18, v19, glam_s_v20, v21, glam_s_v22, v23, v24, v25, glam_s_v26, v27, v28, v30)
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

# block kernel 21
# arguments: ###frontier#30661_alt#30749_stored#30764 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#30661_alt#30749_stored#30765 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#30661_alt#30749_size#30766 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#30661_alt#30749_size#30767 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#30672_stored#30680 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30777 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30807 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30837 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30868 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30661_alt#30749 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30672 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30677 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30761 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30791 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30821 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30852 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30661 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30685 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30701 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30704 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30661_use_dense#30754 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#30661_to_sparse#30768 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30672_stored#30680, ##G_T#30672_stored#30777, ##G_T#30672_stored#30807, ##G_T#30672_stored#30837, ##G_T#30672_stored#30868, ##frontier#30661_alt#30749, ##frontier#30661_to_sparse#30768, ##frontier#30661_use_dense#30754, #G_T#30672, #G_stored#30677, #G_stored#30761, #G_stored#30791, #G_stored#30821, #G_stored#30852, #frontier#30661, #frontier_alt#30685, #unvisited_alt#30701, #unvisited_in_dense#30704, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_51c1f070f6844d34be39cf101d068361_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31)
        v30[] := ((v0[] * v1[]) > (0.04 * (v2[] * v3[])))
        v31 .= false
        v31[] <<Finch.initwrite(false)>>= !(v30[])
        return v4,v5,v6,v7,v8,v9,v31,v30,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29
    end
end)

function kernel_51c1f070f6844d34be39cf101d068361(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v29, v30, v31)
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
    glam_results = kernel_51c1f070f6844d34be39cf101d068361_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, v9, v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, v16, v17, v18, glam_s_v19, v20, v21, v22, v23, glam_s_v24, v25, glam_s_v26, v27, v28, v29, glam_s_v30, glam_s_v31)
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

# block kernel 22
# arguments: ##frontier#30661_alt#30749 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#30672_stored#30680 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30777 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30807 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30837 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30868 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30661_use_dense#30754 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#30672 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30677 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30761 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30791 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30821 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30852 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#30685 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30701 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30704 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#30661 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#30672_stored#30680, ##G_T#30672_stored#30777, ##G_T#30672_stored#30807, ##G_T#30672_stored#30837, ##G_T#30672_stored#30868, ##frontier#30661_alt#30749, ##frontier#30661_use_dense#30754, #G_T#30672, #G_stored#30677, #G_stored#30761, #G_stored#30791, #G_stored#30821, #G_stored#30852, #frontier#30661, #frontier_alt#30685, #unvisited_alt#30701, #unvisited_in_dense#30704, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_e8cf92b1851c44d5a3217fb92bb5f60a_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28)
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

function kernel_e8cf92b1851c44d5a3217fb92bb5f60a(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28)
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
    glam_results = kernel_e8cf92b1851c44d5a3217fb92bb5f60a_scalars(v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, glam_s_v15, v16, v17, v18, v19, glam_s_v20, v21, glam_s_v22, v23, v24, v25, v26, v27, v28)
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

# block kernel 23
# arguments: #frontier_alt#30685 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#30672_stored#30680 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30777 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30807 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30837 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30868 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30661_alt#30749 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30661_use_dense#30754 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#30672 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30677 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30761 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30791 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30821 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30852 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_alt#30701 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30704 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#30661 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#30672_stored#30680, ##G_T#30672_stored#30777, ##G_T#30672_stored#30807, ##G_T#30672_stored#30837, ##G_T#30672_stored#30868, ##frontier#30661_alt#30749, ##frontier#30661_use_dense#30754, #G_T#30672, #G_stored#30677, #G_stored#30761, #G_stored#30791, #G_stored#30821, #G_stored#30852, #frontier#30661, #frontier_alt#30685, #unvisited_alt#30701, #unvisited_in_dense#30704, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_2d382b5a866040ebb2c9032714815fa0_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v30)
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

function kernel_2d382b5a866040ebb2c9032714815fa0(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v30)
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
    glam_results = kernel_2d382b5a866040ebb2c9032714815fa0_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, v16, glam_s_v17, v18, v19, v20, glam_s_v21, v22, glam_s_v23, v24, v25, v26, v27, v28, v30)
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

# block kernel 24
# arguments: ##frontier#30661_use_dense#30754 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#30672_stored#30680 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30777 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30807 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30837 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30868 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30661_alt#30749 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30672 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30677 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30761 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30791 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30821 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30852 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30661 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30685 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30701 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30704 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30661_in_dense#30752 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30672_stored#30680, ##G_T#30672_stored#30777, ##G_T#30672_stored#30807, ##G_T#30672_stored#30837, ##G_T#30672_stored#30868, ##frontier#30661_alt#30749, ##frontier#30661_in_dense#30752, #G_T#30672, #G_stored#30677, #G_stored#30761, #G_stored#30791, #G_stored#30821, #G_stored#30852, #frontier#30661, #frontier_alt#30685, #unvisited_alt#30701, #unvisited_in_dense#30704, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_02a713d8b44540cca80482f33a4d941d_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27)
        v27 .= false
        v27[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v5,v6,v27,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26
    end
end)

function kernel_02a713d8b44540cca80482f33a4d941d(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27)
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
    glam_results = kernel_02a713d8b44540cca80482f33a4d941d_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, v15, glam_s_v16, v17, v18, v19, v20, glam_s_v21, v22, glam_s_v23, v24, v25, v26, glam_s_v27)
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

# block kernel 25
# arguments: ##frontier_alt#30685_size#30772 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_stored#30773 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_size#30774 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_stored#30775 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#30685_size#30776 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#30672_stored#30777 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#30661_alt#30749_size#30770 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#30661_alt#30749_size#30771 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#30672_stored#30680 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30807 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30837 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30868 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30661_alt#30749 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30672 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30677 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30761 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30791 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30821 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30852 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30661 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30685 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30701 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30704 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30661_est#30778 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30661_use_dense#30769 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30672_stored#30680, ##G_T#30672_stored#30777, ##G_T#30672_stored#30807, ##G_T#30672_stored#30837, ##G_T#30672_stored#30868, ##frontier#30661_alt#30749, ##frontier#30661_use_dense#30769, #G_T#30672, #G_stored#30677, #G_stored#30761, #G_stored#30791, #G_stored#30821, #G_stored#30852, #frontier#30661, #frontier_alt#30685, #unvisited_alt#30701, #unvisited_in_dense#30704, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_0b54b9a8f2f6418d8b5a4f25206ce2ed_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34)
        v33[] := min(((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)) * max(min(min(v4[],v5[]),(v4[] / max(max(v4[],v5[]),1))),1)),(v6[] * v7[]))
        v34[] := (v33[] > (0.04 * (v6[] * v7[])))
        return v8,v5,v9,v10,v11,v12,v34,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32
    end
end)

function kernel_0b54b9a8f2f6418d8b5a4f25206ce2ed(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v29, v30, v31, v32, v33, v34)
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
    glam_results = kernel_0b54b9a8f2f6418d8b5a4f25206ce2ed_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, v12, v13, glam_s_v14, glam_s_v15, glam_s_v16, glam_s_v17, glam_s_v18, v19, v20, v21, glam_s_v22, v23, v24, v25, v26, glam_s_v27, v28, glam_s_v29, v30, v31, v32, glam_s_v33, glam_s_v34)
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

# block kernel 26
# arguments: #frontier_alt#30685 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30672 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#30672_stored#30680 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30777 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30807 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30837 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30868 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30677 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30761 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30791 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30821 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30852 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30661 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30701 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30704 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30661_alt#30749 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ###frontier#30661_alt#30749_nnz_count#30753 :: FiberTensorFType(ElementLevelFType(fv=0)), #short_circuit#33119 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64)
# produces: ##G_T#30672_stored#30680, ##G_T#30672_stored#30777, ##G_T#30672_stored#30807, ##G_T#30672_stored#30837, ##G_T#30672_stored#30868, ##frontier#30661_alt#30749, #G_T#30672, #G_stored#30677, #G_stored#30761, #G_stored#30791, #G_stored#30821, #G_stored#30852, #frontier#30661, #frontier_alt#30685, #unvisited_alt#30701, #unvisited_in_dense#30704, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ###frontier#30661_alt#30749_nnz_count#30753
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
    Finch.@finch_kernel function kernel_6089a90f0f694b3c9b6c0477e1e03bc2_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30)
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

function kernel_6089a90f0f694b3c9b6c0477e1e03bc2(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v29, v30)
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
    glam_results = kernel_6089a90f0f694b3c9b6c0477e1e03bc2_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, glam_s_v15, v16, v17, v18, v19, glam_s_v20, v21, glam_s_v22, v23, v24, v25, glam_s_v26, v27, v28, v29, v30)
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

# block kernel 27
# arguments: ###frontier#30661_alt#30749_stored#30779 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#30661_alt#30749_stored#30780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#30661_alt#30749_size#30781 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#30661_alt#30749_size#30782 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#30672_stored#30680 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30777 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30807 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30837 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30868 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30661_alt#30749 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30672 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30677 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30761 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30791 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30821 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30852 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30661 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30685 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30701 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30704 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30661_use_dense#30769 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#30661_to_sparse#30783 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30672_stored#30680, ##G_T#30672_stored#30777, ##G_T#30672_stored#30807, ##G_T#30672_stored#30837, ##G_T#30672_stored#30868, ##frontier#30661_alt#30749, ##frontier#30661_to_sparse#30783, ##frontier#30661_use_dense#30769, #G_T#30672, #G_stored#30677, #G_stored#30761, #G_stored#30791, #G_stored#30821, #G_stored#30852, #frontier#30661, #frontier_alt#30685, #unvisited_alt#30701, #unvisited_in_dense#30704, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_51c1f070f6844d34be39cf101d068361

# block kernel 28
# arguments: ##frontier#30661_alt#30749 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#30672_stored#30680 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30777 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30807 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30837 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30868 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30661_use_dense#30769 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#30672 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30677 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30761 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30791 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30821 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30852 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#30685 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30701 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30704 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#30661 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#30672_stored#30680, ##G_T#30672_stored#30777, ##G_T#30672_stored#30807, ##G_T#30672_stored#30837, ##G_T#30672_stored#30868, ##frontier#30661_alt#30749, ##frontier#30661_use_dense#30769, #G_T#30672, #G_stored#30677, #G_stored#30761, #G_stored#30791, #G_stored#30821, #G_stored#30852, #frontier#30661, #frontier_alt#30685, #unvisited_alt#30701, #unvisited_in_dense#30704, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_e8cf92b1851c44d5a3217fb92bb5f60a

# block kernel 29
# arguments: #frontier_alt#30685 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30672 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#30672_stored#30680 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30777 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30807 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30837 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30868 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30661_alt#30749 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30661_use_dense#30769 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#30677 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30761 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30791 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30821 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30852 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_alt#30701 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30704 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#30661 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #short_circuit#33206 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64)
# produces: ##G_T#30672_stored#30680, ##G_T#30672_stored#30777, ##G_T#30672_stored#30807, ##G_T#30672_stored#30837, ##G_T#30672_stored#30868, ##frontier#30661_alt#30749, ##frontier#30661_use_dense#30769, #G_T#30672, #G_stored#30677, #G_stored#30761, #G_stored#30791, #G_stored#30821, #G_stored#30852, #frontier#30661, #frontier_alt#30685, #unvisited_alt#30701, #unvisited_in_dense#30704, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_4f02468112ea4284a19ac21141a7df95_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30)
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

function kernel_4f02468112ea4284a19ac21141a7df95(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v29, v30)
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
    glam_results = kernel_4f02468112ea4284a19ac21141a7df95_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, glam_s_v16, v17, v18, v19, v20, glam_s_v21, v22, glam_s_v23, v24, v25, v26, v27, v28, v29, v30)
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

# block kernel 30
# arguments: ##frontier#30661_use_dense#30769 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#30672_stored#30680 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30777 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30807 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30837 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30868 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30661_alt#30749 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30672 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30677 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30761 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30791 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30821 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30852 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30661 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30685 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30701 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30704 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30661_in_dense#30752 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30672_stored#30680, ##G_T#30672_stored#30777, ##G_T#30672_stored#30807, ##G_T#30672_stored#30837, ##G_T#30672_stored#30868, ##frontier#30661_alt#30749, ##frontier#30661_in_dense#30752, #G_T#30672, #G_stored#30677, #G_stored#30761, #G_stored#30791, #G_stored#30821, #G_stored#30852, #frontier#30661, #frontier_alt#30685, #unvisited_alt#30701, #unvisited_in_dense#30704, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_02a713d8b44540cca80482f33a4d941d

# block kernel 31
# arguments: #frontier_stored#30673 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#30674 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_stored#30675 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_size#30676 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#30677 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#30678 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_size#30679 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#30672_stored#30680 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_size#30681 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#30672_stored#30777 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30807 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30837 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30868 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30661_alt#30749 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30672 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30761 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30791 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30821 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30852 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30661 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30685 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30701 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30704 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #push_pull_cost#30682 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#30683 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#30684 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30672_stored#30680, ##G_T#30672_stored#30777, ##G_T#30672_stored#30807, ##G_T#30672_stored#30837, ##G_T#30672_stored#30868, ##frontier#30661_alt#30749, #G_T#30672, #G_stored#30677, #G_stored#30761, #G_stored#30791, #G_stored#30821, #G_stored#30852, #frontier#30661, #frontier_alt#30685, #push_pull_condition#30684, #unvisited_alt#30701, #unvisited_in_dense#30704, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_9a350cd656e94599a269e90ea3eb4c08

# block kernel 32
# arguments: ##frontier_alt#30685_size#30787 :: FiberTensorFType(ElementLevelFType(fv=0)), ##unvisited_alt#30701_size#30788 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier_alt#30685_size#30789 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_size#30790 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#30791 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##unvisited_alt#30701_stored#30792 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#30661_alt#30749_size#30785 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#30661_alt#30749_size#30786 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#30672_stored#30680 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30777 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30807 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30837 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30868 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30661_alt#30749 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30672 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30677 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30761 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30821 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30852 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30661 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30685 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30701 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30704 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30661_est#30793 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30661_use_dense#30784 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30672_stored#30680, ##G_T#30672_stored#30777, ##G_T#30672_stored#30807, ##G_T#30672_stored#30837, ##G_T#30672_stored#30868, ##frontier#30661_alt#30749, ##frontier#30661_use_dense#30784, #G_T#30672, #G_stored#30677, #G_stored#30761, #G_stored#30791, #G_stored#30821, #G_stored#30852, #frontier#30661, #frontier_alt#30685, #unvisited_alt#30701, #unvisited_in_dense#30704, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_8a1cb9d6e87b4fb2a712ccb80de79414_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34)
        v33[] := min(((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)) * max(min(v4[],v5[]),1)),(v6[] * v7[]))
        v34[] := (v33[] > (0.04 * (v6[] * v7[])))
        return v8,v9,v10,v11,v12,v13,v34,v14,v15,v16,v4,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32
    end
end)

function kernel_8a1cb9d6e87b4fb2a712ccb80de79414(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v29, v30, v31, v32, v33, v34)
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
    glam_results = kernel_8a1cb9d6e87b4fb2a712ccb80de79414_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, glam_s_v15, glam_s_v16, glam_s_v17, glam_s_v18, v19, v20, v21, glam_s_v22, v23, v24, v25, v26, glam_s_v27, v28, glam_s_v29, v30, v31, v32, glam_s_v33, glam_s_v34)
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

# block kernel 33
# arguments: #frontier_alt#30685 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#30701 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#30672_stored#30680 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30777 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30807 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30837 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30868 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#30672 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30677 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30761 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30791 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30821 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30852 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30661 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_dense#30704 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30661_alt#30749 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ###frontier#30661_alt#30749_nnz_count#30753 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#30672_stored#30680, ##G_T#30672_stored#30777, ##G_T#30672_stored#30807, ##G_T#30672_stored#30837, ##G_T#30672_stored#30868, ##frontier#30661_alt#30749, #G_T#30672, #G_stored#30677, #G_stored#30761, #G_stored#30791, #G_stored#30821, #G_stored#30852, #frontier#30661, #frontier_alt#30685, #unvisited_alt#30701, #unvisited_in_dense#30704, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ###frontier#30661_alt#30749_nnz_count#30753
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
    Finch.@finch_kernel function kernel_f3e5b3af7e1c44db805b50871d56dd72_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v30)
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

function kernel_f3e5b3af7e1c44db805b50871d56dd72(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v30)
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
    glam_results = kernel_f3e5b3af7e1c44db805b50871d56dd72_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, glam_s_v15, v16, v17, v18, glam_s_v19, v20, glam_s_v21, v22, v23, v24, v25, glam_s_v26, v27, v28, v30)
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

# block kernel 34
# arguments: ###frontier#30661_alt#30749_stored#30794 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#30661_alt#30749_stored#30795 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#30661_alt#30749_size#30796 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#30661_alt#30749_size#30797 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#30672_stored#30680 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30777 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30807 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30837 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30868 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30661_alt#30749 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30672 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30677 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30761 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30791 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30821 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30852 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30661 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30685 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30701 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30704 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30661_use_dense#30784 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#30661_to_sparse#30798 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30672_stored#30680, ##G_T#30672_stored#30777, ##G_T#30672_stored#30807, ##G_T#30672_stored#30837, ##G_T#30672_stored#30868, ##frontier#30661_alt#30749, ##frontier#30661_to_sparse#30798, ##frontier#30661_use_dense#30784, #G_T#30672, #G_stored#30677, #G_stored#30761, #G_stored#30791, #G_stored#30821, #G_stored#30852, #frontier#30661, #frontier_alt#30685, #unvisited_alt#30701, #unvisited_in_dense#30704, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_51c1f070f6844d34be39cf101d068361

# block kernel 35
# arguments: ##frontier#30661_alt#30749 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#30672_stored#30680 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30777 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30807 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30837 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30868 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30661_use_dense#30784 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#30672 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30677 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30761 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30791 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30821 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30852 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#30685 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30701 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30704 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#30661 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#30672_stored#30680, ##G_T#30672_stored#30777, ##G_T#30672_stored#30807, ##G_T#30672_stored#30837, ##G_T#30672_stored#30868, ##frontier#30661_alt#30749, ##frontier#30661_use_dense#30784, #G_T#30672, #G_stored#30677, #G_stored#30761, #G_stored#30791, #G_stored#30821, #G_stored#30852, #frontier#30661, #frontier_alt#30685, #unvisited_alt#30701, #unvisited_in_dense#30704, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_e8cf92b1851c44d5a3217fb92bb5f60a

# block kernel 36
# arguments: #frontier_alt#30685 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#30701 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#30672_stored#30680 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30777 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30807 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30837 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30868 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30661_alt#30749 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30661_use_dense#30784 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#30672 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30677 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30761 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30791 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30821 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30852 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_in_dense#30704 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#30661 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#30672_stored#30680, ##G_T#30672_stored#30777, ##G_T#30672_stored#30807, ##G_T#30672_stored#30837, ##G_T#30672_stored#30868, ##frontier#30661_alt#30749, ##frontier#30661_use_dense#30784, #G_T#30672, #G_stored#30677, #G_stored#30761, #G_stored#30791, #G_stored#30821, #G_stored#30852, #frontier#30661, #frontier_alt#30685, #unvisited_alt#30701, #unvisited_in_dense#30704, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_8f7c142f5e45477190932c647c2449b3_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v30)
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

function kernel_8f7c142f5e45477190932c647c2449b3(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v30)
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
    glam_results = kernel_8f7c142f5e45477190932c647c2449b3_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, glam_s_v16, v17, v18, v19, glam_s_v20, v21, glam_s_v22, v23, v24, v25, v26, v27, v28, v30)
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

# block kernel 37
# arguments: ##frontier#30661_use_dense#30784 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#30672_stored#30680 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30777 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30807 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30837 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30868 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30661_alt#30749 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30672 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30677 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30761 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30791 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30821 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30852 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30661 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30685 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30701 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30704 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30661_in_dense#30752 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30672_stored#30680, ##G_T#30672_stored#30777, ##G_T#30672_stored#30807, ##G_T#30672_stored#30837, ##G_T#30672_stored#30868, ##frontier#30661_alt#30749, ##frontier#30661_in_dense#30752, #G_T#30672, #G_stored#30677, #G_stored#30761, #G_stored#30791, #G_stored#30821, #G_stored#30852, #frontier#30661, #frontier_alt#30685, #unvisited_alt#30701, #unvisited_in_dense#30704, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_02a713d8b44540cca80482f33a4d941d

# block kernel 38
# arguments: ##frontier_alt#30685_size#30802 :: FiberTensorFType(ElementLevelFType(fv=0)), ##unvisited_alt#30701_size#30803 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#30672_size#30804 :: FiberTensorFType(ElementLevelFType(fv=0)), ##unvisited_alt#30701_stored#30805 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#30685_size#30806 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#30672_stored#30807 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#30661_alt#30749_size#30800 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#30661_alt#30749_size#30801 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#30672_stored#30680 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30777 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30837 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30868 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30661_alt#30749 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30672 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30677 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30761 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30791 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30821 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30852 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30661 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30685 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30701 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30704 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30661_est#30808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30661_use_dense#30799 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30672_stored#30680, ##G_T#30672_stored#30777, ##G_T#30672_stored#30807, ##G_T#30672_stored#30837, ##G_T#30672_stored#30868, ##frontier#30661_alt#30749, ##frontier#30661_use_dense#30799, #G_T#30672, #G_stored#30677, #G_stored#30761, #G_stored#30791, #G_stored#30821, #G_stored#30852, #frontier#30661, #frontier_alt#30685, #unvisited_alt#30701, #unvisited_in_dense#30704, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_0babc4414eef4737a8d34134898b686d_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34)
        v33[] := min(((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)) * max(min(min(v4[],v5[]),(v4[] / max(max(v4[],v5[]),1))),1)),(v6[] * v7[]))
        v34[] := (v33[] > (0.04 * (v6[] * v7[])))
        return v8,v9,v5,v10,v11,v12,v34,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32
    end
end)

function kernel_0babc4414eef4737a8d34134898b686d(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v29, v30, v31, v32, v33, v34)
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
    glam_results = kernel_0babc4414eef4737a8d34134898b686d_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, v12, v13, glam_s_v14, glam_s_v15, glam_s_v16, glam_s_v17, glam_s_v18, v19, v20, v21, glam_s_v22, v23, v24, v25, v26, glam_s_v27, v28, glam_s_v29, v30, v31, v32, glam_s_v33, glam_s_v34)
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

# block kernel 39
# arguments: #frontier_alt#30685 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30672 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#30701 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#30672_stored#30680 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30777 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30807 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30837 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30868 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30677 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30761 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30791 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30821 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30852 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30661 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_dense#30704 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30661_alt#30749 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ###frontier#30661_alt#30749_nnz_count#30753 :: FiberTensorFType(ElementLevelFType(fv=0)), #short_circuit#34270 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64)
# produces: ##G_T#30672_stored#30680, ##G_T#30672_stored#30777, ##G_T#30672_stored#30807, ##G_T#30672_stored#30837, ##G_T#30672_stored#30868, ##frontier#30661_alt#30749, #G_T#30672, #G_stored#30677, #G_stored#30761, #G_stored#30791, #G_stored#30821, #G_stored#30852, #frontier#30661, #frontier_alt#30685, #unvisited_alt#30701, #unvisited_in_dense#30704, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ###frontier#30661_alt#30749_nnz_count#30753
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
    Finch.@finch_kernel function kernel_2200c5990447402a837290a185d4fff8_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30)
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

function kernel_2200c5990447402a837290a185d4fff8(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v29, v30)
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
    glam_results = kernel_2200c5990447402a837290a185d4fff8_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, glam_s_v14, v15, v16, v17, v18, glam_s_v19, v20, glam_s_v21, v22, v23, v24, v25, glam_s_v26, v27, v28, v29, v30)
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

# block kernel 40
# arguments: ###frontier#30661_alt#30749_stored#30809 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#30661_alt#30749_stored#30810 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#30661_alt#30749_size#30811 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#30661_alt#30749_size#30812 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#30672_stored#30680 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30777 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30807 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30837 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30868 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30661_alt#30749 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30672 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30677 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30761 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30791 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30821 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30852 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30661 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30685 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30701 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30704 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30661_use_dense#30799 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#30661_to_sparse#30813 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30672_stored#30680, ##G_T#30672_stored#30777, ##G_T#30672_stored#30807, ##G_T#30672_stored#30837, ##G_T#30672_stored#30868, ##frontier#30661_alt#30749, ##frontier#30661_to_sparse#30813, ##frontier#30661_use_dense#30799, #G_T#30672, #G_stored#30677, #G_stored#30761, #G_stored#30791, #G_stored#30821, #G_stored#30852, #frontier#30661, #frontier_alt#30685, #unvisited_alt#30701, #unvisited_in_dense#30704, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_51c1f070f6844d34be39cf101d068361

# block kernel 41
# arguments: ##frontier#30661_alt#30749 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#30672_stored#30680 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30777 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30807 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30837 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30868 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30661_use_dense#30799 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#30672 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30677 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30761 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30791 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30821 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30852 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#30685 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30701 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30704 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#30661 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#30672_stored#30680, ##G_T#30672_stored#30777, ##G_T#30672_stored#30807, ##G_T#30672_stored#30837, ##G_T#30672_stored#30868, ##frontier#30661_alt#30749, ##frontier#30661_use_dense#30799, #G_T#30672, #G_stored#30677, #G_stored#30761, #G_stored#30791, #G_stored#30821, #G_stored#30852, #frontier#30661, #frontier_alt#30685, #unvisited_alt#30701, #unvisited_in_dense#30704, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_e8cf92b1851c44d5a3217fb92bb5f60a

# block kernel 42
# arguments: #frontier_alt#30685 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30672 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#30701 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#30672_stored#30680 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30777 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30807 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30837 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30868 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30661_alt#30749 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30661_use_dense#30799 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#30677 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30761 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30791 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30821 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30852 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_in_dense#30704 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#30661 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #short_circuit#34357 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64)
# produces: ##G_T#30672_stored#30680, ##G_T#30672_stored#30777, ##G_T#30672_stored#30807, ##G_T#30672_stored#30837, ##G_T#30672_stored#30868, ##frontier#30661_alt#30749, ##frontier#30661_use_dense#30799, #G_T#30672, #G_stored#30677, #G_stored#30761, #G_stored#30791, #G_stored#30821, #G_stored#30852, #frontier#30661, #frontier_alt#30685, #unvisited_alt#30701, #unvisited_in_dense#30704, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_b7664a391a98446ab8ff8764cca2adc7_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30)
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

function kernel_b7664a391a98446ab8ff8764cca2adc7(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v29, v30)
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
    glam_results = kernel_b7664a391a98446ab8ff8764cca2adc7_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, v16, v17, v18, v19, glam_s_v20, v21, glam_s_v22, v23, v24, v25, v26, v27, v28, v29, v30)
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

# block kernel 43
# arguments: ##frontier#30661_use_dense#30799 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#30672_stored#30680 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30777 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30807 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30837 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30868 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30661_alt#30749 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30672 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30677 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30761 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30791 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30821 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30852 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30661 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30685 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30701 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30704 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30661_in_dense#30752 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30672_stored#30680, ##G_T#30672_stored#30777, ##G_T#30672_stored#30807, ##G_T#30672_stored#30837, ##G_T#30672_stored#30868, ##frontier#30661_alt#30749, ##frontier#30661_in_dense#30752, #G_T#30672, #G_stored#30677, #G_stored#30761, #G_stored#30791, #G_stored#30821, #G_stored#30852, #frontier#30661, #frontier_alt#30685, #unvisited_alt#30701, #unvisited_in_dense#30704, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_02a713d8b44540cca80482f33a4d941d

# block kernel 44
# arguments: d :: FiberTensorFType(ElementLevelFType(fv=0)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#30672_stored#30680 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30777 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30807 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30837 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30868 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30661_alt#30749 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30672 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30677 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30761 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30791 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30821 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30852 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30661 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30685 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30701 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30704 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #init_arg#30668 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#30672_stored#30680, ##G_T#30672_stored#30777, ##G_T#30672_stored#30807, ##G_T#30672_stored#30837, ##G_T#30672_stored#30868, ##frontier#30661_alt#30749, #G_T#30672, #G_stored#30677, #G_stored#30761, #G_stored#30791, #G_stored#30821, #G_stored#30852, #frontier#30661, #frontier_alt#30685, #unvisited_alt#30701, #unvisited_in_dense#30704, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_c33542e29c9f41c1a664b22d11c76efa_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v30,v31)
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

function kernel_c33542e29c9f41c1a664b22d11c76efa(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v30, v31)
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
    glam_results = kernel_c33542e29c9f41c1a664b22d11c76efa_scalars(glam_s_v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, v16, v17, glam_s_v18, v19, v20, v21, glam_s_v22, v23, v24, v25, glam_s_v26, v30, v31)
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

# block kernel 45
# arguments: #unvisited_stored#30730 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#30731 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#30728 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#30729 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#30672_stored#30680 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30777 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30807 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30837 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30868 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30661_alt#30749 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30672 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30677 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30761 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30791 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30821 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30852 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30661 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30685 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30701 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_est#30732 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_use_dense#30727 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30672_stored#30680, ##G_T#30672_stored#30777, ##G_T#30672_stored#30807, ##G_T#30672_stored#30837, ##G_T#30672_stored#30868, ##frontier#30661_alt#30749, #G_T#30672, #G_stored#30677, #G_stored#30761, #G_stored#30791, #G_stored#30821, #G_stored#30852, #frontier#30661, #frontier_alt#30685, #unvisited_alt#30701, #unvisited_use_dense#30727, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_ecac311955724d0697487a02ddc60aad

# block kernel 46
# arguments: paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#30672_stored#30680 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30777 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30807 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30837 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30868 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30661_alt#30749 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30672 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30677 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30761 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30791 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30821 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30852 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30661 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30685 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30701 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_nnz_count#30705 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_nnz_delta#34871 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#30672_stored#30680, ##G_T#30672_stored#30777, ##G_T#30672_stored#30807, ##G_T#30672_stored#30837, ##G_T#30672_stored#30868, ##frontier#30661_alt#30749, #G_T#30672, #G_stored#30677, #G_stored#30761, #G_stored#30791, #G_stored#30821, #G_stored#30852, #frontier#30661, #frontier_alt#30685, #unvisited_alt#30701, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, #unvisited_nnz_count#30705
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
    Finch.@finch_kernel function kernel_f3b797ae0bbb4f5b9f7e484ec4111a71_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28)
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

function kernel_f3b797ae0bbb4f5b9f7e484ec4111a71(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28)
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
    glam_results = kernel_f3b797ae0bbb4f5b9f7e484ec4111a71_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, v16, v17, v18, v19, v20, v21, glam_s_v22, glam_s_v23, v24, glam_s_v25, glam_s_v26, v27, v28)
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

# block kernel 47
# arguments: #unvisited_stored#30733 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#30734 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#30735 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#30736 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#30672_stored#30680 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30777 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30807 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30837 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30868 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30661_alt#30749 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30672 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30677 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30761 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30791 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30821 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30852 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30661 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30685 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30701 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#30727 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_to_sparse#30737 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30672_stored#30680, ##G_T#30672_stored#30777, ##G_T#30672_stored#30807, ##G_T#30672_stored#30837, ##G_T#30672_stored#30868, ##frontier#30661_alt#30749, #G_T#30672, #G_stored#30677, #G_stored#30761, #G_stored#30791, #G_stored#30821, #G_stored#30852, #frontier#30661, #frontier_alt#30685, #unvisited_alt#30701, #unvisited_to_sparse#30737, #unvisited_use_dense#30727, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_905dce36a30b484f908d62d156738f3f

# block kernel 48
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#30672_stored#30680 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30777 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30807 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30837 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30868 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30661_alt#30749 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30672 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30677 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30761 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30791 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30821 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30852 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30661 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30685 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#30727 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30701 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#30672_stored#30680, ##G_T#30672_stored#30777, ##G_T#30672_stored#30807, ##G_T#30672_stored#30837, ##G_T#30672_stored#30868, ##frontier#30661_alt#30749, #G_T#30672, #G_stored#30677, #G_stored#30761, #G_stored#30791, #G_stored#30821, #G_stored#30852, #frontier#30661, #frontier_alt#30685, #unvisited_alt#30701, #unvisited_use_dense#30727, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_eb04776c34d343519e805cc74c418d52

# block kernel 49
# arguments: paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#30672_stored#30680 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30777 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30807 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30837 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30868 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30661_alt#30749 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30672 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30677 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30761 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30791 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30821 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30852 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30661 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30685 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#30727 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30701 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#30672_stored#30680, ##G_T#30672_stored#30777, ##G_T#30672_stored#30807, ##G_T#30672_stored#30837, ##G_T#30672_stored#30868, ##frontier#30661_alt#30749, #G_T#30672, #G_stored#30677, #G_stored#30761, #G_stored#30791, #G_stored#30821, #G_stored#30852, #frontier#30661, #frontier_alt#30685, #unvisited_alt#30701, #unvisited_use_dense#30727, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_dee863501f804a8e88150cc4034d8ad5_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27)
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

function kernel_dee863501f804a8e88150cc4034d8ad5(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27)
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
    glam_results = kernel_dee863501f804a8e88150cc4034d8ad5_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, v16, glam_s_v17, v18, v19, v20, v21, glam_s_v22, glam_s_v23, v24, v25, v26, v27)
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

# block kernel 50
# arguments: ##unvisited_alt#30701_stored#30740 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##unvisited_alt#30701_stored#30741 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#30738 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#30739 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#30672_stored#30680 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30777 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30807 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30837 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30868 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30661_alt#30749 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30672 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30677 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30761 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30791 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30821 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30852 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30661 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30685 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30701 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_est#30742 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_use_dense#30727 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30672_stored#30680, ##G_T#30672_stored#30777, ##G_T#30672_stored#30807, ##G_T#30672_stored#30837, ##G_T#30672_stored#30868, ##frontier#30661_alt#30749, #G_T#30672, #G_stored#30677, #G_stored#30761, #G_stored#30791, #G_stored#30821, #G_stored#30852, #frontier#30661, #frontier_alt#30685, #unvisited_alt#30701, #unvisited_use_dense#30727, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_ecac311955724d0697487a02ddc60aad

# block kernel 51
# arguments: paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30701 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#30672_stored#30680 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30777 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30807 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30837 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30868 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30661_alt#30749 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30672 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30677 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30761 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30791 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30821 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30852 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30661 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30685 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #unvisited_nnz_count#30705 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#30672_stored#30680, ##G_T#30672_stored#30777, ##G_T#30672_stored#30807, ##G_T#30672_stored#30837, ##G_T#30672_stored#30868, ##frontier#30661_alt#30749, #G_T#30672, #G_stored#30677, #G_stored#30761, #G_stored#30791, #G_stored#30821, #G_stored#30852, #frontier#30661, #frontier_alt#30685, #unvisited_alt#30701, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, #unvisited_nnz_count#30705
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
    Finch.@finch_kernel function kernel_41448c0065024bc0b3954e77422c2180_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27)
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

function kernel_41448c0065024bc0b3954e77422c2180(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27)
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
    glam_results = kernel_41448c0065024bc0b3954e77422c2180_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, v16, v17, v18, v19, v20, glam_s_v21, glam_s_v22, v23, v24, glam_s_v25, v26, v27)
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

# block kernel 52
# arguments: #unvisited_stored#30743 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#30744 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#30745 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#30746 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#30672_stored#30680 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30777 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30807 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30837 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30868 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30661_alt#30749 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30672 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30677 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30761 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30791 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30821 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30852 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30661 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30685 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30701 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#30727 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_to_sparse#30747 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30672_stored#30680, ##G_T#30672_stored#30777, ##G_T#30672_stored#30807, ##G_T#30672_stored#30837, ##G_T#30672_stored#30868, ##frontier#30661_alt#30749, #G_T#30672, #G_stored#30677, #G_stored#30761, #G_stored#30791, #G_stored#30821, #G_stored#30852, #frontier#30661, #frontier_alt#30685, #unvisited_alt#30701, #unvisited_to_sparse#30747, #unvisited_use_dense#30727, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_905dce36a30b484f908d62d156738f3f

# block kernel 53
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#30672_stored#30680 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30777 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30807 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30837 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30868 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30661_alt#30749 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30672 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30677 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30761 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30791 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30821 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30852 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30661 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30685 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#30727 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30701 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#30672_stored#30680, ##G_T#30672_stored#30777, ##G_T#30672_stored#30807, ##G_T#30672_stored#30837, ##G_T#30672_stored#30868, ##frontier#30661_alt#30749, #G_T#30672, #G_stored#30677, #G_stored#30761, #G_stored#30791, #G_stored#30821, #G_stored#30852, #frontier#30661, #frontier_alt#30685, #unvisited_alt#30701, #unvisited_use_dense#30727, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_eb04776c34d343519e805cc74c418d52

# block kernel 54
# arguments: paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30701 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#30672_stored#30680 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30777 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30807 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30837 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30868 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30661_alt#30749 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30672 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30677 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30761 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30791 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30821 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30852 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30661 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30685 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#30727 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#30672_stored#30680, ##G_T#30672_stored#30777, ##G_T#30672_stored#30807, ##G_T#30672_stored#30837, ##G_T#30672_stored#30868, ##frontier#30661_alt#30749, #G_T#30672, #G_stored#30677, #G_stored#30761, #G_stored#30791, #G_stored#30821, #G_stored#30852, #frontier#30661, #frontier_alt#30685, #unvisited_alt#30701, #unvisited_use_dense#30727, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_1cf0f73d17744e0da7137fc2e1b7306a_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27)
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

function kernel_1cf0f73d17744e0da7137fc2e1b7306a(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27)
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
    glam_results = kernel_1cf0f73d17744e0da7137fc2e1b7306a_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, v16, glam_s_v17, v18, v19, v20, v21, glam_s_v22, glam_s_v23, v24, v25, v26, v27)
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

# block kernel 55
# arguments: #unvisited_use_dense#30727 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#30672_stored#30680 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30777 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30807 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30837 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30868 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30661_alt#30749 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30672 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30677 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30761 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30791 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30821 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30852 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30661 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30685 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30701 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_dense#30704 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30672_stored#30680, ##G_T#30672_stored#30777, ##G_T#30672_stored#30807, ##G_T#30672_stored#30837, ##G_T#30672_stored#30868, ##frontier#30661_alt#30749, #G_T#30672, #G_stored#30677, #G_stored#30761, #G_stored#30791, #G_stored#30821, #G_stored#30852, #frontier#30661, #frontier_alt#30685, #unvisited_alt#30701, #unvisited_in_dense#30704, #unvisited_use_dense#30727, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_4cbae305c12f4f268a8f1969a850f834

# block kernel 56
# arguments: #frontier_stored#30673 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#30674 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_stored#30675 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_size#30676 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#30677 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#30678 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_size#30679 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#30672_stored#30680 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_size#30681 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#30672_stored#30777 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30807 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30837 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30868 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30661_alt#30749 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30672 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30761 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30791 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30821 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30852 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30661 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30685 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30701 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30704 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #push_pull_cost#30682 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#30683 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#30684 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30672_stored#30680, ##G_T#30672_stored#30777, ##G_T#30672_stored#30807, ##G_T#30672_stored#30837, ##G_T#30672_stored#30868, ##frontier#30661_alt#30749, #G_T#30672, #G_stored#30677, #G_stored#30761, #G_stored#30791, #G_stored#30821, #G_stored#30852, #frontier#30661, #frontier_alt#30685, #push_pull_condition#30684, #unvisited_alt#30701, #unvisited_in_dense#30704, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_9a350cd656e94599a269e90ea3eb4c08

# block kernel 57
# arguments: #frontier_stored#30817 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#30818 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_stored#30819 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_size#30820 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#30821 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#30822 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#30661_alt#30749_size#30815 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#30661_alt#30749_size#30816 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#30672_stored#30680 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30777 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30807 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30837 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30868 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30661_alt#30749 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30672 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30677 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30761 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30791 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30852 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30661 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30685 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30701 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30704 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30661_est#30823 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30661_use_dense#30814 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30672_stored#30680, ##G_T#30672_stored#30777, ##G_T#30672_stored#30807, ##G_T#30672_stored#30837, ##G_T#30672_stored#30868, ##frontier#30661_alt#30749, ##frontier#30661_use_dense#30814, #G_T#30672, #G_stored#30677, #G_stored#30761, #G_stored#30791, #G_stored#30821, #G_stored#30852, #frontier#30661, #frontier_alt#30685, #unvisited_alt#30701, #unvisited_in_dense#30704, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_c19485bd67f445559596981f048ae0ae_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34)
        v33[] := min(((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)) * max(min(v4[],v5[]),1)),(v6[] * v7[]))
        v34[] := (v33[] > (0.04 * (v6[] * v7[])))
        return v8,v9,v10,v11,v12,v13,v34,v14,v15,v16,v17,v4,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32
    end
end)

function kernel_c19485bd67f445559596981f048ae0ae(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v29, v30, v31, v32, v33, v34)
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
    glam_results = kernel_c19485bd67f445559596981f048ae0ae_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, glam_s_v15, glam_s_v16, glam_s_v17, glam_s_v18, v19, v20, v21, glam_s_v22, v23, v24, v25, v26, glam_s_v27, v28, glam_s_v29, v30, v31, v32, glam_s_v33, glam_s_v34)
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

# block kernel 58
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#30672_stored#30680 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30777 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30807 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30837 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30868 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#30672 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30677 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30761 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30791 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30821 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30852 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30661 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30685 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30701 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30704 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30661_alt#30749 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ###frontier#30661_alt#30749_nnz_count#30753 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#30672_stored#30680, ##G_T#30672_stored#30777, ##G_T#30672_stored#30807, ##G_T#30672_stored#30837, ##G_T#30672_stored#30868, ##frontier#30661_alt#30749, #G_T#30672, #G_stored#30677, #G_stored#30761, #G_stored#30791, #G_stored#30821, #G_stored#30852, #frontier#30661, #frontier_alt#30685, #unvisited_alt#30701, #unvisited_in_dense#30704, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ###frontier#30661_alt#30749_nnz_count#30753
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
    Finch.@finch_kernel function kernel_4b8a1358956c437c84c692aa44203f24_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v30)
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

function kernel_4b8a1358956c437c84c692aa44203f24(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v30)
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
    glam_results = kernel_4b8a1358956c437c84c692aa44203f24_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, v15, v16, glam_s_v17, v18, v19, v20, glam_s_v21, glam_s_v22, v23, v24, v25, glam_s_v26, v27, v28, v30)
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

# block kernel 59
# arguments: ###frontier#30661_alt#30749_stored#30824 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#30661_alt#30749_stored#30825 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#30661_alt#30749_size#30826 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#30661_alt#30749_size#30827 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#30672_stored#30680 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30777 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30807 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30837 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30868 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30661_alt#30749 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30672 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30677 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30761 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30791 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30821 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30852 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30661 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30685 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30701 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30704 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30661_use_dense#30814 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#30661_to_sparse#30828 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30672_stored#30680, ##G_T#30672_stored#30777, ##G_T#30672_stored#30807, ##G_T#30672_stored#30837, ##G_T#30672_stored#30868, ##frontier#30661_alt#30749, ##frontier#30661_to_sparse#30828, ##frontier#30661_use_dense#30814, #G_T#30672, #G_stored#30677, #G_stored#30761, #G_stored#30791, #G_stored#30821, #G_stored#30852, #frontier#30661, #frontier_alt#30685, #unvisited_alt#30701, #unvisited_in_dense#30704, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_51c1f070f6844d34be39cf101d068361

# block kernel 60
# arguments: ##frontier#30661_alt#30749 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#30672_stored#30680 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30777 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30807 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30837 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30868 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30661_use_dense#30814 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#30672 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30677 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30761 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30791 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30821 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30852 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#30685 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30701 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30704 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#30661 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#30672_stored#30680, ##G_T#30672_stored#30777, ##G_T#30672_stored#30807, ##G_T#30672_stored#30837, ##G_T#30672_stored#30868, ##frontier#30661_alt#30749, ##frontier#30661_use_dense#30814, #G_T#30672, #G_stored#30677, #G_stored#30761, #G_stored#30791, #G_stored#30821, #G_stored#30852, #frontier#30661, #frontier_alt#30685, #unvisited_alt#30701, #unvisited_in_dense#30704, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_e8cf92b1851c44d5a3217fb92bb5f60a

# block kernel 61
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#30672_stored#30680 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30777 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30807 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30837 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30868 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30661_alt#30749 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30661_use_dense#30814 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#30672 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30677 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30761 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30791 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30821 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30852 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#30685 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30701 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30704 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#30661 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#30672_stored#30680, ##G_T#30672_stored#30777, ##G_T#30672_stored#30807, ##G_T#30672_stored#30837, ##G_T#30672_stored#30868, ##frontier#30661_alt#30749, ##frontier#30661_use_dense#30814, #G_T#30672, #G_stored#30677, #G_stored#30761, #G_stored#30791, #G_stored#30821, #G_stored#30852, #frontier#30661, #frontier_alt#30685, #unvisited_alt#30701, #unvisited_in_dense#30704, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_a034438bc3fb488c8884553808c3fccf_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v30)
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

function kernel_a034438bc3fb488c8884553808c3fccf(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v30)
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
    glam_results = kernel_a034438bc3fb488c8884553808c3fccf_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, v16, v17, glam_s_v18, v19, v20, v21, glam_s_v22, glam_s_v23, v24, v25, v26, v27, v28, v30)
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

# block kernel 62
# arguments: ##frontier#30661_use_dense#30814 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#30672_stored#30680 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30777 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30807 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30837 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30868 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30661_alt#30749 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30672 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30677 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30761 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30791 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30821 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30852 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30661 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30685 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30701 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30704 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30661_in_dense#30752 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30672_stored#30680, ##G_T#30672_stored#30777, ##G_T#30672_stored#30807, ##G_T#30672_stored#30837, ##G_T#30672_stored#30868, ##frontier#30661_alt#30749, ##frontier#30661_in_dense#30752, #G_T#30672, #G_stored#30677, #G_stored#30761, #G_stored#30791, #G_stored#30821, #G_stored#30852, #frontier#30661, #frontier_alt#30685, #unvisited_alt#30701, #unvisited_in_dense#30704, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_02a713d8b44540cca80482f33a4d941d

# block kernel 63
# arguments: #frontier_stored#30832 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#30833 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_size#30834 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_stored#30835 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_stored#30836 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30837 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_size#30838 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#30661_alt#30749_size#30830 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#30661_alt#30749_size#30831 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#30672_stored#30680 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30777 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30807 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30868 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30661_alt#30749 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30672 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30677 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30761 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30791 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30821 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30852 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30661 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30685 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30701 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30704 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30661_est#30839 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30661_use_dense#30829 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30672_stored#30680, ##G_T#30672_stored#30777, ##G_T#30672_stored#30807, ##G_T#30672_stored#30837, ##G_T#30672_stored#30868, ##frontier#30661_alt#30749, ##frontier#30661_use_dense#30829, #G_T#30672, #G_stored#30677, #G_stored#30761, #G_stored#30791, #G_stored#30821, #G_stored#30852, #frontier#30661, #frontier_alt#30685, #unvisited_alt#30701, #unvisited_in_dense#30704, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_8c6533d35dea47a99cb121b3f308b7ff_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35)
        v34[] := min(((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)) * max(min(min(v4[],v5[]),(v6[] / max(max(v4[],v5[]),1))),1)),(v7[] * v8[]))
        v35[] := (v34[] > (0.04 * (v7[] * v8[])))
        return v9,v10,v11,v5,v12,v13,v35,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33
    end
end)

function kernel_8c6533d35dea47a99cb121b3f308b7ff(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v29, v30, v31, v32, v33, v34, v35)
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
    glam_results = kernel_8c6533d35dea47a99cb121b3f308b7ff_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, glam_s_v15, glam_s_v16, glam_s_v17, glam_s_v18, glam_s_v19, v20, v21, v22, glam_s_v23, v24, v25, v26, v27, glam_s_v28, v29, glam_s_v30, v31, v32, v33, glam_s_v34, glam_s_v35)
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

# block kernel 64
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30672 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#30672_stored#30680 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30777 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30807 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30837 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30868 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30677 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30761 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30791 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30821 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30852 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30661 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30685 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30701 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30704 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30661_alt#30749 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ###frontier#30661_alt#30749_nnz_count#30753 :: FiberTensorFType(ElementLevelFType(fv=0)), #short_circuit#36359 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64)
# produces: ##G_T#30672_stored#30680, ##G_T#30672_stored#30777, ##G_T#30672_stored#30807, ##G_T#30672_stored#30837, ##G_T#30672_stored#30868, ##frontier#30661_alt#30749, #G_T#30672, #G_stored#30677, #G_stored#30761, #G_stored#30791, #G_stored#30821, #G_stored#30852, #frontier#30661, #frontier_alt#30685, #unvisited_alt#30701, #unvisited_in_dense#30704, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ###frontier#30661_alt#30749_nnz_count#30753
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
    Finch.@finch_kernel function kernel_942e224066fb426b927e7f6804bbb615_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30)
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

function kernel_942e224066fb426b927e7f6804bbb615(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v29, v30)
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
    glam_results = kernel_942e224066fb426b927e7f6804bbb615_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, v15, glam_s_v16, v17, v18, v19, v20, glam_s_v21, glam_s_v22, v23, v24, v25, glam_s_v26, v27, v28, v29, v30)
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

# block kernel 65
# arguments: ###frontier#30661_alt#30749_stored#30840 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#30661_alt#30749_stored#30841 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#30661_alt#30749_size#30842 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#30661_alt#30749_size#30843 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#30672_stored#30680 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30777 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30807 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30837 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30868 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30661_alt#30749 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30672 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30677 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30761 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30791 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30821 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30852 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30661 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30685 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30701 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30704 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30661_use_dense#30829 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#30661_to_sparse#30844 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30672_stored#30680, ##G_T#30672_stored#30777, ##G_T#30672_stored#30807, ##G_T#30672_stored#30837, ##G_T#30672_stored#30868, ##frontier#30661_alt#30749, ##frontier#30661_to_sparse#30844, ##frontier#30661_use_dense#30829, #G_T#30672, #G_stored#30677, #G_stored#30761, #G_stored#30791, #G_stored#30821, #G_stored#30852, #frontier#30661, #frontier_alt#30685, #unvisited_alt#30701, #unvisited_in_dense#30704, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_51c1f070f6844d34be39cf101d068361

# block kernel 66
# arguments: ##frontier#30661_alt#30749 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#30672_stored#30680 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30777 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30807 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30837 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30868 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30661_use_dense#30829 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#30672 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30677 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30761 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30791 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30821 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30852 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#30685 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30701 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30704 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#30661 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#30672_stored#30680, ##G_T#30672_stored#30777, ##G_T#30672_stored#30807, ##G_T#30672_stored#30837, ##G_T#30672_stored#30868, ##frontier#30661_alt#30749, ##frontier#30661_use_dense#30829, #G_T#30672, #G_stored#30677, #G_stored#30761, #G_stored#30791, #G_stored#30821, #G_stored#30852, #frontier#30661, #frontier_alt#30685, #unvisited_alt#30701, #unvisited_in_dense#30704, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_e8cf92b1851c44d5a3217fb92bb5f60a

# block kernel 67
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30672 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#30672_stored#30680 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30777 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30807 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30837 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30868 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30661_alt#30749 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30661_use_dense#30829 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#30677 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30761 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30791 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30821 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30852 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#30685 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30701 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30704 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#30661 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #short_circuit#36446 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64)
# produces: ##G_T#30672_stored#30680, ##G_T#30672_stored#30777, ##G_T#30672_stored#30807, ##G_T#30672_stored#30837, ##G_T#30672_stored#30868, ##frontier#30661_alt#30749, ##frontier#30661_use_dense#30829, #G_T#30672, #G_stored#30677, #G_stored#30761, #G_stored#30791, #G_stored#30821, #G_stored#30852, #frontier#30661, #frontier_alt#30685, #unvisited_alt#30701, #unvisited_in_dense#30704, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_ca9046c3971c480485c94ba419465ece_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30)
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

function kernel_ca9046c3971c480485c94ba419465ece(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v29, v30)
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
    glam_results = kernel_ca9046c3971c480485c94ba419465ece_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, v16, glam_s_v17, v18, v19, v20, v21, glam_s_v22, glam_s_v23, v24, v25, v26, v27, v28, v29, v30)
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

# block kernel 68
# arguments: ##frontier#30661_use_dense#30829 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#30672_stored#30680 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30777 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30807 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30837 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30868 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30661_alt#30749 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30672 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30677 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30761 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30791 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30821 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30852 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30661 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30685 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30701 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30704 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30661_in_dense#30752 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30672_stored#30680, ##G_T#30672_stored#30777, ##G_T#30672_stored#30807, ##G_T#30672_stored#30837, ##G_T#30672_stored#30868, ##frontier#30661_alt#30749, ##frontier#30661_in_dense#30752, #G_T#30672, #G_stored#30677, #G_stored#30761, #G_stored#30791, #G_stored#30821, #G_stored#30852, #frontier#30661, #frontier_alt#30685, #unvisited_alt#30701, #unvisited_in_dense#30704, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_02a713d8b44540cca80482f33a4d941d

# block kernel 69
# arguments: #frontier_stored#30673 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#30674 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_stored#30675 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_size#30676 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#30677 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#30678 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_size#30679 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#30672_stored#30680 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_size#30681 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#30672_stored#30777 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30807 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30837 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30868 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30661_alt#30749 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30672 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30761 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30791 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30821 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30852 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30661 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30685 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30701 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30704 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #push_pull_cost#30682 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#30683 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#30684 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30672_stored#30680, ##G_T#30672_stored#30777, ##G_T#30672_stored#30807, ##G_T#30672_stored#30837, ##G_T#30672_stored#30868, ##frontier#30661_alt#30749, #G_T#30672, #G_stored#30677, #G_stored#30761, #G_stored#30791, #G_stored#30821, #G_stored#30852, #frontier#30661, #frontier_alt#30685, #push_pull_condition#30684, #unvisited_alt#30701, #unvisited_in_dense#30704, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_9a350cd656e94599a269e90ea3eb4c08

# block kernel 70
# arguments: #frontier_stored#30848 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##unvisited_alt#30701_size#30849 :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_stored#30850 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_size#30851 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#30852 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##unvisited_alt#30701_stored#30853 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#30661_alt#30749_size#30846 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#30661_alt#30749_size#30847 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#30672_stored#30680 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30777 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30807 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30837 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30868 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30661_alt#30749 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30672 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30677 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30761 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30791 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30821 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30661 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30685 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30701 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30704 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30661_est#30854 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30661_use_dense#30845 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30672_stored#30680, ##G_T#30672_stored#30777, ##G_T#30672_stored#30807, ##G_T#30672_stored#30837, ##G_T#30672_stored#30868, ##frontier#30661_alt#30749, ##frontier#30661_use_dense#30845, #G_T#30672, #G_stored#30677, #G_stored#30761, #G_stored#30791, #G_stored#30821, #G_stored#30852, #frontier#30661, #frontier_alt#30685, #unvisited_alt#30701, #unvisited_in_dense#30704, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_054dcfb739714e94b2ff94d26b040ded_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34)
        v33[] := min(((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)) * max(min(v4[],v5[]),1)),(v6[] * v7[]))
        v34[] := (v33[] > (0.04 * (v6[] * v7[])))
        return v8,v9,v10,v11,v12,v13,v34,v14,v15,v16,v17,v18,v4,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32
    end
end)

function kernel_054dcfb739714e94b2ff94d26b040ded(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v29, v30, v31, v32, v33, v34)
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
    glam_results = kernel_054dcfb739714e94b2ff94d26b040ded_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, glam_s_v15, glam_s_v16, glam_s_v17, glam_s_v18, v19, v20, v21, glam_s_v22, v23, v24, v25, v26, glam_s_v27, v28, glam_s_v29, v30, v31, v32, glam_s_v33, glam_s_v34)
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

# block kernel 71
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#30701 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#30672_stored#30680 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30777 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30807 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30837 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30868 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#30672 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30677 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30761 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30791 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30821 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30852 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30661 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30685 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_dense#30704 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30661_alt#30749 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ###frontier#30661_alt#30749_nnz_count#30753 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#30672_stored#30680, ##G_T#30672_stored#30777, ##G_T#30672_stored#30807, ##G_T#30672_stored#30837, ##G_T#30672_stored#30868, ##frontier#30661_alt#30749, #G_T#30672, #G_stored#30677, #G_stored#30761, #G_stored#30791, #G_stored#30821, #G_stored#30852, #frontier#30661, #frontier_alt#30685, #unvisited_alt#30701, #unvisited_in_dense#30704, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ###frontier#30661_alt#30749_nnz_count#30753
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
    Finch.@finch_kernel function kernel_eaf395393cc14bf78184fbd2682e5d2b_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v30)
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

function kernel_eaf395393cc14bf78184fbd2682e5d2b(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v30)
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
    glam_results = kernel_eaf395393cc14bf78184fbd2682e5d2b_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, v15, glam_s_v16, v17, v18, v19, glam_s_v20, glam_s_v21, v22, v23, v24, v25, glam_s_v26, v27, v28, v30)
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

# block kernel 72
# arguments: ###frontier#30661_alt#30749_stored#30855 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#30661_alt#30749_stored#30856 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#30661_alt#30749_size#30857 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#30661_alt#30749_size#30858 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#30672_stored#30680 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30777 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30807 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30837 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30868 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30661_alt#30749 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30672 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30677 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30761 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30791 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30821 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30852 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30661 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30685 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30701 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30704 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30661_use_dense#30845 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#30661_to_sparse#30859 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30672_stored#30680, ##G_T#30672_stored#30777, ##G_T#30672_stored#30807, ##G_T#30672_stored#30837, ##G_T#30672_stored#30868, ##frontier#30661_alt#30749, ##frontier#30661_to_sparse#30859, ##frontier#30661_use_dense#30845, #G_T#30672, #G_stored#30677, #G_stored#30761, #G_stored#30791, #G_stored#30821, #G_stored#30852, #frontier#30661, #frontier_alt#30685, #unvisited_alt#30701, #unvisited_in_dense#30704, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_51c1f070f6844d34be39cf101d068361

# block kernel 73
# arguments: ##frontier#30661_alt#30749 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#30672_stored#30680 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30777 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30807 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30837 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30868 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30661_use_dense#30845 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#30672 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30677 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30761 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30791 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30821 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30852 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#30685 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30701 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30704 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#30661 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#30672_stored#30680, ##G_T#30672_stored#30777, ##G_T#30672_stored#30807, ##G_T#30672_stored#30837, ##G_T#30672_stored#30868, ##frontier#30661_alt#30749, ##frontier#30661_use_dense#30845, #G_T#30672, #G_stored#30677, #G_stored#30761, #G_stored#30791, #G_stored#30821, #G_stored#30852, #frontier#30661, #frontier_alt#30685, #unvisited_alt#30701, #unvisited_in_dense#30704, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_e8cf92b1851c44d5a3217fb92bb5f60a

# block kernel 74
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#30701 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#30672_stored#30680 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30777 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30807 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30837 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30868 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30661_alt#30749 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30661_use_dense#30845 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#30672 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30677 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30761 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30791 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30821 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30852 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#30685 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_dense#30704 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#30661 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#30672_stored#30680, ##G_T#30672_stored#30777, ##G_T#30672_stored#30807, ##G_T#30672_stored#30837, ##G_T#30672_stored#30868, ##frontier#30661_alt#30749, ##frontier#30661_use_dense#30845, #G_T#30672, #G_stored#30677, #G_stored#30761, #G_stored#30791, #G_stored#30821, #G_stored#30852, #frontier#30661, #frontier_alt#30685, #unvisited_alt#30701, #unvisited_in_dense#30704, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_be0164ce8c3a42cd9186c2b1291294c5_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v30)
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

function kernel_be0164ce8c3a42cd9186c2b1291294c5(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v30)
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
    glam_results = kernel_be0164ce8c3a42cd9186c2b1291294c5_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, v16, glam_s_v17, v18, v19, v20, glam_s_v21, glam_s_v22, v23, v24, v25, v26, v27, v28, v30)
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

# block kernel 75
# arguments: ##frontier#30661_use_dense#30845 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#30672_stored#30680 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30777 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30807 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30837 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30868 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30661_alt#30749 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30672 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30677 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30761 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30791 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30821 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30852 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30661 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30685 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30701 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30704 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30661_in_dense#30752 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30672_stored#30680, ##G_T#30672_stored#30777, ##G_T#30672_stored#30807, ##G_T#30672_stored#30837, ##G_T#30672_stored#30868, ##frontier#30661_alt#30749, ##frontier#30661_in_dense#30752, #G_T#30672, #G_stored#30677, #G_stored#30761, #G_stored#30791, #G_stored#30821, #G_stored#30852, #frontier#30661, #frontier_alt#30685, #unvisited_alt#30701, #unvisited_in_dense#30704, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_02a713d8b44540cca80482f33a4d941d

# block kernel 76
# arguments: #frontier_stored#30863 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##unvisited_alt#30701_size#30864 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#30672_size#30865 :: FiberTensorFType(ElementLevelFType(fv=0)), ##unvisited_alt#30701_stored#30866 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_stored#30867 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30868 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_size#30869 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#30661_alt#30749_size#30861 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#30661_alt#30749_size#30862 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#30672_stored#30680 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30777 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30807 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30837 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30661_alt#30749 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30672 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30677 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30761 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30791 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30821 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30852 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30661 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30685 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30701 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30704 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30661_est#30870 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30661_use_dense#30860 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30672_stored#30680, ##G_T#30672_stored#30777, ##G_T#30672_stored#30807, ##G_T#30672_stored#30837, ##G_T#30672_stored#30868, ##frontier#30661_alt#30749, ##frontier#30661_use_dense#30860, #G_T#30672, #G_stored#30677, #G_stored#30761, #G_stored#30791, #G_stored#30821, #G_stored#30852, #frontier#30661, #frontier_alt#30685, #unvisited_alt#30701, #unvisited_in_dense#30704, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_43a47dedbe9d449c92a5f68b0ac81055_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35)
        v34[] := min(((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)) * max(min(min(v4[],v5[]),(v6[] / max(max(v4[],v5[]),1))),1)),(v7[] * v8[]))
        v35[] := (v34[] > (0.04 * (v7[] * v8[])))
        return v9,v10,v11,v12,v5,v13,v35,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33
    end
end)

function kernel_43a47dedbe9d449c92a5f68b0ac81055(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v29, v30, v31, v32, v33, v34, v35)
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
    glam_results = kernel_43a47dedbe9d449c92a5f68b0ac81055_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, glam_s_v15, glam_s_v16, glam_s_v17, glam_s_v18, glam_s_v19, v20, v21, v22, glam_s_v23, v24, v25, v26, v27, glam_s_v28, v29, glam_s_v30, v31, v32, v33, glam_s_v34, glam_s_v35)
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

# block kernel 77
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30672 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#30701 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#30672_stored#30680 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30777 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30807 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30837 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30868 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30677 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30761 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30791 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30821 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30852 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30661 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30685 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_dense#30704 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30661_alt#30749 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ###frontier#30661_alt#30749_nnz_count#30753 :: FiberTensorFType(ElementLevelFType(fv=0)), #short_circuit#37512 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64)
# produces: ##G_T#30672_stored#30680, ##G_T#30672_stored#30777, ##G_T#30672_stored#30807, ##G_T#30672_stored#30837, ##G_T#30672_stored#30868, ##frontier#30661_alt#30749, #G_T#30672, #G_stored#30677, #G_stored#30761, #G_stored#30791, #G_stored#30821, #G_stored#30852, #frontier#30661, #frontier_alt#30685, #unvisited_alt#30701, #unvisited_in_dense#30704, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ###frontier#30661_alt#30749_nnz_count#30753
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
    Finch.@finch_kernel function kernel_9bf38dedd36f430a8a6372455e938b60_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30)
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

function kernel_9bf38dedd36f430a8a6372455e938b60(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v29, v30)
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
    glam_results = kernel_9bf38dedd36f430a8a6372455e938b60_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, glam_s_v15, v16, v17, v18, v19, glam_s_v20, glam_s_v21, v22, v23, v24, v25, glam_s_v26, v27, v28, v29, v30)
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

# block kernel 78
# arguments: ###frontier#30661_alt#30749_stored#30871 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#30661_alt#30749_stored#30872 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#30661_alt#30749_size#30873 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#30661_alt#30749_size#30874 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#30672_stored#30680 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30777 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30807 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30837 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30868 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30661_alt#30749 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30672 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30677 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30761 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30791 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30821 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30852 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30661 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30685 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30701 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30704 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30661_use_dense#30860 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#30661_to_sparse#30875 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30672_stored#30680, ##G_T#30672_stored#30777, ##G_T#30672_stored#30807, ##G_T#30672_stored#30837, ##G_T#30672_stored#30868, ##frontier#30661_alt#30749, ##frontier#30661_to_sparse#30875, ##frontier#30661_use_dense#30860, #G_T#30672, #G_stored#30677, #G_stored#30761, #G_stored#30791, #G_stored#30821, #G_stored#30852, #frontier#30661, #frontier_alt#30685, #unvisited_alt#30701, #unvisited_in_dense#30704, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_51c1f070f6844d34be39cf101d068361

# block kernel 79
# arguments: ##frontier#30661_alt#30749 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#30672_stored#30680 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30777 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30807 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30837 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30868 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30661_use_dense#30860 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#30672 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30677 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30761 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30791 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30821 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30852 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#30685 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30701 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30704 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#30661 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#30672_stored#30680, ##G_T#30672_stored#30777, ##G_T#30672_stored#30807, ##G_T#30672_stored#30837, ##G_T#30672_stored#30868, ##frontier#30661_alt#30749, ##frontier#30661_use_dense#30860, #G_T#30672, #G_stored#30677, #G_stored#30761, #G_stored#30791, #G_stored#30821, #G_stored#30852, #frontier#30661, #frontier_alt#30685, #unvisited_alt#30701, #unvisited_in_dense#30704, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_e8cf92b1851c44d5a3217fb92bb5f60a

# block kernel 80
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30672 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#30701 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#30672_stored#30680 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30777 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30807 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30837 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30868 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30661_alt#30749 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30661_use_dense#30860 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#30677 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30761 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30791 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30821 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30852 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#30685 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_dense#30704 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#30661 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #short_circuit#37599 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64)
# produces: ##G_T#30672_stored#30680, ##G_T#30672_stored#30777, ##G_T#30672_stored#30807, ##G_T#30672_stored#30837, ##G_T#30672_stored#30868, ##frontier#30661_alt#30749, ##frontier#30661_use_dense#30860, #G_T#30672, #G_stored#30677, #G_stored#30761, #G_stored#30791, #G_stored#30821, #G_stored#30852, #frontier#30661, #frontier_alt#30685, #unvisited_alt#30701, #unvisited_in_dense#30704, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_0c53e1366e964248a694544c4e8fb4d3_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30)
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

function kernel_0c53e1366e964248a694544c4e8fb4d3(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v29, v30)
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
    glam_results = kernel_0c53e1366e964248a694544c4e8fb4d3_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, glam_s_v16, v17, v18, v19, v20, glam_s_v21, glam_s_v22, v23, v24, v25, v26, v27, v28, v29, v30)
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

# block kernel 81
# arguments: ##frontier#30661_use_dense#30860 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#30672_stored#30680 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30777 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30807 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30837 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30868 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30661_alt#30749 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30672 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30677 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30761 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30791 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30821 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30852 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30661 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30685 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30701 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30704 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30661_in_dense#30752 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30672_stored#30680, ##G_T#30672_stored#30777, ##G_T#30672_stored#30807, ##G_T#30672_stored#30837, ##G_T#30672_stored#30868, ##frontier#30661_alt#30749, ##frontier#30661_in_dense#30752, #G_T#30672, #G_stored#30677, #G_stored#30761, #G_stored#30791, #G_stored#30821, #G_stored#30852, #frontier#30661, #frontier_alt#30685, #unvisited_alt#30701, #unvisited_in_dense#30704, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_02a713d8b44540cca80482f33a4d941d

# block kernel 82
# arguments: ##frontier#30661_stored#30693 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30661_stored#30694 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#30685_size#30691 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier_alt#30685_size#30692 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#30672_stored#30680 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30777 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30807 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30837 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30868 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30661_alt#30749 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30661_in_dense#30752 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#30672 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30677 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30761 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30791 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30821 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30852 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30661 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30685 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30701 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30704 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_est#30695 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_use_dense#30690 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30672_stored#30680, ##G_T#30672_stored#30777, ##G_T#30672_stored#30807, ##G_T#30672_stored#30837, ##G_T#30672_stored#30868, ##frontier#30661_alt#30749, ##frontier#30661_in_dense#30752, #G_T#30672, #G_stored#30677, #G_stored#30761, #G_stored#30791, #G_stored#30821, #G_stored#30852, #frontier#30661, #frontier_alt#30685, #frontier_use_dense#30690, #unvisited_alt#30701, #unvisited_in_dense#30704, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_a1e1f93b0cfc4e46bc2da63771a67d34_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32)
        v31[] := min((max(v0[],1) * max(v1[],1)),(v2[] * v3[]))
        v32[] := (v31[] > (0.04 * (v2[] * v3[])))
        return v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v32,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30
    end
end)

function kernel_a1e1f93b0cfc4e46bc2da63771a67d34(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v29, v30, v31, v32)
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
    glam_results = kernel_a1e1f93b0cfc4e46bc2da63771a67d34_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, v9, glam_s_v10, v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, glam_s_v16, v17, v18, v19, glam_s_v20, v21, v22, v23, v24, glam_s_v25, v26, glam_s_v27, v28, v29, v30, glam_s_v31, glam_s_v32)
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

# block kernel 83
# arguments: ##frontier#30661_alt#30749 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#30672_stored#30680 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30777 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30807 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30837 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30868 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30661_in_dense#30752 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#30672 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30677 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30761 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30791 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30821 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30852 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30661 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30701 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30704 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30685 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier_alt#30685_nnz_count#30689 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#30672_stored#30680, ##G_T#30672_stored#30777, ##G_T#30672_stored#30807, ##G_T#30672_stored#30837, ##G_T#30672_stored#30868, ##frontier#30661_alt#30749, ##frontier#30661_in_dense#30752, #G_T#30672, #G_stored#30677, #G_stored#30761, #G_stored#30791, #G_stored#30821, #G_stored#30852, #frontier#30661, #frontier_alt#30685, #unvisited_alt#30701, #unvisited_in_dense#30704, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ##frontier_alt#30685_nnz_count#30689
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
    Finch.@finch_kernel function kernel_2433c2accfa5408b96740e7320f11036_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29)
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

function kernel_2433c2accfa5408b96740e7320f11036(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v29)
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
    glam_results = kernel_2433c2accfa5408b96740e7320f11036_scalars(v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, glam_s_v15, v16, v17, v18, v19, glam_s_v20, v21, glam_s_v22, v23, v24, v25, v26, glam_s_v27, v28, v29)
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

# block kernel 84
# arguments: ##frontier_alt#30685_stored#30696 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#30685_stored#30697 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#30685_size#30698 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier_alt#30685_size#30699 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#30672_stored#30680 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30777 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30807 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30837 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30868 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30661_alt#30749 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30661_in_dense#30752 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#30672 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30677 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30761 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30791 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30821 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30852 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30661 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30685 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30701 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30704 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_use_dense#30690 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_to_sparse#30700 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30672_stored#30680, ##G_T#30672_stored#30777, ##G_T#30672_stored#30807, ##G_T#30672_stored#30837, ##G_T#30672_stored#30868, ##frontier#30661_alt#30749, ##frontier#30661_in_dense#30752, #G_T#30672, #G_stored#30677, #G_stored#30761, #G_stored#30791, #G_stored#30821, #G_stored#30852, #frontier#30661, #frontier_alt#30685, #frontier_to_sparse#30700, #frontier_use_dense#30690, #unvisited_alt#30701, #unvisited_in_dense#30704, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_52fe667e34934eb1bb962da097778514_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32)
        v31[] := ((v0[] * v1[]) > (0.04 * (v2[] * v3[])))
        v32 .= false
        v32[] <<Finch.initwrite(false)>>= !(v31[])
        return v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v32,v31,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30
    end
end)

function kernel_52fe667e34934eb1bb962da097778514(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v29, v30, v31, v32)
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
    glam_results = kernel_52fe667e34934eb1bb962da097778514_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, v9, glam_s_v10, v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, glam_s_v16, v17, v18, v19, glam_s_v20, v21, v22, v23, v24, glam_s_v25, v26, glam_s_v27, v28, v29, v30, glam_s_v31, glam_s_v32)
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

# block kernel 85
# arguments: ##frontier#30661_alt#30749 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#30672_stored#30680 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30777 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30807 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30837 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30868 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30661_in_dense#30752 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#30672 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30677 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30761 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30791 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30821 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30852 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30661 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30685 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_use_dense#30690 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#30701 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30704 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#30672_stored#30680, ##G_T#30672_stored#30777, ##G_T#30672_stored#30807, ##G_T#30672_stored#30837, ##G_T#30672_stored#30868, ##frontier#30661_alt#30749, ##frontier#30661_in_dense#30752, #G_T#30672, #G_stored#30677, #G_stored#30761, #G_stored#30791, #G_stored#30821, #G_stored#30852, #frontier#30661, #frontier_alt#30685, #frontier_use_dense#30690, #unvisited_alt#30701, #unvisited_in_dense#30704, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_bbcd25d4a2184ec180751de7ae20b9e3_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29)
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

function kernel_bbcd25d4a2184ec180751de7ae20b9e3(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v29)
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
    glam_results = kernel_bbcd25d4a2184ec180751de7ae20b9e3_scalars(v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, glam_s_v15, v16, glam_s_v17, v18, v19, v20, v21, glam_s_v22, glam_s_v23, v24, v25, v26, v27, v28, v29)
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

# block kernel 86
# arguments: ##frontier#30661_alt#30749 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#30672_stored#30680 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30777 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30807 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30837 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30868 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30661_in_dense#30752 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#30672 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30677 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30761 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30791 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30821 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30852 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30661 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30685 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_use_dense#30690 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#30701 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30704 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#30672_stored#30680, ##G_T#30672_stored#30777, ##G_T#30672_stored#30807, ##G_T#30672_stored#30837, ##G_T#30672_stored#30868, ##frontier#30661_alt#30749, ##frontier#30661_in_dense#30752, #G_T#30672, #G_stored#30677, #G_stored#30761, #G_stored#30791, #G_stored#30821, #G_stored#30852, #frontier#30661, #frontier_alt#30685, #frontier_use_dense#30690, #unvisited_alt#30701, #unvisited_in_dense#30704, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_bbcd25d4a2184ec180751de7ae20b9e3

# block kernel 87
# arguments: ##frontier#30661_stored#30693 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30661_stored#30694 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#30685_size#30691 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier_alt#30685_size#30692 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#30672_stored#30680 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30777 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30807 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30837 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30868 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30661_alt#30749 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30661_in_dense#30752 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#30672 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30677 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30761 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30791 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30821 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30852 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30661 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30685 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30701 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30704 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_est#30695 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_use_dense#30690 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30672_stored#30680, ##G_T#30672_stored#30777, ##G_T#30672_stored#30807, ##G_T#30672_stored#30837, ##G_T#30672_stored#30868, ##frontier#30661_alt#30749, ##frontier#30661_in_dense#30752, #G_T#30672, #G_stored#30677, #G_stored#30761, #G_stored#30791, #G_stored#30821, #G_stored#30852, #frontier#30661, #frontier_alt#30685, #frontier_use_dense#30690, #unvisited_alt#30701, #unvisited_in_dense#30704, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_a1e1f93b0cfc4e46bc2da63771a67d34

# block kernel 88
# arguments: #frontier#30661 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#30672_stored#30680 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30777 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30807 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30837 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30868 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30661_alt#30749 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30661_in_dense#30752 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#30672 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30677 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30761 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30791 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30821 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30852 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_alt#30701 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30704 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30685 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier_alt#30685_nnz_count#30689 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#30672_stored#30680, ##G_T#30672_stored#30777, ##G_T#30672_stored#30807, ##G_T#30672_stored#30837, ##G_T#30672_stored#30868, ##frontier#30661_alt#30749, ##frontier#30661_in_dense#30752, #G_T#30672, #G_stored#30677, #G_stored#30761, #G_stored#30791, #G_stored#30821, #G_stored#30852, #frontier#30661, #frontier_alt#30685, #unvisited_alt#30701, #unvisited_in_dense#30704, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ##frontier_alt#30685_nnz_count#30689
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
    Finch.@finch_kernel function kernel_6890bb0062444c80a248bba30f3e9ae2_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29)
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

function kernel_6890bb0062444c80a248bba30f3e9ae2(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v29)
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
    glam_results = kernel_6890bb0062444c80a248bba30f3e9ae2_scalars(v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, glam_s_v15, v16, v17, v18, v19, glam_s_v20, v21, glam_s_v22, v23, v24, v25, v26, glam_s_v27, v28, v29)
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

# block kernel 89
# arguments: ##frontier_alt#30685_stored#30696 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#30685_stored#30697 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#30685_size#30698 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier_alt#30685_size#30699 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#30672_stored#30680 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30777 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30807 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30837 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30868 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30661_alt#30749 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30661_in_dense#30752 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#30672 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30677 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30761 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30791 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30821 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30852 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30661 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30685 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30701 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30704 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_use_dense#30690 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_to_sparse#30700 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30672_stored#30680, ##G_T#30672_stored#30777, ##G_T#30672_stored#30807, ##G_T#30672_stored#30837, ##G_T#30672_stored#30868, ##frontier#30661_alt#30749, ##frontier#30661_in_dense#30752, #G_T#30672, #G_stored#30677, #G_stored#30761, #G_stored#30791, #G_stored#30821, #G_stored#30852, #frontier#30661, #frontier_alt#30685, #frontier_to_sparse#30700, #frontier_use_dense#30690, #unvisited_alt#30701, #unvisited_in_dense#30704, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_52fe667e34934eb1bb962da097778514

# block kernel 90
# arguments: #frontier_alt#30685 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#30672_stored#30680 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30777 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30807 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30837 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30868 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30661_alt#30749 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30661_in_dense#30752 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#30672 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30677 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30761 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30791 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30821 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30852 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30661 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_use_dense#30690 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#30701 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30704 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#30672_stored#30680, ##G_T#30672_stored#30777, ##G_T#30672_stored#30807, ##G_T#30672_stored#30837, ##G_T#30672_stored#30868, ##frontier#30661_alt#30749, ##frontier#30661_in_dense#30752, #G_T#30672, #G_stored#30677, #G_stored#30761, #G_stored#30791, #G_stored#30821, #G_stored#30852, #frontier#30661, #frontier_alt#30685, #frontier_use_dense#30690, #unvisited_alt#30701, #unvisited_in_dense#30704, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_feb0ac43f4664fb887190f2e0e2f0f9a_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29)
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

function kernel_feb0ac43f4664fb887190f2e0e2f0f9a(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v29)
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
    glam_results = kernel_feb0ac43f4664fb887190f2e0e2f0f9a_scalars(v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, glam_s_v15, v16, glam_s_v17, v18, v19, v20, v21, glam_s_v22, glam_s_v23, v24, v25, v26, v27, v28, v29)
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
# arguments: #frontier#30661 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#30672_stored#30680 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30777 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30807 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30837 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30868 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30661_alt#30749 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30661_in_dense#30752 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#30672 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30677 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30761 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30791 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30821 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30852 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#30685 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_use_dense#30690 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#30701 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30704 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#30672_stored#30680, ##G_T#30672_stored#30777, ##G_T#30672_stored#30807, ##G_T#30672_stored#30837, ##G_T#30672_stored#30868, ##frontier#30661_alt#30749, ##frontier#30661_in_dense#30752, #G_T#30672, #G_stored#30677, #G_stored#30761, #G_stored#30791, #G_stored#30821, #G_stored#30852, #frontier#30661, #frontier_alt#30685, #frontier_use_dense#30690, #unvisited_alt#30701, #unvisited_in_dense#30704, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_6f9a90d5cde74d3cb4a44fe7ec5db59b_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29)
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

function kernel_6f9a90d5cde74d3cb4a44fe7ec5db59b(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v29)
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
    glam_results = kernel_6f9a90d5cde74d3cb4a44fe7ec5db59b_scalars(v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, glam_s_v15, v16, glam_s_v17, v18, v19, v20, v21, glam_s_v22, glam_s_v23, v24, v25, v26, v27, v28, v29)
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

# block kernel 92
# arguments: #frontier_use_dense#30690 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#30672_stored#30680 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30777 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30807 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30837 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30868 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30661_alt#30749 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30661_in_dense#30752 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#30672 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30677 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30761 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30791 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30821 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30852 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30661 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30685 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30701 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30704 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_in_dense#30688 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30672_stored#30680, ##G_T#30672_stored#30777, ##G_T#30672_stored#30807, ##G_T#30672_stored#30837, ##G_T#30672_stored#30868, ##frontier#30661_alt#30749, ##frontier#30661_in_dense#30752, #G_T#30672, #G_stored#30677, #G_stored#30761, #G_stored#30791, #G_stored#30821, #G_stored#30852, #frontier#30661, #frontier_alt#30685, #frontier_in_dense#30688, #frontier_use_dense#30690, #unvisited_alt#30701, #unvisited_in_dense#30704, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_78672b1149e8421a9d0ec548e0695dfa_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28)
        v28 .= false
        v28[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v28,v0,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27
    end
end)

function kernel_78672b1149e8421a9d0ec548e0695dfa(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28)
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
    glam_results = kernel_78672b1149e8421a9d0ec548e0695dfa_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, v15, v16, glam_s_v17, v18, v19, v20, v21, glam_s_v22, v23, glam_s_v24, v25, v26, v27, glam_s_v28)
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

# block kernel 93
# arguments: #frontier_alt#30685 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#30672_stored#30680 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30777 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30807 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30837 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30868 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30661_alt#30749 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30661_in_dense#30752 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#30672 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30677 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30761 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30791 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30821 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30852 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30661 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_in_dense#30688 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#30701 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30704 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nonempty :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30672_stored#30680, ##G_T#30672_stored#30777, ##G_T#30672_stored#30807, ##G_T#30672_stored#30837, ##G_T#30672_stored#30868, ##frontier#30661_alt#30749, ##frontier#30661_in_dense#30752, #G_T#30672, #G_stored#30677, #G_stored#30761, #G_stored#30791, #G_stored#30821, #G_stored#30852, #frontier#30661, #frontier_alt#30685, #frontier_in_dense#30688, #unvisited_alt#30701, #unvisited_in_dense#30704, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_077bd9d355004d0a9523a860a41b420f_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30)
        v28 .= false
        for v56 = 1:v29
            for v57 = 1:v30
                v28[] |= (v0[v57,v56] > 0.0)
            end
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v0,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v28,v25,v26,v27
    end
end)

function kernel_077bd9d355004d0a9523a860a41b420f(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v29, v30)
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
    glam_results = kernel_077bd9d355004d0a9523a860a41b420f_scalars(v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, glam_s_v15, v16, glam_s_v17, v18, v19, v20, v21, glam_s_v22, v23, glam_s_v24, v25, v26, v27, glam_s_v28, v29, v30)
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

# block kernel 94
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#30672_stored#30680 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30777 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30807 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30837 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30672_stored#30868 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30661_alt#30749 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30661_in_dense#30752 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#30672 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30677 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30761 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30791 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30821 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30852 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30661 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30685 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_in_dense#30688 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#30701 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30704 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nonempty :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30672_stored#30680, ##G_T#30672_stored#30777, ##G_T#30672_stored#30807, ##G_T#30672_stored#30837, ##G_T#30672_stored#30868, ##frontier#30661_alt#30749, ##frontier#30661_in_dense#30752, #G_T#30672, #G_stored#30677, #G_stored#30761, #G_stored#30791, #G_stored#30821, #G_stored#30852, #frontier#30661, #frontier_alt#30685, #frontier_in_dense#30688, #unvisited_alt#30701, #unvisited_in_dense#30704, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_0ae2e543446c41fcb64f32b28e45075e_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30)
        v28 .= false
        for v56 = 1:v29
            for v57 = 1:v30
                v28[] |= (v0[v57,v56] > 0.0)
            end
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v0,v24,v28,v25,v26,v27
    end
end)

function kernel_0ae2e543446c41fcb64f32b28e45075e(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v29, v30)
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
    glam_results = kernel_0ae2e543446c41fcb64f32b28e45075e_scalars(v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, v15, glam_s_v16, v17, glam_s_v18, v19, v20, v21, v22, glam_s_v23, glam_s_v24, v25, v26, v27, glam_s_v28, v29, v30)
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

# block kernel 95
# arguments: #unvisited_in_dense#30704 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#30661_in_dense#30752 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_alt#30748 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#30661_in_dense#30752, #unvisited_in_alt#30748, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_3903e0a647bf43e597517d46ecc60b17_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v10 .= false
        v10[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v10,v2,v3,v4,v5,v6,v7,v8,v9
    end
end)

function kernel_3903e0a647bf43e597517d46ecc60b17(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{false, Bool}(glam_scalar_value(v1))
    glam_s_v6 = Finch.Scalar{0, Int64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0, Int64}(glam_scalar_value(v7))
    glam_s_v10 = Finch.Scalar{false, Bool}(glam_scalar_value(v10))
    glam_results = kernel_3903e0a647bf43e597517d46ecc60b17_scalars(glam_s_v0, glam_s_v1, v2, v3, v4, v5, glam_s_v6, glam_s_v7, v8, v9, glam_s_v10)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v10, glam_s_v10)
    return map(x -> x === glam_s_v10 ? v10 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 96
# arguments: bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #condition#30669 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #condition#30669, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_f603f749e38f43639abf98bf36224e4e_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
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

function kernel_f603f749e38f43639abf98bf36224e4e(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10)
    glam_s_v1 = Finch.Scalar{0, Int64}(glam_scalar_value(v1))
    glam_s_v5 = Finch.Scalar{0, Int64}(glam_scalar_value(v5))
    glam_s_v8 = Finch.Scalar{false, Bool}(glam_scalar_value(v8))
    glam_results = kernel_f603f749e38f43639abf98bf36224e4e_scalars(v0, glam_s_v1, v2, v3, v4, glam_s_v5, v6, v7, glam_s_v8, v9, v10)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v8, glam_s_v8)
    return map(x -> x === glam_s_v8 ? v8 : x === glam_s_v5 ? v5 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 97
# arguments: #W_alt#30876 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #condition#30669 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#30879 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #W_alt#30876, #W_in_dense#30879, #condition#30669, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_e3fad85b361543119799001294f5263b_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v10[] := false
        return v0,v10,v1,v2,v3,v4,v5,v6,v7,v8,v9
    end
end)

function kernel_e3fad85b361543119799001294f5263b(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10)
    glam_s_v1 = Finch.Scalar{false, Bool}(glam_scalar_value(v1))
    glam_s_v6 = Finch.Scalar{0, Int64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0, Int64}(glam_scalar_value(v7))
    glam_s_v10 = Finch.Scalar{false, Bool}(glam_scalar_value(v10))
    glam_results = kernel_e3fad85b361543119799001294f5263b_scalars(v0, glam_s_v1, v2, v3, v4, v5, glam_s_v6, glam_s_v7, v8, v9, glam_s_v10)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v10, glam_s_v10)
    return map(x -> x === glam_s_v10 ? v10 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 98
# arguments: #W_alt#30876 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#30879 :: FiberTensorFType(ElementLevelFType(fv=False)), #condition#30669 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#30892 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_in_dense#30895 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #W_alt#30876, #W_in_dense#30879, #condition#30669, #upd_alt#30892, #upd_in_dense#30895, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_f0d3242bb4574a32b578664a30a25286_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12[] := false
        return v0,v1,v2,v3,v12,v4,v5,v6,v7,v8,v9,v10,v11
    end
end)

function kernel_f0d3242bb4574a32b578664a30a25286(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12)
    glam_s_v1 = Finch.Scalar{false, Bool}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v12 = Finch.Scalar{false, Bool}(glam_scalar_value(v12))
    glam_results = kernel_f0d3242bb4574a32b578664a30a25286_scalars(v0, glam_s_v1, glam_s_v2, v3, v4, v5, v6, v7, glam_s_v8, glam_s_v9, v10, v11, glam_s_v12)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v12, glam_s_v12)
    return map(x -> x === glam_s_v12 ? v12 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 99
# arguments: d :: FiberTensorFType(ElementLevelFType(fv=0)), #H_slice#30655 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), #H_size#30656 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#30657 :: FiberTensorFType(ElementLevelFType(fv=0)), #W_alt#30876 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_alt#30892 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #init_arg#30670 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #H_size#30656, #H_size#30657, #H_slice#30655, #W_alt#30876, #upd_alt#30892, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_5b064b4ddc3445b4bb2c047878a5ab18_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v17,v18)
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

function kernel_5b064b4ddc3445b4bb2c047878a5ab18(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v17, v18)
    glam_s_v0 = Finch.Scalar{0, Int64}(glam_scalar_value(v0))
    glam_s_v3 = Finch.Scalar{0, Int64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0, Int64}(glam_scalar_value(v4))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_results = kernel_5b064b4ddc3445b4bb2c047878a5ab18_scalars(glam_s_v0, v1, v2, glam_s_v3, glam_s_v4, v5, v6, v7, v8, v9, glam_s_v10, v11, v12, glam_s_v13, v17, v18)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v13, glam_s_v13)
    return map(x -> x === glam_s_v13 ? v13 : x === glam_s_v10 ? v10 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 100
# arguments: ##H_slice#30655_stored#30884 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##H_slice#30655_stored#30885 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##W_alt#30876_size#30882 :: FiberTensorFType(ElementLevelFType(fv=0)), ##W_alt#30876_size#30883 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#30656 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#30657 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_slice#30655 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #W_alt#30876 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_alt#30892 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #W_est#30886 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #W_use_dense#30881 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #H_size#30656, #H_size#30657, #H_slice#30655, #W_alt#30876, #W_use_dense#30881, #upd_alt#30892, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_2bae81af249247438dd722c9f0f89c8c_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v17[] := min((v0[] * v1[]),(v2[] * v3[]))
        v18[] := (v17[] > (0.04 * (v2[] * v3[])))
        return v4,v5,v6,v7,v18,v8,v9,v10,v11,v12,v13,v14,v15,v16
    end
end)

function kernel_2bae81af249247438dd722c9f0f89c8c(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18)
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
    glam_results = kernel_2bae81af249247438dd722c9f0f89c8c_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, v7, v8, v9, v10, v11, v12, glam_s_v13, glam_s_v14, v15, v16, glam_s_v17, glam_s_v18)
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

# block kernel 101
# arguments: #H_slice#30655 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #H_size#30656 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#30657 :: FiberTensorFType(ElementLevelFType(fv=0)), #upd_alt#30892 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #W_alt#30876 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##W_alt#30876_nnz_count#30880 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #H_size#30656, #H_size#30657, #W_alt#30876, #upd_alt#30892, G, H, W, bc_update, d, nS0, paths, upd, ##W_alt#30876_nnz_count#30880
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
    Finch.@finch_kernel function kernel_7899d628b76f406db538b22a45e2e925_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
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

function kernel_7899d628b76f406db538b22a45e2e925(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15)
    glam_s_v3 = Finch.Scalar{0, Int64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0, Int64}(glam_scalar_value(v4))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_results = kernel_7899d628b76f406db538b22a45e2e925_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, v5, v6, v7, v8, glam_s_v9, glam_s_v10, v11, v12, glam_s_v13, v14, v15)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v13, glam_s_v13)
    return map(x -> x === glam_s_v13 ? v13 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 102
# arguments: ##W_alt#30876_stored#30887 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##W_alt#30876_stored#30888 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##W_alt#30876_size#30889 :: FiberTensorFType(ElementLevelFType(fv=0)), ##W_alt#30876_size#30890 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#30656 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#30657 :: FiberTensorFType(ElementLevelFType(fv=0)), #W_alt#30876 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_alt#30892 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #W_use_dense#30881 :: FiberTensorFType(ElementLevelFType(fv=False)), #W_to_sparse#30891 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #H_size#30656, #H_size#30657, #W_alt#30876, #W_to_sparse#30891, #W_use_dense#30881, #upd_alt#30892, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_f7edcb7e0553442cb813ec9b6eb0b00a_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v16[] := ((v0[] * v1[]) > (0.04 * (v2[] * v3[])))
        v17 .= false
        v17[] <<Finch.initwrite(false)>>= !(v16[])
        return v4,v5,v6,v17,v16,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

function kernel_f7edcb7e0553442cb813ec9b6eb0b00a(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17)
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
    glam_results = kernel_f7edcb7e0553442cb813ec9b6eb0b00a_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, v7, v8, v9, v10, v11, glam_s_v12, glam_s_v13, v14, v15, glam_s_v16, glam_s_v17)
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

# block kernel 103
# arguments: #W_alt#30876 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #H_size#30656 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#30657 :: FiberTensorFType(ElementLevelFType(fv=0)), #W_use_dense#30881 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#30892 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: #H_size#30656, #H_size#30657, #W_alt#30876, #W_use_dense#30881, #upd_alt#30892, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_293e07c8c3cb495f8ea2eda9dbb2365e_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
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

function kernel_293e07c8c3cb495f8ea2eda9dbb2365e(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14)
    glam_s_v1 = Finch.Scalar{0, Int64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_results = kernel_293e07c8c3cb495f8ea2eda9dbb2365e_scalars(v0, glam_s_v1, glam_s_v2, glam_s_v3, v4, v5, v6, v7, glam_s_v8, glam_s_v9, v10, v11, v12, v13, v14)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    return map(x -> x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 104
# arguments: #H_slice#30655 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #H_size#30656 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#30657 :: FiberTensorFType(ElementLevelFType(fv=0)), #W_alt#30876 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_use_dense#30881 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#30892 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: #H_size#30656, #H_size#30657, #W_alt#30876, #W_use_dense#30881, #upd_alt#30892, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_b16cb97044e14433b85eb5e3f6346384_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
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

function kernel_b16cb97044e14433b85eb5e3f6346384(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15)
    glam_s_v3 = Finch.Scalar{0, Int64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0, Int64}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_results = kernel_b16cb97044e14433b85eb5e3f6346384_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, v5, glam_s_v6, v7, v8, v9, glam_s_v10, glam_s_v11, v12, v13, v14, v15)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    return map(x -> x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v6 ? v6 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 105
# arguments: #W_use_dense#30881 :: FiberTensorFType(ElementLevelFType(fv=False)), #H_size#30656 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#30657 :: FiberTensorFType(ElementLevelFType(fv=0)), #W_alt#30876 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_alt#30892 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#30879 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #H_size#30656, #H_size#30657, #W_alt#30876, #W_in_dense#30879, #W_use_dense#30881, #upd_alt#30892, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_0eb08bcf51a849518e6deba013411de0_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v13,v0,v4,v5,v6,v7,v8,v9,v10,v11,v12
    end
end)

function kernel_0eb08bcf51a849518e6deba013411de0(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0, Int64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v13 = Finch.Scalar{false, Bool}(glam_scalar_value(v13))
    glam_results = kernel_0eb08bcf51a849518e6deba013411de0_scalars(glam_s_v0, glam_s_v1, glam_s_v2, v3, v4, v5, v6, v7, v8, glam_s_v9, glam_s_v10, v11, v12, glam_s_v13)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v13, glam_s_v13)
    return map(x -> x === glam_s_v13 ? v13 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 106
# arguments: d :: FiberTensorFType(ElementLevelFType(fv=0)), #H_slice#30658 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), #W_alt#30876 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#30879 :: FiberTensorFType(ElementLevelFType(fv=False)), #W_use_dense#30881 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#30892 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #init_arg#30671 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #H_slice#30658, #W_alt#30876, #W_in_dense#30879, #W_use_dense#30881, #upd_alt#30892, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_2f4bf1521ba04a10add6ccdf4d6d3869_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v17,v18)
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

function kernel_2f4bf1521ba04a10add6ccdf4d6d3869(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v17, v18)
    glam_s_v0 = Finch.Scalar{0, Int64}(glam_scalar_value(v0))
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_results = kernel_2f4bf1521ba04a10add6ccdf4d6d3869_scalars(glam_s_v0, v1, v2, v3, glam_s_v4, glam_s_v5, v6, v7, v8, v9, glam_s_v10, v11, v12, glam_s_v13, v17, v18)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v13, glam_s_v13)
    return map(x -> x === glam_s_v13 ? v13 : x === glam_s_v10 ? v10 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 107
# arguments: ##H_slice#30658_stored#30900 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##H_slice#30658_stored#30901 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##upd_alt#30892_size#30898 :: FiberTensorFType(ElementLevelFType(fv=0)), ##upd_alt#30892_size#30899 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_slice#30658 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #W_alt#30876 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#30879 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#30892 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_est#30902 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #upd_use_dense#30897 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #H_slice#30658, #W_alt#30876, #W_in_dense#30879, #upd_alt#30892, #upd_use_dense#30897, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_4e339e107f3f4546b5874d893f5baef5_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v16[] := min((v0[] * v1[]),(v2[] * v3[]))
        v17[] := (v16[] > (0.04 * (v2[] * v3[])))
        return v4,v5,v6,v7,v17,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

function kernel_4e339e107f3f4546b5874d893f5baef5(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0, Int64}(glam_scalar_value(v3))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_s_v16 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v16))
    glam_s_v17 = Finch.Scalar{false, Bool}(glam_scalar_value(v17))
    glam_results = kernel_4e339e107f3f4546b5874d893f5baef5_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, v4, v5, glam_s_v6, v7, v8, v9, v10, v11, glam_s_v12, glam_s_v13, v14, v15, glam_s_v16, glam_s_v17)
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

# block kernel 108
# arguments: #H_slice#30658 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #W_alt#30876 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#30879 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_alt#30892 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##upd_alt#30892_nnz_count#30896 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #W_alt#30876, #W_in_dense#30879, #upd_alt#30892, G, H, W, bc_update, d, nS0, paths, upd, ##upd_alt#30892_nnz_count#30896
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
    Finch.@finch_kernel function kernel_e892fcd939c0425eb15f2f6bc0c701fd_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v16)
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

function kernel_e892fcd939c0425eb15f2f6bc0c701fd(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v16)
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v7 = Finch.Scalar{0, Int64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_results = kernel_e892fcd939c0425eb15f2f6bc0c701fd_scalars(v0, v1, v2, glam_s_v3, v4, v5, v6, glam_s_v7, glam_s_v8, v9, v10, v11, glam_s_v12, v13, v14, v16)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v12, glam_s_v12)
    return map(x -> x === glam_s_v12 ? v12 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 109
# arguments: ##upd_alt#30892_stored#30903 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##upd_alt#30892_stored#30904 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##upd_alt#30892_size#30905 :: FiberTensorFType(ElementLevelFType(fv=0)), ##upd_alt#30892_size#30906 :: FiberTensorFType(ElementLevelFType(fv=0)), #W_alt#30876 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#30879 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#30892 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_use_dense#30897 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_to_sparse#30907 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #W_alt#30876, #W_in_dense#30879, #upd_alt#30892, #upd_to_sparse#30907, #upd_use_dense#30897, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_911ed59722de496d8133f73f6cd812e3_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v15[] := ((v0[] * v1[]) > (0.04 * (v2[] * v3[])))
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= !(v15[])
        return v4,v5,v6,v16,v15,v7,v8,v9,v10,v11,v12,v13,v14
    end
end)

function kernel_911ed59722de496d8133f73f6cd812e3(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0, Int64}(glam_scalar_value(v3))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_s_v15 = Finch.Scalar{false, Bool}(glam_scalar_value(v15))
    glam_s_v16 = Finch.Scalar{false, Bool}(glam_scalar_value(v16))
    glam_results = kernel_911ed59722de496d8133f73f6cd812e3_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, v4, glam_s_v5, v6, v7, v8, v9, v10, glam_s_v11, glam_s_v12, v13, v14, glam_s_v15, glam_s_v16)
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

# block kernel 110
# arguments: #upd_alt#30892 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_alt#30876 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#30879 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_use_dense#30897 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: #W_alt#30876, #W_in_dense#30879, #upd_alt#30892, #upd_use_dense#30897, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_06b6622d56d740f6a8c97e536ca658be_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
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

function kernel_06b6622d56d740f6a8c97e536ca658be(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_results = kernel_06b6622d56d740f6a8c97e536ca658be_scalars(v0, v1, glam_s_v2, glam_s_v3, v4, v5, v6, v7, glam_s_v8, glam_s_v9, v10, v11, v12, v13)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    return map(x -> x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 111
# arguments: #H_slice#30658 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #W_alt#30876 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#30879 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#30892 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_use_dense#30897 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: #W_alt#30876, #W_in_dense#30879, #upd_alt#30892, #upd_use_dense#30897, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_3ae5c32b384342669abbb668027e753f_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v16)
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

function kernel_3ae5c32b384342669abbb668027e753f(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v16)
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_results = kernel_3ae5c32b384342669abbb668027e753f_scalars(v0, v1, v2, glam_s_v3, v4, glam_s_v5, v6, v7, v8, glam_s_v9, glam_s_v10, v11, v12, v13, v14, v16)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    return map(x -> x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v5 ? v5 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 112
# arguments: #upd_use_dense#30897 :: FiberTensorFType(ElementLevelFType(fv=False)), #W_alt#30876 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#30879 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#30892 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_in_dense#30895 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #W_alt#30876, #W_in_dense#30879, #upd_alt#30892, #upd_in_dense#30895, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_629e61ced59b4985aca421cf5adff1fa_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v12,v4,v5,v6,v7,v8,v9,v10,v11
    end
end)

function kernel_629e61ced59b4985aca421cf5adff1fa(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v12 = Finch.Scalar{false, Bool}(glam_scalar_value(v12))
    glam_results = kernel_629e61ced59b4985aca421cf5adff1fa_scalars(glam_s_v0, v1, glam_s_v2, v3, v4, v5, v6, v7, glam_s_v8, glam_s_v9, v10, v11, glam_s_v12)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v12, glam_s_v12)
    return map(x -> x === glam_s_v12 ? v12 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v2 ? v2 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 113
# arguments: ##H_slice#30658_stored#30911 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##H_slice#30658_stored#30912 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##upd_alt#30892_size#30909 :: FiberTensorFType(ElementLevelFType(fv=0)), ##upd_alt#30892_size#30910 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_slice#30658 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #W_alt#30876 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#30879 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#30892 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_est#30913 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #upd_use_dense#30908 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #H_slice#30658, #W_alt#30876, #W_in_dense#30879, #upd_alt#30892, #upd_use_dense#30908, G, H, W, bc_update, d, nS0, paths, upd
# reuses kernel_4e339e107f3f4546b5874d893f5baef5

# block kernel 114
# arguments: #H_slice#30658 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #W_alt#30876 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#30879 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_alt#30892 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##upd_alt#30892_nnz_count#30896 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #W_alt#30876, #W_in_dense#30879, #upd_alt#30892, G, H, W, bc_update, d, nS0, paths, upd, ##upd_alt#30892_nnz_count#30896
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
    Finch.@finch_kernel function kernel_d07eb38a5dd546198370313d4f4e95b2_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v16)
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

function kernel_d07eb38a5dd546198370313d4f4e95b2(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v16)
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v7 = Finch.Scalar{0, Int64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_results = kernel_d07eb38a5dd546198370313d4f4e95b2_scalars(v0, v1, v2, v3, glam_s_v4, v5, v6, glam_s_v7, glam_s_v8, v9, v10, v11, glam_s_v12, v13, v14, v16)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v12, glam_s_v12)
    return map(x -> x === glam_s_v12 ? v12 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 115
# arguments: ##upd_alt#30892_stored#30914 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##upd_alt#30892_stored#30915 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##upd_alt#30892_size#30916 :: FiberTensorFType(ElementLevelFType(fv=0)), ##upd_alt#30892_size#30917 :: FiberTensorFType(ElementLevelFType(fv=0)), #W_alt#30876 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#30879 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#30892 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_use_dense#30908 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_to_sparse#30918 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #W_alt#30876, #W_in_dense#30879, #upd_alt#30892, #upd_to_sparse#30918, #upd_use_dense#30908, G, H, W, bc_update, d, nS0, paths, upd
# reuses kernel_911ed59722de496d8133f73f6cd812e3

# block kernel 116
# arguments: #upd_alt#30892 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_alt#30876 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#30879 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_use_dense#30908 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: #W_alt#30876, #W_in_dense#30879, #upd_alt#30892, #upd_use_dense#30908, G, H, W, bc_update, d, nS0, paths, upd
# reuses kernel_06b6622d56d740f6a8c97e536ca658be

# block kernel 117
# arguments: #H_slice#30658 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #W_alt#30876 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#30879 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#30892 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_use_dense#30908 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: #W_alt#30876, #W_in_dense#30879, #upd_alt#30892, #upd_use_dense#30908, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_a2c884e865574525873c895db9ce7072_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v16)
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

function kernel_a2c884e865574525873c895db9ce7072(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v16)
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_results = kernel_a2c884e865574525873c895db9ce7072_scalars(v0, v1, v2, v3, glam_s_v4, v5, glam_s_v6, v7, v8, glam_s_v9, glam_s_v10, v11, v12, v13, v14, v16)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    return map(x -> x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v6 ? v6 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 118
# arguments: #upd_use_dense#30908 :: FiberTensorFType(ElementLevelFType(fv=False)), #W_alt#30876 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#30879 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#30892 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_in_dense#30895 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #W_alt#30876, #W_in_dense#30879, #upd_alt#30892, #upd_in_dense#30895, G, H, W, bc_update, d, nS0, paths, upd
# reuses kernel_629e61ced59b4985aca421cf5adff1fa

# block kernel 119
# arguments: bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_alt#30892 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_alt#30876 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#30879 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_in_dense#30895 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: #W_alt#30876, #W_in_dense#30879, #upd_alt#30892, #upd_in_dense#30895, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_d23f71e733ee4edda348f9dd9d3b9b9d_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        for v29 = 1:v12
            for v30 = 1:v13
                v0[v30,v29] += (v1[v30,v29] * v2[v30,v29])
            end
        end
        return v3,v4,v1,v5,v6,v7,v8,v0,v9,v10,v2,v11
    end
end)

function kernel_d23f71e733ee4edda348f9dd9d3b9b9d(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13)
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_results = kernel_d23f71e733ee4edda348f9dd9d3b9b9d_scalars(v0, v1, v2, v3, glam_s_v4, glam_s_v5, v6, v7, v8, glam_s_v9, glam_s_v10, v11, v12, v13)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    return map(x -> x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 120
# arguments: bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_alt#30876 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#30879 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#30892 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_in_dense#30895 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #W_alt#30876, #W_in_dense#30879, #upd_alt#30892, #upd_in_dense#30895, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_dd1cdc6ff58e4e53a154aa0ddb23c39e_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        for v29 = 1:v12
            for v30 = 1:v13
                v0[v30,v29] += (v1[v30,v29] * v2[v30,v29])
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v0,v10,v11,v2,v1
    end
end)

function kernel_dd1cdc6ff58e4e53a154aa0ddb23c39e(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13)
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_results = kernel_dd1cdc6ff58e4e53a154aa0ddb23c39e_scalars(v0, v1, v2, v3, glam_s_v4, v5, glam_s_v6, v7, v8, v9, glam_s_v10, glam_s_v11, v12, v13)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    return map(x -> x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v6 ? v6 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 121
# arguments: d :: FiberTensorFType(ElementLevelFType(fv=0)), #W_alt#30876 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#30879 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#30892 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_in_dense#30895 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #d#30666 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#30669 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #W_alt#30876, #W_in_dense#30879, #condition#30669, #upd_alt#30892, #upd_in_dense#30895, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_0f63d298618b4a558414421e2fbdef8b_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v12[] := (v0[] - 1)
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= (v12[] > 2)
        return v1,v2,v13,v3,v4,v5,v6,v7,v8,v12,v9,v10,v11
    end
end)

function kernel_0f63d298618b4a558414421e2fbdef8b(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13)
    glam_s_v0 = Finch.Scalar{0, Int64}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{false, Bool}(glam_scalar_value(v13))
    glam_results = kernel_0f63d298618b4a558414421e2fbdef8b_scalars(glam_s_v0, v1, glam_s_v2, v3, glam_s_v4, v5, v6, v7, v8, glam_s_v9, v10, v11, glam_s_v12, glam_s_v13)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    return map(x -> x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v9 ? v9 : x === glam_s_v4 ? v4 : x === glam_s_v2 ? v2 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 122
# arguments: bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), centrality :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #centrality#30664 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0)))
# produces: centrality
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v1 = Finch.Scalar{0, Int64}(0)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v4 = 1
        v5 = 1
    Finch.@finch_kernel function kernel_4d150c0928f744a2b2175503eecc30d1_scalars(v0,v1,v2,v3,v4,v5)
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

function kernel_4d150c0928f744a2b2175503eecc30d1(v0, v1, v2, v3, v4, v5)
    glam_s_v1 = Finch.Scalar{0, Int64}(glam_scalar_value(v1))
    glam_results = kernel_4d150c0928f744a2b2175503eecc30d1_scalars(v0, glam_s_v1, v2, v3, v4, v5)
    glam_scalar_store!(v1, glam_s_v1)
    return map(x -> x === glam_s_v1 ? v1 : x, glam_results)
end

glam_alloc_1(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), d1 * d2)), d2, Finch.PlusOneVector(zeros(Int64, d1 + 1)), zeros(Bool, d1 * d2), Finch.PlusOneVector(Int64[])), d1))
const GLAM_POOL_1 = glam_pool(typeof(glam_alloc_1(1, 1)))
glam_alloc_2() = Finch.Tensor(Finch.ElementLevel(0, Vector{Int64}(undef, 1)))
const GLAM_POOL_2 = glam_pool(typeof(glam_alloc_2()))
glam_alloc_3() = Finch.Tensor(Finch.ElementLevel(false, Vector{Bool}(undef, 1)))
const GLAM_POOL_3 = glam_pool(typeof(glam_alloc_3()))
glam_alloc_4(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, fill(Bool(false), 0)), d2, Finch.PlusOneVector(zeros(Int64, d1 + 1)), Finch.PlusOneVector(Int64[])), d1))
const GLAM_POOL_4 = glam_pool(typeof(glam_alloc_4(1, 1)))
glam_alloc_5(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), d1 * d2)), d2, Finch.PlusOneVector(zeros(Int64, d1 + 1)), zeros(Bool, d1 * d2), Finch.PlusOneVector(Int64[])), d1))
const GLAM_POOL_5 = glam_pool(typeof(glam_alloc_5(1, 1)))
glam_alloc_6() = Finch.Tensor(Finch.ElementLevel(0.0, Vector{Float64}(undef, 1)))
const GLAM_POOL_6 = glam_pool(typeof(glam_alloc_6()))
glam_alloc_7(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Vector{Bool}(undef, d1 * d2)), d2), d1))
const GLAM_POOL_7 = glam_pool(typeof(glam_alloc_7(1, 1)))
glam_alloc_8(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Vector{Float64}(undef, d1 * d2)), d2), d1))
const GLAM_POOL_8 = glam_pool(typeof(glam_alloc_8(1, 1)))
glam_alloc_9(d1) = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Vector{Float64}(undef, d1)), d1))
const GLAM_POOL_9 = glam_pool(typeof(glam_alloc_9(1)))

function betweenness(G, S)
    local nS0, nG0, paths, H, unvisited, _unvisited_nnz_count_30705, bc_update, W, upd, frontier, d, nonempty, _init_arg_30662, _init_arg_30663, _frontier_30661, __G_T_30672_found_30919, _G_T_30672, __G_T_30672_staged_30971, _G_stored_30677, __G_T_30672_stored_30680, _init_arg_30686, _init_arg_30687, _frontier_alt_30685, __frontier_alt_30685_nnz_count_30689, _frontier_in_dense_30688, _init_arg_30702, _init_arg_30703, _unvisited_alt_30701, _unvisited_in_dense_30704, _init_arg_30750, _init_arg_30751, __frontier_30661_alt_30749, ___frontier_30661_alt_30749_nnz_count_30753, __frontier_30661_in_dense_30752, _G_stored_30761, __G_T_30672_stored_30777, _G_stored_30791, __G_T_30672_stored_30807, _G_stored_30821, __G_T_30672_stored_30837, _G_stored_30852, __G_T_30672_stored_30868, _init_arg_30668, _unvisited_size_30707, _unvisited_size_30708, _unvisited_stored_30709, _unvisited_stored_30710, _unvisited_est_30711, _unvisited_use_dense_30706, _unvisited_nnz_delta_31633, _unvisited_stored_30712, _unvisited_stored_30713, _unvisited_size_30714, _unvisited_size_30715, _unvisited_to_sparse_30716, _unvisited_size_30717, _unvisited_size_30718, __unvisited_alt_30701_stored_30719, __unvisited_alt_30701_stored_30720, _unvisited_est_30721, _unvisited_stored_30722, _unvisited_stored_30723, _unvisited_size_30724, _unvisited_size_30725, _unvisited_to_sparse_30726, _frontier_stored_30673, _unvisited_stored_30674, _frontier_stored_30675, _G_size_30676, _unvisited_stored_30678, __G_T_30672_size_30679, _frontier_size_30681, _push_pull_cost_30682, _push_pull_cost_30683, _push_pull_condition_30684, ___frontier_30661_alt_30749_size_30755, ___frontier_30661_alt_30749_size_30756, __frontier_alt_30685_size_30757, _unvisited_stored_30758, __frontier_alt_30685_size_30759, _G_size_30760, _unvisited_stored_30762, __frontier_30661_est_30763, __frontier_30661_use_dense_30754, ___frontier_30661_alt_30749_stored_30764, ___frontier_30661_alt_30749_stored_30765, ___frontier_30661_alt_30749_size_30766, ___frontier_30661_alt_30749_size_30767, __frontier_30661_to_sparse_30768, ___frontier_30661_alt_30749_size_30770, ___frontier_30661_alt_30749_size_30771, __frontier_alt_30685_size_30772, _unvisited_stored_30773, __G_T_30672_size_30774, _unvisited_stored_30775, __frontier_alt_30685_size_30776, __frontier_30661_est_30778, __frontier_30661_use_dense_30769, _short_circuit_33119, ___frontier_30661_alt_30749_stored_30779, ___frontier_30661_alt_30749_stored_30780, ___frontier_30661_alt_30749_size_30781, ___frontier_30661_alt_30749_size_30782, __frontier_30661_to_sparse_30783, _short_circuit_33206, ___frontier_30661_alt_30749_size_30785, ___frontier_30661_alt_30749_size_30786, __frontier_alt_30685_size_30787, __unvisited_alt_30701_size_30788, __frontier_alt_30685_size_30789, _G_size_30790, __unvisited_alt_30701_stored_30792, __frontier_30661_est_30793, __frontier_30661_use_dense_30784, ___frontier_30661_alt_30749_stored_30794, ___frontier_30661_alt_30749_stored_30795, ___frontier_30661_alt_30749_size_30796, ___frontier_30661_alt_30749_size_30797, __frontier_30661_to_sparse_30798, ___frontier_30661_alt_30749_size_30800, ___frontier_30661_alt_30749_size_30801, __frontier_alt_30685_size_30802, __unvisited_alt_30701_size_30803, __G_T_30672_size_30804, __unvisited_alt_30701_stored_30805, __frontier_alt_30685_size_30806, __frontier_30661_est_30808, __frontier_30661_use_dense_30799, _short_circuit_34270, ___frontier_30661_alt_30749_stored_30809, ___frontier_30661_alt_30749_stored_30810, ___frontier_30661_alt_30749_size_30811, ___frontier_30661_alt_30749_size_30812, __frontier_30661_to_sparse_30813, _short_circuit_34357, _unvisited_size_30728, _unvisited_size_30729, _unvisited_stored_30730, _unvisited_stored_30731, _unvisited_est_30732, _unvisited_use_dense_30727, _unvisited_nnz_delta_34871, _unvisited_stored_30733, _unvisited_stored_30734, _unvisited_size_30735, _unvisited_size_30736, _unvisited_to_sparse_30737, _unvisited_size_30738, _unvisited_size_30739, __unvisited_alt_30701_stored_30740, __unvisited_alt_30701_stored_30741, _unvisited_est_30742, _unvisited_stored_30743, _unvisited_stored_30744, _unvisited_size_30745, _unvisited_size_30746, _unvisited_to_sparse_30747, ___frontier_30661_alt_30749_size_30815, ___frontier_30661_alt_30749_size_30816, _frontier_stored_30817, _unvisited_stored_30818, _frontier_stored_30819, _G_size_30820, _unvisited_stored_30822, __frontier_30661_est_30823, __frontier_30661_use_dense_30814, ___frontier_30661_alt_30749_stored_30824, ___frontier_30661_alt_30749_stored_30825, ___frontier_30661_alt_30749_size_30826, ___frontier_30661_alt_30749_size_30827, __frontier_30661_to_sparse_30828, ___frontier_30661_alt_30749_size_30830, ___frontier_30661_alt_30749_size_30831, _frontier_stored_30832, _unvisited_stored_30833, __G_T_30672_size_30834, _unvisited_stored_30835, _frontier_stored_30836, _frontier_size_30838, __frontier_30661_est_30839, __frontier_30661_use_dense_30829, _short_circuit_36359, ___frontier_30661_alt_30749_stored_30840, ___frontier_30661_alt_30749_stored_30841, ___frontier_30661_alt_30749_size_30842, ___frontier_30661_alt_30749_size_30843, __frontier_30661_to_sparse_30844, _short_circuit_36446, ___frontier_30661_alt_30749_size_30846, ___frontier_30661_alt_30749_size_30847, _frontier_stored_30848, __unvisited_alt_30701_size_30849, _frontier_stored_30850, _G_size_30851, __unvisited_alt_30701_stored_30853, __frontier_30661_est_30854, __frontier_30661_use_dense_30845, ___frontier_30661_alt_30749_stored_30855, ___frontier_30661_alt_30749_stored_30856, ___frontier_30661_alt_30749_size_30857, ___frontier_30661_alt_30749_size_30858, __frontier_30661_to_sparse_30859, ___frontier_30661_alt_30749_size_30861, ___frontier_30661_alt_30749_size_30862, _frontier_stored_30863, __unvisited_alt_30701_size_30864, __G_T_30672_size_30865, __unvisited_alt_30701_stored_30866, _frontier_stored_30867, _frontier_size_30869, __frontier_30661_est_30870, __frontier_30661_use_dense_30860, _short_circuit_37512, ___frontier_30661_alt_30749_stored_30871, ___frontier_30661_alt_30749_stored_30872, ___frontier_30661_alt_30749_size_30873, ___frontier_30661_alt_30749_size_30874, __frontier_30661_to_sparse_30875, _short_circuit_37599, __frontier_alt_30685_size_30691, __frontier_alt_30685_size_30692, __frontier_30661_stored_30693, __frontier_30661_stored_30694, _frontier_est_30695, _frontier_use_dense_30690, __frontier_alt_30685_stored_30696, __frontier_alt_30685_stored_30697, __frontier_alt_30685_size_30698, __frontier_alt_30685_size_30699, _frontier_to_sparse_30700, _unvisited_in_alt_30748, _condition_30669, _init_arg_30877, _init_arg_30878, _W_alt_30876, __W_alt_30876_nnz_count_30880, _W_in_dense_30879, _init_arg_30893, _init_arg_30894, _upd_alt_30892, __upd_alt_30892_nnz_count_30896, _upd_in_dense_30895, _H_size_30656, _H_size_30657, _H_slice_30655, _init_arg_30670, __W_alt_30876_size_30882, __W_alt_30876_size_30883, __H_slice_30655_stored_30884, __H_slice_30655_stored_30885, _W_est_30886, _W_use_dense_30881, __W_alt_30876_stored_30887, __W_alt_30876_stored_30888, __W_alt_30876_size_30889, __W_alt_30876_size_30890, _W_to_sparse_30891, _H_slice_30658, _init_arg_30671, __upd_alt_30892_size_30898, __upd_alt_30892_size_30899, __H_slice_30658_stored_30900, __H_slice_30658_stored_30901, _upd_est_30902, _upd_use_dense_30897, __upd_alt_30892_stored_30903, __upd_alt_30892_stored_30904, __upd_alt_30892_size_30905, __upd_alt_30892_size_30906, _upd_to_sparse_30907, __upd_alt_30892_size_30909, __upd_alt_30892_size_30910, __H_slice_30658_stored_30911, __H_slice_30658_stored_30912, _upd_est_30913, _upd_use_dense_30908, __upd_alt_30892_stored_30914, __upd_alt_30892_stored_30915, __upd_alt_30892_size_30916, __upd_alt_30892_size_30917, _upd_to_sparse_30918, _d_30666, centrality, _centrality_30664
    glam_args = (G, S, )
    nS0 = glam_size(S, 0)
    nG0 = glam_size(G, 0)
    paths = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(nS0[]) * Int(nG0[]))), Int(nG0[])), Int(nS0[])))
    H = Finch.Tensor(Finch.SparseHashLevel{Int64}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, fill(Bool(false), 0)), Int(nG0[]), Finch.PlusOneVector(zeros(Int64, 0 * Int(nS0[]) + 1)), Finch.PlusOneVector(Int64[])), Int(nS0[])), Int(nG0[]), 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(zeros(Int64, 2)), UInt8[], Int64[], Tuple{Int64,Int64,UInt8}[], Int64[], zeros(Int, 1)))
    unvisited = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(nS0[]) * Int(nG0[]))), Int(nG0[])), Int(nS0[])))
    _unvisited_nnz_count_30705 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
    _unvisited_nnz_count_30705 = glam_release!(_unvisited_nnz_count_30705, glam_args)
    bc_update = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(nS0[]) * Int(nG0[]))), Int(nG0[])), Int(nS0[])))
    W = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(nS0[]) * Int(nG0[]))), Int(nG0[]), Finch.PlusOneVector(zeros(Int64, Int(nS0[]) + 1)), zeros(Bool, Int(nS0[]) * Int(nG0[])), Finch.PlusOneVector(Int64[])), Int(nS0[])))
    upd = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(nS0[]) * Int(nG0[]))), Int(nG0[]), Finch.PlusOneVector(zeros(Int64, Int(nS0[]) + 1)), zeros(Bool, Int(nS0[]) * Int(nG0[])), Finch.PlusOneVector(Int64[])), Int(nS0[])))
    nG0 = glam_release!(nG0, glam_args)
    frontier = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(S, 0), finch_size(S, 1), ))
    d = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    nonempty = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    _unvisited_nnz_count_30705 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    (G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, _unvisited_nnz_count_30705, ) = kernel_eee169715289438abaec219c316afddf(S, paths, unvisited, G, H, W, bc_update, nS0, upd, frontier, d, nonempty, _unvisited_nnz_count_30705, finch_size(S, 0), finch_size(S, 1), finch_size(unvisited, 0), finch_size(unvisited, 1))
    _init_arg_30662 = glam_size(frontier, 0)
    _init_arg_30663 = glam_size(frontier, 1)
    _frontier_30661 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(_init_arg_30662[]) * Int(_init_arg_30663[]))), Int(_init_arg_30663[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_30662[]) + 1)), zeros(Bool, Int(_init_arg_30662[]) * Int(_init_arg_30663[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_30662[])))
    _init_arg_30662 = glam_release!(_init_arg_30662, glam_args)
    _init_arg_30663 = glam_release!(_init_arg_30663, glam_args)
    __G_T_30672_found_30919 = glam_has_transpose(G, (1, 0,))
    if __G_T_30672_found_30919[]
        __G_T_30672_found_30919 = glam_release!(__G_T_30672_found_30919, glam_args)
        _G_T_30672 = glam_transpose(G, (1, 0,))
    else
        __G_T_30672_found_30919 = glam_release!(__G_T_30672_found_30919, glam_args)
        _G_T_30672 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(G, 1), finch_size(G, 0), ))
        __G_T_30672_staged_30971 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(G, 1), finch_size(G, 0), ))
        (_G_T_30672, _frontier_30661, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, ) = kernel_145d5e5bbeaf4b14a640eb8e48208c25(G, _frontier_30661, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, _G_T_30672, __G_T_30672_staged_30971, finch_size(G, 0), finch_size(G, 1), finch_size(__G_T_30672_staged_30971, 0), finch_size(__G_T_30672_staged_30971, 1))
        __G_T_30672_staged_30971 = glam_release!(__G_T_30672_staged_30971, glam_args)
    end
    _G_stored_30677 = glam_dimension_size(G, 1)
    __G_T_30672_stored_30680 = glam_dimension_size(_G_T_30672, 1)
    _init_arg_30686 = glam_size(frontier, 0)
    _init_arg_30687 = glam_size(frontier, 1)
    _frontier_alt_30685 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(_init_arg_30686[]) * Int(_init_arg_30687[]))), Int(_init_arg_30687[])), Int(_init_arg_30686[])))
    _init_arg_30686 = glam_release!(_init_arg_30686, glam_args)
    _init_arg_30687 = glam_release!(_init_arg_30687, glam_args)
    __frontier_alt_30685_nnz_count_30689 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
    _frontier_in_dense_30688 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (__G_T_30672_stored_30680, _G_T_30672, _G_stored_30677, _frontier_30661, _frontier_alt_30685, _frontier_in_dense_30688, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, ) = kernel_4570a7cf7cf3438fb9722d1b5bb1ae8d(__G_T_30672_stored_30680, _G_T_30672, _G_stored_30677, _frontier_30661, _frontier_alt_30685, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, _frontier_in_dense_30688)
    _init_arg_30702 = glam_size(unvisited, 0)
    _init_arg_30703 = glam_size(unvisited, 1)
    _unvisited_alt_30701 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_30702[]) * Int(_init_arg_30703[]))), Int(_init_arg_30703[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_30702[]) + 1)), zeros(Bool, Int(_init_arg_30702[]) * Int(_init_arg_30703[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_30702[])))
    _init_arg_30702 = glam_release!(_init_arg_30702, glam_args)
    _init_arg_30703 = glam_release!(_init_arg_30703, glam_args)
    _unvisited_in_dense_30704 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (__G_T_30672_stored_30680, _G_T_30672, _G_stored_30677, _frontier_30661, _frontier_alt_30685, _frontier_in_dense_30688, _unvisited_alt_30701, _unvisited_in_dense_30704, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, ) = kernel_550ee04d0cf24906941bf4aa1f414778(__G_T_30672_stored_30680, _G_T_30672, _G_stored_30677, _frontier_30661, _frontier_alt_30685, _frontier_in_dense_30688, _unvisited_alt_30701, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, _unvisited_in_dense_30704)
    _init_arg_30750 = glam_size(_frontier_30661, 0)
    _init_arg_30751 = glam_size(_frontier_30661, 1)
    __frontier_30661_alt_30749 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(_init_arg_30750[]) * Int(_init_arg_30751[]))), Int(_init_arg_30751[])), Int(_init_arg_30750[])))
    _init_arg_30750 = glam_release!(_init_arg_30750, glam_args)
    _init_arg_30751 = glam_release!(_init_arg_30751, glam_args)
    ___frontier_30661_alt_30749_nnz_count_30753 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
    __frontier_30661_in_dense_30752 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (__G_T_30672_stored_30680, __frontier_30661_alt_30749, __frontier_30661_in_dense_30752, _G_T_30672, _G_stored_30677, _frontier_30661, _frontier_alt_30685, _frontier_in_dense_30688, _unvisited_alt_30701, _unvisited_in_dense_30704, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, ) = kernel_da3d2f1e8dc54c30aa2a865a2bf7d083(__G_T_30672_stored_30680, __frontier_30661_alt_30749, _G_T_30672, _G_stored_30677, _frontier_30661, _frontier_alt_30685, _frontier_in_dense_30688, _unvisited_alt_30701, _unvisited_in_dense_30704, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, __frontier_30661_in_dense_30752)
    _G_stored_30761 = glam_dimension_size(G, 1)
    __G_T_30672_stored_30777 = glam_dimension_size(_G_T_30672, 1)
    _G_stored_30791 = glam_dimension_size(G, 1)
    __G_T_30672_stored_30807 = glam_dimension_size(_G_T_30672, 1)
    _G_stored_30821 = glam_dimension_size(G, 1)
    __G_T_30672_stored_30837 = glam_dimension_size(_G_T_30672, 1)
    _G_stored_30852 = glam_dimension_size(G, 1)
    __G_T_30672_stored_30868 = glam_dimension_size(_G_T_30672, 1)
    while nonempty[]
        nonempty = glam_release!(nonempty, glam_args)
        (__G_T_30672_stored_30680, __G_T_30672_stored_30777, __G_T_30672_stored_30807, __G_T_30672_stored_30837, __G_T_30672_stored_30868, __frontier_30661_alt_30749, _G_T_30672, _G_stored_30677, _G_stored_30761, _G_stored_30791, _G_stored_30821, _G_stored_30852, _frontier_30661, _frontier_alt_30685, _frontier_in_dense_30688, _unvisited_alt_30701, _unvisited_in_dense_30704, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_8d8017c18cdb445987df528e56d75479(d, __G_T_30672_stored_30680, __G_T_30672_stored_30777, __G_T_30672_stored_30807, __G_T_30672_stored_30837, __G_T_30672_stored_30868, __frontier_30661_alt_30749, _G_T_30672, _G_stored_30677, _G_stored_30761, _G_stored_30791, _G_stored_30821, _G_stored_30852, _frontier_30661, _frontier_alt_30685, _frontier_in_dense_30688, _unvisited_alt_30701, _unvisited_in_dense_30704, G, H, W, bc_update, frontier, nS0, paths, unvisited, upd)
        __frontier_30661_in_dense_30752 = glam_release!(__frontier_30661_in_dense_30752, glam_args)
        if _frontier_in_dense_30688[]
            _frontier_in_dense_30688 = glam_release!(_frontier_in_dense_30688, glam_args)
            _init_arg_30668 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (__G_T_30672_stored_30680, __G_T_30672_stored_30777, __G_T_30672_stored_30807, __G_T_30672_stored_30837, __G_T_30672_stored_30868, __frontier_30661_alt_30749, _G_T_30672, _G_stored_30677, _G_stored_30761, _G_stored_30791, _G_stored_30821, _G_stored_30852, _frontier_30661, _frontier_alt_30685, _unvisited_alt_30701, _unvisited_in_dense_30704, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_f6cbb92e2d4e489fa848d18a5ddde261(d, H, _frontier_alt_30685, __G_T_30672_stored_30680, __G_T_30672_stored_30777, __G_T_30672_stored_30807, __G_T_30672_stored_30837, __G_T_30672_stored_30868, __frontier_30661_alt_30749, _G_T_30672, _G_stored_30677, _G_stored_30761, _G_stored_30791, _G_stored_30821, _G_stored_30852, _frontier_30661, _unvisited_alt_30701, _unvisited_in_dense_30704, G, W, bc_update, frontier, nS0, paths, unvisited, upd, _init_arg_30668, finch_size(_frontier_alt_30685, 0), finch_size(_frontier_alt_30685, 1))
            _init_arg_30668 = glam_release!(_init_arg_30668, glam_args)
            if _unvisited_in_dense_30704[]
                _unvisited_in_dense_30704 = glam_release!(_unvisited_in_dense_30704, glam_args)
                _unvisited_size_30707 = glam_size(unvisited, 0)
                _unvisited_size_30708 = glam_size(unvisited, 1)
                _unvisited_stored_30709 = glam_nnz(unvisited, _unvisited_nnz_count_30705, 0)
                _unvisited_stored_30710 = glam_nnz(unvisited, _unvisited_nnz_count_30705, 1)
                _unvisited_est_30711 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                _unvisited_use_dense_30706 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_30672_stored_30680, __G_T_30672_stored_30777, __G_T_30672_stored_30807, __G_T_30672_stored_30837, __G_T_30672_stored_30868, __frontier_30661_alt_30749, _G_T_30672, _G_stored_30677, _G_stored_30761, _G_stored_30791, _G_stored_30821, _G_stored_30852, _frontier_30661, _frontier_alt_30685, _unvisited_alt_30701, _unvisited_use_dense_30706, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_ecac311955724d0697487a02ddc60aad(_unvisited_stored_30709, _unvisited_stored_30710, _unvisited_size_30707, _unvisited_size_30708, __G_T_30672_stored_30680, __G_T_30672_stored_30777, __G_T_30672_stored_30807, __G_T_30672_stored_30837, __G_T_30672_stored_30868, __frontier_30661_alt_30749, _G_T_30672, _G_stored_30677, _G_stored_30761, _G_stored_30791, _G_stored_30821, _G_stored_30852, _frontier_30661, _frontier_alt_30685, _unvisited_alt_30701, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_est_30711, _unvisited_use_dense_30706)
                _unvisited_est_30711 = glam_release!(_unvisited_est_30711, glam_args)
                _unvisited_size_30707 = glam_release!(_unvisited_size_30707, glam_args)
                _unvisited_size_30708 = glam_release!(_unvisited_size_30708, glam_args)
                _unvisited_stored_30709 = glam_release!(_unvisited_stored_30709, glam_args)
                _unvisited_stored_30710 = glam_release!(_unvisited_stored_30710, glam_args)
                if _unvisited_use_dense_30706[]
                    _unvisited_nnz_delta_31633 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_30672_stored_30680, __G_T_30672_stored_30777, __G_T_30672_stored_30807, __G_T_30672_stored_30837, __G_T_30672_stored_30868, __frontier_30661_alt_30749, _G_T_30672, _G_stored_30677, _G_stored_30761, _G_stored_30791, _G_stored_30821, _G_stored_30852, _frontier_30661, _frontier_alt_30685, _unvisited_alt_30701, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_nnz_count_30705, ) = kernel_fd9127565bc64265ab9f8784eb21968f(paths, _frontier_alt_30685, unvisited, __G_T_30672_stored_30680, __G_T_30672_stored_30777, __G_T_30672_stored_30807, __G_T_30672_stored_30837, __G_T_30672_stored_30868, __frontier_30661_alt_30749, _G_T_30672, _G_stored_30677, _G_stored_30761, _G_stored_30791, _G_stored_30821, _G_stored_30852, _frontier_30661, _unvisited_alt_30701, G, H, W, bc_update, d, frontier, nS0, upd, _unvisited_nnz_count_30705, _unvisited_nnz_delta_31633, finch_size(paths, 0), finch_size(paths, 1))
                    _unvisited_nnz_delta_31633 = glam_release!(_unvisited_nnz_delta_31633, glam_args)
                    _unvisited_use_dense_30706 = glam_release!(_unvisited_use_dense_30706, glam_args)
                    _unvisited_stored_30712 = glam_nnz(unvisited, _unvisited_nnz_count_30705, 0)
                    _unvisited_stored_30713 = glam_nnz(unvisited, _unvisited_nnz_count_30705, 1)
                    _unvisited_size_30714 = glam_size(unvisited, 0)
                    _unvisited_size_30715 = glam_size(unvisited, 1)
                    _unvisited_use_dense_30706 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _unvisited_to_sparse_30716 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_30672_stored_30680, __G_T_30672_stored_30777, __G_T_30672_stored_30807, __G_T_30672_stored_30837, __G_T_30672_stored_30868, __frontier_30661_alt_30749, _G_T_30672, _G_stored_30677, _G_stored_30761, _G_stored_30791, _G_stored_30821, _G_stored_30852, _frontier_30661, _frontier_alt_30685, _unvisited_alt_30701, _unvisited_to_sparse_30716, _unvisited_use_dense_30706, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_905dce36a30b484f908d62d156738f3f(_unvisited_stored_30712, _unvisited_stored_30713, _unvisited_size_30714, _unvisited_size_30715, __G_T_30672_stored_30680, __G_T_30672_stored_30777, __G_T_30672_stored_30807, __G_T_30672_stored_30837, __G_T_30672_stored_30868, __frontier_30661_alt_30749, _G_T_30672, _G_stored_30677, _G_stored_30761, _G_stored_30791, _G_stored_30821, _G_stored_30852, _frontier_30661, _frontier_alt_30685, _unvisited_alt_30701, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_use_dense_30706, _unvisited_to_sparse_30716)
                    _unvisited_size_30714 = glam_release!(_unvisited_size_30714, glam_args)
                    _unvisited_size_30715 = glam_release!(_unvisited_size_30715, glam_args)
                    _unvisited_stored_30712 = glam_release!(_unvisited_stored_30712, glam_args)
                    _unvisited_stored_30713 = glam_release!(_unvisited_stored_30713, glam_args)
                    if _unvisited_to_sparse_30716[]
                        _unvisited_to_sparse_30716 = glam_release!(_unvisited_to_sparse_30716, glam_args)
                        _unvisited_alt_30701 = glam_release!(_unvisited_alt_30701, glam_args)
                        _unvisited_alt_30701 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(unvisited, 0), finch_size(unvisited, 1), ))
                        (__G_T_30672_stored_30680, __G_T_30672_stored_30777, __G_T_30672_stored_30807, __G_T_30672_stored_30837, __G_T_30672_stored_30868, __frontier_30661_alt_30749, _G_T_30672, _G_stored_30677, _G_stored_30761, _G_stored_30791, _G_stored_30821, _G_stored_30852, _frontier_30661, _frontier_alt_30685, _unvisited_alt_30701, _unvisited_use_dense_30706, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_eb04776c34d343519e805cc74c418d52(unvisited, __G_T_30672_stored_30680, __G_T_30672_stored_30777, __G_T_30672_stored_30807, __G_T_30672_stored_30837, __G_T_30672_stored_30868, __frontier_30661_alt_30749, _G_T_30672, _G_stored_30677, _G_stored_30761, _G_stored_30791, _G_stored_30821, _G_stored_30852, _frontier_30661, _frontier_alt_30685, _unvisited_use_dense_30706, G, H, W, bc_update, d, frontier, nS0, paths, upd, _unvisited_alt_30701, finch_size(unvisited, 0), finch_size(unvisited, 1))
                    else
                        _unvisited_to_sparse_30716 = glam_release!(_unvisited_to_sparse_30716, glam_args)
                    end
                else
                    _unvisited_alt_30701 = glam_release!(_unvisited_alt_30701, glam_args)
                    _unvisited_alt_30701 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(paths, 0), finch_size(paths, 1), ))
                    (__G_T_30672_stored_30680, __G_T_30672_stored_30777, __G_T_30672_stored_30807, __G_T_30672_stored_30837, __G_T_30672_stored_30868, __frontier_30661_alt_30749, _G_T_30672, _G_stored_30677, _G_stored_30761, _G_stored_30791, _G_stored_30821, _G_stored_30852, _frontier_30661, _frontier_alt_30685, _unvisited_alt_30701, _unvisited_use_dense_30706, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_86c64e8862b24904b947da27b52a75cd(paths, _frontier_alt_30685, unvisited, __G_T_30672_stored_30680, __G_T_30672_stored_30777, __G_T_30672_stored_30807, __G_T_30672_stored_30837, __G_T_30672_stored_30868, __frontier_30661_alt_30749, _G_T_30672, _G_stored_30677, _G_stored_30761, _G_stored_30791, _G_stored_30821, _G_stored_30852, _frontier_30661, _unvisited_use_dense_30706, G, H, W, bc_update, d, frontier, nS0, upd, _unvisited_alt_30701, finch_size(paths, 0), finch_size(paths, 1))
                end
            else
                _unvisited_in_dense_30704 = glam_release!(_unvisited_in_dense_30704, glam_args)
                _unvisited_size_30717 = glam_size(unvisited, 0)
                _unvisited_size_30718 = glam_size(unvisited, 1)
                __unvisited_alt_30701_stored_30719 = glam_dimension_size(_unvisited_alt_30701, 0)
                __unvisited_alt_30701_stored_30720 = glam_dimension_size(_unvisited_alt_30701, 1)
                _unvisited_est_30721 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                _unvisited_use_dense_30706 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_30672_stored_30680, __G_T_30672_stored_30777, __G_T_30672_stored_30807, __G_T_30672_stored_30837, __G_T_30672_stored_30868, __frontier_30661_alt_30749, _G_T_30672, _G_stored_30677, _G_stored_30761, _G_stored_30791, _G_stored_30821, _G_stored_30852, _frontier_30661, _frontier_alt_30685, _unvisited_alt_30701, _unvisited_use_dense_30706, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_ecac311955724d0697487a02ddc60aad(__unvisited_alt_30701_stored_30719, __unvisited_alt_30701_stored_30720, _unvisited_size_30717, _unvisited_size_30718, __G_T_30672_stored_30680, __G_T_30672_stored_30777, __G_T_30672_stored_30807, __G_T_30672_stored_30837, __G_T_30672_stored_30868, __frontier_30661_alt_30749, _G_T_30672, _G_stored_30677, _G_stored_30761, _G_stored_30791, _G_stored_30821, _G_stored_30852, _frontier_30661, _frontier_alt_30685, _unvisited_alt_30701, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_est_30721, _unvisited_use_dense_30706)
                __unvisited_alt_30701_stored_30719 = glam_release!(__unvisited_alt_30701_stored_30719, glam_args)
                __unvisited_alt_30701_stored_30720 = glam_release!(__unvisited_alt_30701_stored_30720, glam_args)
                _unvisited_est_30721 = glam_release!(_unvisited_est_30721, glam_args)
                _unvisited_size_30717 = glam_release!(_unvisited_size_30717, glam_args)
                _unvisited_size_30718 = glam_release!(_unvisited_size_30718, glam_args)
                if _unvisited_use_dense_30706[]
                    _unvisited_nnz_count_30705 = glam_release!(_unvisited_nnz_count_30705, glam_args)
                    unvisited = glam_release!(unvisited, glam_args)
                    unvisited = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(paths, 0), finch_size(paths, 1), ))
                    _unvisited_nnz_count_30705 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_30672_stored_30680, __G_T_30672_stored_30777, __G_T_30672_stored_30807, __G_T_30672_stored_30837, __G_T_30672_stored_30868, __frontier_30661_alt_30749, _G_T_30672, _G_stored_30677, _G_stored_30761, _G_stored_30791, _G_stored_30821, _G_stored_30852, _frontier_30661, _frontier_alt_30685, _unvisited_alt_30701, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_nnz_count_30705, ) = kernel_7e6a48c966d5445586d1e9e190163247(paths, _frontier_alt_30685, _unvisited_alt_30701, __G_T_30672_stored_30680, __G_T_30672_stored_30777, __G_T_30672_stored_30807, __G_T_30672_stored_30837, __G_T_30672_stored_30868, __frontier_30661_alt_30749, _G_T_30672, _G_stored_30677, _G_stored_30761, _G_stored_30791, _G_stored_30821, _G_stored_30852, _frontier_30661, G, H, W, bc_update, d, frontier, nS0, upd, unvisited, _unvisited_nnz_count_30705, finch_size(paths, 0), finch_size(paths, 1))
                    _unvisited_use_dense_30706 = glam_release!(_unvisited_use_dense_30706, glam_args)
                    _unvisited_stored_30722 = glam_nnz(unvisited, _unvisited_nnz_count_30705, 0)
                    _unvisited_stored_30723 = glam_nnz(unvisited, _unvisited_nnz_count_30705, 1)
                    _unvisited_size_30724 = glam_size(unvisited, 0)
                    _unvisited_size_30725 = glam_size(unvisited, 1)
                    _unvisited_use_dense_30706 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _unvisited_to_sparse_30726 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_30672_stored_30680, __G_T_30672_stored_30777, __G_T_30672_stored_30807, __G_T_30672_stored_30837, __G_T_30672_stored_30868, __frontier_30661_alt_30749, _G_T_30672, _G_stored_30677, _G_stored_30761, _G_stored_30791, _G_stored_30821, _G_stored_30852, _frontier_30661, _frontier_alt_30685, _unvisited_alt_30701, _unvisited_to_sparse_30726, _unvisited_use_dense_30706, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_905dce36a30b484f908d62d156738f3f(_unvisited_stored_30722, _unvisited_stored_30723, _unvisited_size_30724, _unvisited_size_30725, __G_T_30672_stored_30680, __G_T_30672_stored_30777, __G_T_30672_stored_30807, __G_T_30672_stored_30837, __G_T_30672_stored_30868, __frontier_30661_alt_30749, _G_T_30672, _G_stored_30677, _G_stored_30761, _G_stored_30791, _G_stored_30821, _G_stored_30852, _frontier_30661, _frontier_alt_30685, _unvisited_alt_30701, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_use_dense_30706, _unvisited_to_sparse_30726)
                    _unvisited_size_30724 = glam_release!(_unvisited_size_30724, glam_args)
                    _unvisited_size_30725 = glam_release!(_unvisited_size_30725, glam_args)
                    _unvisited_stored_30722 = glam_release!(_unvisited_stored_30722, glam_args)
                    _unvisited_stored_30723 = glam_release!(_unvisited_stored_30723, glam_args)
                    if _unvisited_to_sparse_30726[]
                        _unvisited_to_sparse_30726 = glam_release!(_unvisited_to_sparse_30726, glam_args)
                        _unvisited_alt_30701 = glam_release!(_unvisited_alt_30701, glam_args)
                        _unvisited_alt_30701 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(unvisited, 0), finch_size(unvisited, 1), ))
                        (__G_T_30672_stored_30680, __G_T_30672_stored_30777, __G_T_30672_stored_30807, __G_T_30672_stored_30837, __G_T_30672_stored_30868, __frontier_30661_alt_30749, _G_T_30672, _G_stored_30677, _G_stored_30761, _G_stored_30791, _G_stored_30821, _G_stored_30852, _frontier_30661, _frontier_alt_30685, _unvisited_alt_30701, _unvisited_use_dense_30706, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_eb04776c34d343519e805cc74c418d52(unvisited, __G_T_30672_stored_30680, __G_T_30672_stored_30777, __G_T_30672_stored_30807, __G_T_30672_stored_30837, __G_T_30672_stored_30868, __frontier_30661_alt_30749, _G_T_30672, _G_stored_30677, _G_stored_30761, _G_stored_30791, _G_stored_30821, _G_stored_30852, _frontier_30661, _frontier_alt_30685, _unvisited_use_dense_30706, G, H, W, bc_update, d, frontier, nS0, paths, upd, _unvisited_alt_30701, finch_size(unvisited, 0), finch_size(unvisited, 1))
                    else
                        _unvisited_to_sparse_30726 = glam_release!(_unvisited_to_sparse_30726, glam_args)
                    end
                else
                    (__G_T_30672_stored_30680, __G_T_30672_stored_30777, __G_T_30672_stored_30807, __G_T_30672_stored_30837, __G_T_30672_stored_30868, __frontier_30661_alt_30749, _G_T_30672, _G_stored_30677, _G_stored_30761, _G_stored_30791, _G_stored_30821, _G_stored_30852, _frontier_30661, _frontier_alt_30685, _unvisited_alt_30701, _unvisited_use_dense_30706, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_219baa6572584084b85f8fd14b167cb4(paths, _frontier_alt_30685, _unvisited_alt_30701, __G_T_30672_stored_30680, __G_T_30672_stored_30777, __G_T_30672_stored_30807, __G_T_30672_stored_30837, __G_T_30672_stored_30868, __frontier_30661_alt_30749, _G_T_30672, _G_stored_30677, _G_stored_30761, _G_stored_30791, _G_stored_30821, _G_stored_30852, _frontier_30661, _unvisited_use_dense_30706, G, H, W, bc_update, d, frontier, nS0, unvisited, upd, finch_size(paths, 0), finch_size(paths, 1))
                end
            end
            _unvisited_in_dense_30704 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__G_T_30672_stored_30680, __G_T_30672_stored_30777, __G_T_30672_stored_30807, __G_T_30672_stored_30837, __G_T_30672_stored_30868, __frontier_30661_alt_30749, _G_T_30672, _G_stored_30677, _G_stored_30761, _G_stored_30791, _G_stored_30821, _G_stored_30852, _frontier_30661, _frontier_alt_30685, _unvisited_alt_30701, _unvisited_in_dense_30704, _unvisited_use_dense_30706, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_4cbae305c12f4f268a8f1969a850f834(_unvisited_use_dense_30706, __G_T_30672_stored_30680, __G_T_30672_stored_30777, __G_T_30672_stored_30807, __G_T_30672_stored_30837, __G_T_30672_stored_30868, __frontier_30661_alt_30749, _G_T_30672, _G_stored_30677, _G_stored_30761, _G_stored_30791, _G_stored_30821, _G_stored_30852, _frontier_30661, _frontier_alt_30685, _unvisited_alt_30701, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_in_dense_30704)
            _frontier_stored_30673 = glam_nnz(_frontier_alt_30685, __frontier_alt_30685_nnz_count_30689, 0)
            if _unvisited_use_dense_30706[]
                _unvisited_use_dense_30706 = glam_release!(_unvisited_use_dense_30706, glam_args)
                _unvisited_stored_30674 = glam_nnz(unvisited, _unvisited_nnz_count_30705, 0)
                _frontier_stored_30675 = glam_nnz(_frontier_alt_30685, __frontier_alt_30685_nnz_count_30689, 1)
                _G_size_30676 = glam_size(G, 0)
                _unvisited_stored_30678 = glam_nnz(unvisited, _unvisited_nnz_count_30705, 1)
                __G_T_30672_size_30679 = glam_size(_G_T_30672, 0)
                _frontier_size_30681 = glam_size(_frontier_alt_30685, 1)
                _push_pull_cost_30682 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                _push_pull_cost_30683 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                _push_pull_condition_30684 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_30672_stored_30680, __G_T_30672_stored_30777, __G_T_30672_stored_30807, __G_T_30672_stored_30837, __G_T_30672_stored_30868, __frontier_30661_alt_30749, _G_T_30672, _G_stored_30677, _G_stored_30761, _G_stored_30791, _G_stored_30821, _G_stored_30852, _frontier_30661, _frontier_alt_30685, _push_pull_condition_30684, _unvisited_alt_30701, _unvisited_in_dense_30704, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_9a350cd656e94599a269e90ea3eb4c08(_frontier_stored_30673, _unvisited_stored_30674, _frontier_stored_30675, _G_size_30676, _G_stored_30677, _unvisited_stored_30678, __G_T_30672_size_30679, __G_T_30672_stored_30680, _frontier_size_30681, __G_T_30672_stored_30777, __G_T_30672_stored_30807, __G_T_30672_stored_30837, __G_T_30672_stored_30868, __frontier_30661_alt_30749, _G_T_30672, _G_stored_30761, _G_stored_30791, _G_stored_30821, _G_stored_30852, _frontier_30661, _frontier_alt_30685, _unvisited_alt_30701, _unvisited_in_dense_30704, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _push_pull_cost_30682, _push_pull_cost_30683, _push_pull_condition_30684)
                __G_T_30672_size_30679 = glam_release!(__G_T_30672_size_30679, glam_args)
                _G_size_30676 = glam_release!(_G_size_30676, glam_args)
                _frontier_size_30681 = glam_release!(_frontier_size_30681, glam_args)
                _frontier_stored_30673 = glam_release!(_frontier_stored_30673, glam_args)
                _frontier_stored_30675 = glam_release!(_frontier_stored_30675, glam_args)
                _push_pull_cost_30682 = glam_release!(_push_pull_cost_30682, glam_args)
                _push_pull_cost_30683 = glam_release!(_push_pull_cost_30683, glam_args)
                _unvisited_stored_30674 = glam_release!(_unvisited_stored_30674, glam_args)
                _unvisited_stored_30678 = glam_release!(_unvisited_stored_30678, glam_args)
                if _push_pull_condition_30684[]
                    _push_pull_condition_30684 = glam_release!(_push_pull_condition_30684, glam_args)
                    ___frontier_30661_alt_30749_size_30755 = glam_size(__frontier_30661_alt_30749, 0)
                    ___frontier_30661_alt_30749_size_30756 = glam_size(__frontier_30661_alt_30749, 1)
                    __frontier_alt_30685_size_30757 = glam_size(_frontier_alt_30685, 0)
                    _unvisited_stored_30758 = glam_nnz(unvisited, _unvisited_nnz_count_30705, 0)
                    __frontier_alt_30685_size_30759 = glam_size(_frontier_alt_30685, 1)
                    _G_size_30760 = glam_size(G, 0)
                    _unvisited_stored_30762 = glam_nnz(unvisited, _unvisited_nnz_count_30705, 1)
                    __frontier_30661_est_30763 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    __frontier_30661_use_dense_30754 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_30672_stored_30680, __G_T_30672_stored_30777, __G_T_30672_stored_30807, __G_T_30672_stored_30837, __G_T_30672_stored_30868, __frontier_30661_alt_30749, __frontier_30661_use_dense_30754, _G_T_30672, _G_stored_30677, _G_stored_30761, _G_stored_30791, _G_stored_30821, _G_stored_30852, _frontier_30661, _frontier_alt_30685, _unvisited_alt_30701, _unvisited_in_dense_30704, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_d255692751714744a349ead5e43ed6c3(__frontier_alt_30685_size_30757, _unvisited_stored_30758, __frontier_alt_30685_size_30759, _G_size_30760, _G_stored_30761, _unvisited_stored_30762, ___frontier_30661_alt_30749_size_30755, ___frontier_30661_alt_30749_size_30756, __G_T_30672_stored_30680, __G_T_30672_stored_30777, __G_T_30672_stored_30807, __G_T_30672_stored_30837, __G_T_30672_stored_30868, __frontier_30661_alt_30749, _G_T_30672, _G_stored_30677, _G_stored_30791, _G_stored_30821, _G_stored_30852, _frontier_30661, _frontier_alt_30685, _unvisited_alt_30701, _unvisited_in_dense_30704, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_30661_est_30763, __frontier_30661_use_dense_30754)
                    ___frontier_30661_alt_30749_size_30755 = glam_release!(___frontier_30661_alt_30749_size_30755, glam_args)
                    ___frontier_30661_alt_30749_size_30756 = glam_release!(___frontier_30661_alt_30749_size_30756, glam_args)
                    __frontier_30661_est_30763 = glam_release!(__frontier_30661_est_30763, glam_args)
                    __frontier_alt_30685_size_30757 = glam_release!(__frontier_alt_30685_size_30757, glam_args)
                    __frontier_alt_30685_size_30759 = glam_release!(__frontier_alt_30685_size_30759, glam_args)
                    _G_size_30760 = glam_release!(_G_size_30760, glam_args)
                    _unvisited_stored_30758 = glam_release!(_unvisited_stored_30758, glam_args)
                    _unvisited_stored_30762 = glam_release!(_unvisited_stored_30762, glam_args)
                    if __frontier_30661_use_dense_30754[]
                        ___frontier_30661_alt_30749_nnz_count_30753 = glam_release!(___frontier_30661_alt_30749_nnz_count_30753, glam_args)
                        __frontier_30661_alt_30749 = glam_release!(__frontier_30661_alt_30749, glam_args)
                        __frontier_30661_alt_30749 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(_frontier_alt_30685, 0), finch_size(G, 1), ))
                        ___frontier_30661_alt_30749_nnz_count_30753 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (__G_T_30672_stored_30680, __G_T_30672_stored_30777, __G_T_30672_stored_30807, __G_T_30672_stored_30837, __G_T_30672_stored_30868, __frontier_30661_alt_30749, _G_T_30672, _G_stored_30677, _G_stored_30761, _G_stored_30791, _G_stored_30821, _G_stored_30852, _frontier_30661, _frontier_alt_30685, _unvisited_alt_30701, _unvisited_in_dense_30704, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ___frontier_30661_alt_30749_nnz_count_30753, ) = kernel_efddc7dd82b042d49c72dae770fd599a(_frontier_alt_30685, G, unvisited, __G_T_30672_stored_30680, __G_T_30672_stored_30777, __G_T_30672_stored_30807, __G_T_30672_stored_30837, __G_T_30672_stored_30868, _G_T_30672, _G_stored_30677, _G_stored_30761, _G_stored_30791, _G_stored_30821, _G_stored_30852, _frontier_30661, _unvisited_alt_30701, _unvisited_in_dense_30704, H, W, bc_update, d, frontier, nS0, paths, upd, __frontier_30661_alt_30749, ___frontier_30661_alt_30749_nnz_count_30753, finch_size(_frontier_alt_30685, 0), finch_size(_frontier_alt_30685, 1), finch_size(G, 1))
                        __frontier_30661_use_dense_30754 = glam_release!(__frontier_30661_use_dense_30754, glam_args)
                        ___frontier_30661_alt_30749_stored_30764 = glam_nnz(__frontier_30661_alt_30749, ___frontier_30661_alt_30749_nnz_count_30753, 0)
                        ___frontier_30661_alt_30749_stored_30765 = glam_nnz(__frontier_30661_alt_30749, ___frontier_30661_alt_30749_nnz_count_30753, 1)
                        ___frontier_30661_alt_30749_size_30766 = glam_size(__frontier_30661_alt_30749, 0)
                        ___frontier_30661_alt_30749_size_30767 = glam_size(__frontier_30661_alt_30749, 1)
                        __frontier_30661_use_dense_30754 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __frontier_30661_to_sparse_30768 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__G_T_30672_stored_30680, __G_T_30672_stored_30777, __G_T_30672_stored_30807, __G_T_30672_stored_30837, __G_T_30672_stored_30868, __frontier_30661_alt_30749, __frontier_30661_to_sparse_30768, __frontier_30661_use_dense_30754, _G_T_30672, _G_stored_30677, _G_stored_30761, _G_stored_30791, _G_stored_30821, _G_stored_30852, _frontier_30661, _frontier_alt_30685, _unvisited_alt_30701, _unvisited_in_dense_30704, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_51c1f070f6844d34be39cf101d068361(___frontier_30661_alt_30749_stored_30764, ___frontier_30661_alt_30749_stored_30765, ___frontier_30661_alt_30749_size_30766, ___frontier_30661_alt_30749_size_30767, __G_T_30672_stored_30680, __G_T_30672_stored_30777, __G_T_30672_stored_30807, __G_T_30672_stored_30837, __G_T_30672_stored_30868, __frontier_30661_alt_30749, _G_T_30672, _G_stored_30677, _G_stored_30761, _G_stored_30791, _G_stored_30821, _G_stored_30852, _frontier_30661, _frontier_alt_30685, _unvisited_alt_30701, _unvisited_in_dense_30704, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_30661_use_dense_30754, __frontier_30661_to_sparse_30768)
                        ___frontier_30661_alt_30749_size_30766 = glam_release!(___frontier_30661_alt_30749_size_30766, glam_args)
                        ___frontier_30661_alt_30749_size_30767 = glam_release!(___frontier_30661_alt_30749_size_30767, glam_args)
                        ___frontier_30661_alt_30749_stored_30764 = glam_release!(___frontier_30661_alt_30749_stored_30764, glam_args)
                        ___frontier_30661_alt_30749_stored_30765 = glam_release!(___frontier_30661_alt_30749_stored_30765, glam_args)
                        if __frontier_30661_to_sparse_30768[]
                            __frontier_30661_to_sparse_30768 = glam_release!(__frontier_30661_to_sparse_30768, glam_args)
                            _frontier_30661 = glam_release!(_frontier_30661, glam_args)
                            _frontier_30661 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_30661_alt_30749, 0), finch_size(__frontier_30661_alt_30749, 1), ))
                            (__G_T_30672_stored_30680, __G_T_30672_stored_30777, __G_T_30672_stored_30807, __G_T_30672_stored_30837, __G_T_30672_stored_30868, __frontier_30661_alt_30749, __frontier_30661_use_dense_30754, _G_T_30672, _G_stored_30677, _G_stored_30761, _G_stored_30791, _G_stored_30821, _G_stored_30852, _frontier_30661, _frontier_alt_30685, _unvisited_alt_30701, _unvisited_in_dense_30704, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_e8cf92b1851c44d5a3217fb92bb5f60a(__frontier_30661_alt_30749, __G_T_30672_stored_30680, __G_T_30672_stored_30777, __G_T_30672_stored_30807, __G_T_30672_stored_30837, __G_T_30672_stored_30868, __frontier_30661_use_dense_30754, _G_T_30672, _G_stored_30677, _G_stored_30761, _G_stored_30791, _G_stored_30821, _G_stored_30852, _frontier_alt_30685, _unvisited_alt_30701, _unvisited_in_dense_30704, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_30661, finch_size(__frontier_30661_alt_30749, 0), finch_size(__frontier_30661_alt_30749, 1))
                        else
                            __frontier_30661_to_sparse_30768 = glam_release!(__frontier_30661_to_sparse_30768, glam_args)
                        end
                    else
                        _frontier_30661 = glam_release!(_frontier_30661, glam_args)
                        _frontier_30661 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_frontier_alt_30685, 0), finch_size(G, 1), ))
                        (__G_T_30672_stored_30680, __G_T_30672_stored_30777, __G_T_30672_stored_30807, __G_T_30672_stored_30837, __G_T_30672_stored_30868, __frontier_30661_alt_30749, __frontier_30661_use_dense_30754, _G_T_30672, _G_stored_30677, _G_stored_30761, _G_stored_30791, _G_stored_30821, _G_stored_30852, _frontier_30661, _frontier_alt_30685, _unvisited_alt_30701, _unvisited_in_dense_30704, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_2d382b5a866040ebb2c9032714815fa0(_frontier_alt_30685, G, unvisited, __G_T_30672_stored_30680, __G_T_30672_stored_30777, __G_T_30672_stored_30807, __G_T_30672_stored_30837, __G_T_30672_stored_30868, __frontier_30661_alt_30749, __frontier_30661_use_dense_30754, _G_T_30672, _G_stored_30677, _G_stored_30761, _G_stored_30791, _G_stored_30821, _G_stored_30852, _unvisited_alt_30701, _unvisited_in_dense_30704, H, W, bc_update, d, frontier, nS0, paths, upd, _frontier_30661, finch_size(_frontier_alt_30685, 0), finch_size(_frontier_alt_30685, 1), finch_size(G, 1))
                    end
                    __frontier_30661_in_dense_30752 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_30672_stored_30680, __G_T_30672_stored_30777, __G_T_30672_stored_30807, __G_T_30672_stored_30837, __G_T_30672_stored_30868, __frontier_30661_alt_30749, __frontier_30661_in_dense_30752, _G_T_30672, _G_stored_30677, _G_stored_30761, _G_stored_30791, _G_stored_30821, _G_stored_30852, _frontier_30661, _frontier_alt_30685, _unvisited_alt_30701, _unvisited_in_dense_30704, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_02a713d8b44540cca80482f33a4d941d(__frontier_30661_use_dense_30754, __G_T_30672_stored_30680, __G_T_30672_stored_30777, __G_T_30672_stored_30807, __G_T_30672_stored_30837, __G_T_30672_stored_30868, __frontier_30661_alt_30749, _G_T_30672, _G_stored_30677, _G_stored_30761, _G_stored_30791, _G_stored_30821, _G_stored_30852, _frontier_30661, _frontier_alt_30685, _unvisited_alt_30701, _unvisited_in_dense_30704, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_30661_in_dense_30752)
                    __frontier_30661_use_dense_30754 = glam_release!(__frontier_30661_use_dense_30754, glam_args)
                else
                    _push_pull_condition_30684 = glam_release!(_push_pull_condition_30684, glam_args)
                    ___frontier_30661_alt_30749_size_30770 = glam_size(__frontier_30661_alt_30749, 0)
                    ___frontier_30661_alt_30749_size_30771 = glam_size(__frontier_30661_alt_30749, 1)
                    __frontier_alt_30685_size_30772 = glam_size(_frontier_alt_30685, 0)
                    _unvisited_stored_30773 = glam_nnz(unvisited, _unvisited_nnz_count_30705, 0)
                    __G_T_30672_size_30774 = glam_size(_G_T_30672, 0)
                    _unvisited_stored_30775 = glam_nnz(unvisited, _unvisited_nnz_count_30705, 1)
                    __frontier_alt_30685_size_30776 = glam_size(_frontier_alt_30685, 1)
                    __frontier_30661_est_30778 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    __frontier_30661_use_dense_30769 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_30672_stored_30680, __G_T_30672_stored_30777, __G_T_30672_stored_30807, __G_T_30672_stored_30837, __G_T_30672_stored_30868, __frontier_30661_alt_30749, __frontier_30661_use_dense_30769, _G_T_30672, _G_stored_30677, _G_stored_30761, _G_stored_30791, _G_stored_30821, _G_stored_30852, _frontier_30661, _frontier_alt_30685, _unvisited_alt_30701, _unvisited_in_dense_30704, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_0b54b9a8f2f6418d8b5a4f25206ce2ed(__frontier_alt_30685_size_30772, _unvisited_stored_30773, __G_T_30672_size_30774, _unvisited_stored_30775, __frontier_alt_30685_size_30776, __G_T_30672_stored_30777, ___frontier_30661_alt_30749_size_30770, ___frontier_30661_alt_30749_size_30771, __G_T_30672_stored_30680, __G_T_30672_stored_30807, __G_T_30672_stored_30837, __G_T_30672_stored_30868, __frontier_30661_alt_30749, _G_T_30672, _G_stored_30677, _G_stored_30761, _G_stored_30791, _G_stored_30821, _G_stored_30852, _frontier_30661, _frontier_alt_30685, _unvisited_alt_30701, _unvisited_in_dense_30704, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_30661_est_30778, __frontier_30661_use_dense_30769)
                    ___frontier_30661_alt_30749_size_30770 = glam_release!(___frontier_30661_alt_30749_size_30770, glam_args)
                    ___frontier_30661_alt_30749_size_30771 = glam_release!(___frontier_30661_alt_30749_size_30771, glam_args)
                    __G_T_30672_size_30774 = glam_release!(__G_T_30672_size_30774, glam_args)
                    __frontier_30661_est_30778 = glam_release!(__frontier_30661_est_30778, glam_args)
                    __frontier_alt_30685_size_30772 = glam_release!(__frontier_alt_30685_size_30772, glam_args)
                    __frontier_alt_30685_size_30776 = glam_release!(__frontier_alt_30685_size_30776, glam_args)
                    _unvisited_stored_30773 = glam_release!(_unvisited_stored_30773, glam_args)
                    _unvisited_stored_30775 = glam_release!(_unvisited_stored_30775, glam_args)
                    if __frontier_30661_use_dense_30769[]
                        ___frontier_30661_alt_30749_nnz_count_30753 = glam_release!(___frontier_30661_alt_30749_nnz_count_30753, glam_args)
                        __frontier_30661_alt_30749 = glam_release!(__frontier_30661_alt_30749, glam_args)
                        __frontier_30661_alt_30749 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(_frontier_alt_30685, 0), finch_size(_G_T_30672, 0), ))
                        ___frontier_30661_alt_30749_nnz_count_30753 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        _short_circuit_33119 = Finch.ShortCircuitScalar{0.0, Float64}()
                        (__G_T_30672_stored_30680, __G_T_30672_stored_30777, __G_T_30672_stored_30807, __G_T_30672_stored_30837, __G_T_30672_stored_30868, __frontier_30661_alt_30749, _G_T_30672, _G_stored_30677, _G_stored_30761, _G_stored_30791, _G_stored_30821, _G_stored_30852, _frontier_30661, _frontier_alt_30685, _unvisited_alt_30701, _unvisited_in_dense_30704, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ___frontier_30661_alt_30749_nnz_count_30753, ) = kernel_6089a90f0f694b3c9b6c0477e1e03bc2(_frontier_alt_30685, _G_T_30672, unvisited, __G_T_30672_stored_30680, __G_T_30672_stored_30777, __G_T_30672_stored_30807, __G_T_30672_stored_30837, __G_T_30672_stored_30868, _G_stored_30677, _G_stored_30761, _G_stored_30791, _G_stored_30821, _G_stored_30852, _frontier_30661, _unvisited_alt_30701, _unvisited_in_dense_30704, G, H, W, bc_update, d, frontier, nS0, paths, upd, __frontier_30661_alt_30749, ___frontier_30661_alt_30749_nnz_count_30753, _short_circuit_33119, finch_size(_frontier_alt_30685, 0), finch_size(_frontier_alt_30685, 1), finch_size(_G_T_30672, 0))
                        __frontier_30661_use_dense_30769 = glam_release!(__frontier_30661_use_dense_30769, glam_args)
                        _short_circuit_33119 = glam_release!(_short_circuit_33119, glam_args)
                        ___frontier_30661_alt_30749_stored_30779 = glam_nnz(__frontier_30661_alt_30749, ___frontier_30661_alt_30749_nnz_count_30753, 0)
                        ___frontier_30661_alt_30749_stored_30780 = glam_nnz(__frontier_30661_alt_30749, ___frontier_30661_alt_30749_nnz_count_30753, 1)
                        ___frontier_30661_alt_30749_size_30781 = glam_size(__frontier_30661_alt_30749, 0)
                        ___frontier_30661_alt_30749_size_30782 = glam_size(__frontier_30661_alt_30749, 1)
                        __frontier_30661_use_dense_30769 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __frontier_30661_to_sparse_30783 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__G_T_30672_stored_30680, __G_T_30672_stored_30777, __G_T_30672_stored_30807, __G_T_30672_stored_30837, __G_T_30672_stored_30868, __frontier_30661_alt_30749, __frontier_30661_to_sparse_30783, __frontier_30661_use_dense_30769, _G_T_30672, _G_stored_30677, _G_stored_30761, _G_stored_30791, _G_stored_30821, _G_stored_30852, _frontier_30661, _frontier_alt_30685, _unvisited_alt_30701, _unvisited_in_dense_30704, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_51c1f070f6844d34be39cf101d068361(___frontier_30661_alt_30749_stored_30779, ___frontier_30661_alt_30749_stored_30780, ___frontier_30661_alt_30749_size_30781, ___frontier_30661_alt_30749_size_30782, __G_T_30672_stored_30680, __G_T_30672_stored_30777, __G_T_30672_stored_30807, __G_T_30672_stored_30837, __G_T_30672_stored_30868, __frontier_30661_alt_30749, _G_T_30672, _G_stored_30677, _G_stored_30761, _G_stored_30791, _G_stored_30821, _G_stored_30852, _frontier_30661, _frontier_alt_30685, _unvisited_alt_30701, _unvisited_in_dense_30704, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_30661_use_dense_30769, __frontier_30661_to_sparse_30783)
                        ___frontier_30661_alt_30749_size_30781 = glam_release!(___frontier_30661_alt_30749_size_30781, glam_args)
                        ___frontier_30661_alt_30749_size_30782 = glam_release!(___frontier_30661_alt_30749_size_30782, glam_args)
                        ___frontier_30661_alt_30749_stored_30779 = glam_release!(___frontier_30661_alt_30749_stored_30779, glam_args)
                        ___frontier_30661_alt_30749_stored_30780 = glam_release!(___frontier_30661_alt_30749_stored_30780, glam_args)
                        if __frontier_30661_to_sparse_30783[]
                            __frontier_30661_to_sparse_30783 = glam_release!(__frontier_30661_to_sparse_30783, glam_args)
                            _frontier_30661 = glam_release!(_frontier_30661, glam_args)
                            _frontier_30661 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_30661_alt_30749, 0), finch_size(__frontier_30661_alt_30749, 1), ))
                            (__G_T_30672_stored_30680, __G_T_30672_stored_30777, __G_T_30672_stored_30807, __G_T_30672_stored_30837, __G_T_30672_stored_30868, __frontier_30661_alt_30749, __frontier_30661_use_dense_30769, _G_T_30672, _G_stored_30677, _G_stored_30761, _G_stored_30791, _G_stored_30821, _G_stored_30852, _frontier_30661, _frontier_alt_30685, _unvisited_alt_30701, _unvisited_in_dense_30704, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_e8cf92b1851c44d5a3217fb92bb5f60a(__frontier_30661_alt_30749, __G_T_30672_stored_30680, __G_T_30672_stored_30777, __G_T_30672_stored_30807, __G_T_30672_stored_30837, __G_T_30672_stored_30868, __frontier_30661_use_dense_30769, _G_T_30672, _G_stored_30677, _G_stored_30761, _G_stored_30791, _G_stored_30821, _G_stored_30852, _frontier_alt_30685, _unvisited_alt_30701, _unvisited_in_dense_30704, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_30661, finch_size(__frontier_30661_alt_30749, 0), finch_size(__frontier_30661_alt_30749, 1))
                        else
                            __frontier_30661_to_sparse_30783 = glam_release!(__frontier_30661_to_sparse_30783, glam_args)
                        end
                    else
                        _frontier_30661 = glam_release!(_frontier_30661, glam_args)
                        _frontier_30661 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_frontier_alt_30685, 0), finch_size(_G_T_30672, 0), ))
                        _short_circuit_33206 = Finch.ShortCircuitScalar{0.0, Float64}()
                        (__G_T_30672_stored_30680, __G_T_30672_stored_30777, __G_T_30672_stored_30807, __G_T_30672_stored_30837, __G_T_30672_stored_30868, __frontier_30661_alt_30749, __frontier_30661_use_dense_30769, _G_T_30672, _G_stored_30677, _G_stored_30761, _G_stored_30791, _G_stored_30821, _G_stored_30852, _frontier_30661, _frontier_alt_30685, _unvisited_alt_30701, _unvisited_in_dense_30704, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_4f02468112ea4284a19ac21141a7df95(_frontier_alt_30685, _G_T_30672, unvisited, __G_T_30672_stored_30680, __G_T_30672_stored_30777, __G_T_30672_stored_30807, __G_T_30672_stored_30837, __G_T_30672_stored_30868, __frontier_30661_alt_30749, __frontier_30661_use_dense_30769, _G_stored_30677, _G_stored_30761, _G_stored_30791, _G_stored_30821, _G_stored_30852, _unvisited_alt_30701, _unvisited_in_dense_30704, G, H, W, bc_update, d, frontier, nS0, paths, upd, _frontier_30661, _short_circuit_33206, finch_size(_frontier_alt_30685, 0), finch_size(_frontier_alt_30685, 1), finch_size(_G_T_30672, 0))
                        _short_circuit_33206 = glam_release!(_short_circuit_33206, glam_args)
                    end
                    __frontier_30661_in_dense_30752 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_30672_stored_30680, __G_T_30672_stored_30777, __G_T_30672_stored_30807, __G_T_30672_stored_30837, __G_T_30672_stored_30868, __frontier_30661_alt_30749, __frontier_30661_in_dense_30752, _G_T_30672, _G_stored_30677, _G_stored_30761, _G_stored_30791, _G_stored_30821, _G_stored_30852, _frontier_30661, _frontier_alt_30685, _unvisited_alt_30701, _unvisited_in_dense_30704, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_02a713d8b44540cca80482f33a4d941d(__frontier_30661_use_dense_30769, __G_T_30672_stored_30680, __G_T_30672_stored_30777, __G_T_30672_stored_30807, __G_T_30672_stored_30837, __G_T_30672_stored_30868, __frontier_30661_alt_30749, _G_T_30672, _G_stored_30677, _G_stored_30761, _G_stored_30791, _G_stored_30821, _G_stored_30852, _frontier_30661, _frontier_alt_30685, _unvisited_alt_30701, _unvisited_in_dense_30704, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_30661_in_dense_30752)
                    __frontier_30661_use_dense_30769 = glam_release!(__frontier_30661_use_dense_30769, glam_args)
                end
            else
                _unvisited_use_dense_30706 = glam_release!(_unvisited_use_dense_30706, glam_args)
                _unvisited_stored_30674 = glam_dimension_size(_unvisited_alt_30701, 0)
                _frontier_stored_30675 = glam_nnz(_frontier_alt_30685, __frontier_alt_30685_nnz_count_30689, 1)
                _G_size_30676 = glam_size(G, 0)
                _unvisited_stored_30678 = glam_dimension_size(_unvisited_alt_30701, 1)
                __G_T_30672_size_30679 = glam_size(_G_T_30672, 0)
                _frontier_size_30681 = glam_size(_frontier_alt_30685, 1)
                _push_pull_cost_30682 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                _push_pull_cost_30683 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                _push_pull_condition_30684 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_30672_stored_30680, __G_T_30672_stored_30777, __G_T_30672_stored_30807, __G_T_30672_stored_30837, __G_T_30672_stored_30868, __frontier_30661_alt_30749, _G_T_30672, _G_stored_30677, _G_stored_30761, _G_stored_30791, _G_stored_30821, _G_stored_30852, _frontier_30661, _frontier_alt_30685, _push_pull_condition_30684, _unvisited_alt_30701, _unvisited_in_dense_30704, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_9a350cd656e94599a269e90ea3eb4c08(_frontier_stored_30673, _unvisited_stored_30674, _frontier_stored_30675, _G_size_30676, _G_stored_30677, _unvisited_stored_30678, __G_T_30672_size_30679, __G_T_30672_stored_30680, _frontier_size_30681, __G_T_30672_stored_30777, __G_T_30672_stored_30807, __G_T_30672_stored_30837, __G_T_30672_stored_30868, __frontier_30661_alt_30749, _G_T_30672, _G_stored_30761, _G_stored_30791, _G_stored_30821, _G_stored_30852, _frontier_30661, _frontier_alt_30685, _unvisited_alt_30701, _unvisited_in_dense_30704, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _push_pull_cost_30682, _push_pull_cost_30683, _push_pull_condition_30684)
                __G_T_30672_size_30679 = glam_release!(__G_T_30672_size_30679, glam_args)
                _G_size_30676 = glam_release!(_G_size_30676, glam_args)
                _frontier_size_30681 = glam_release!(_frontier_size_30681, glam_args)
                _frontier_stored_30673 = glam_release!(_frontier_stored_30673, glam_args)
                _frontier_stored_30675 = glam_release!(_frontier_stored_30675, glam_args)
                _push_pull_cost_30682 = glam_release!(_push_pull_cost_30682, glam_args)
                _push_pull_cost_30683 = glam_release!(_push_pull_cost_30683, glam_args)
                _unvisited_stored_30674 = glam_release!(_unvisited_stored_30674, glam_args)
                _unvisited_stored_30678 = glam_release!(_unvisited_stored_30678, glam_args)
                if _push_pull_condition_30684[]
                    _push_pull_condition_30684 = glam_release!(_push_pull_condition_30684, glam_args)
                    ___frontier_30661_alt_30749_size_30785 = glam_size(__frontier_30661_alt_30749, 0)
                    ___frontier_30661_alt_30749_size_30786 = glam_size(__frontier_30661_alt_30749, 1)
                    __frontier_alt_30685_size_30787 = glam_size(_frontier_alt_30685, 0)
                    __unvisited_alt_30701_size_30788 = glam_size(_unvisited_alt_30701, 0)
                    __frontier_alt_30685_size_30789 = glam_size(_frontier_alt_30685, 1)
                    _G_size_30790 = glam_size(G, 0)
                    __unvisited_alt_30701_stored_30792 = glam_dimension_size(_unvisited_alt_30701, 1)
                    __frontier_30661_est_30793 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    __frontier_30661_use_dense_30784 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_30672_stored_30680, __G_T_30672_stored_30777, __G_T_30672_stored_30807, __G_T_30672_stored_30837, __G_T_30672_stored_30868, __frontier_30661_alt_30749, __frontier_30661_use_dense_30784, _G_T_30672, _G_stored_30677, _G_stored_30761, _G_stored_30791, _G_stored_30821, _G_stored_30852, _frontier_30661, _frontier_alt_30685, _unvisited_alt_30701, _unvisited_in_dense_30704, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_8a1cb9d6e87b4fb2a712ccb80de79414(__frontier_alt_30685_size_30787, __unvisited_alt_30701_size_30788, __frontier_alt_30685_size_30789, _G_size_30790, _G_stored_30791, __unvisited_alt_30701_stored_30792, ___frontier_30661_alt_30749_size_30785, ___frontier_30661_alt_30749_size_30786, __G_T_30672_stored_30680, __G_T_30672_stored_30777, __G_T_30672_stored_30807, __G_T_30672_stored_30837, __G_T_30672_stored_30868, __frontier_30661_alt_30749, _G_T_30672, _G_stored_30677, _G_stored_30761, _G_stored_30821, _G_stored_30852, _frontier_30661, _frontier_alt_30685, _unvisited_alt_30701, _unvisited_in_dense_30704, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_30661_est_30793, __frontier_30661_use_dense_30784)
                    ___frontier_30661_alt_30749_size_30785 = glam_release!(___frontier_30661_alt_30749_size_30785, glam_args)
                    ___frontier_30661_alt_30749_size_30786 = glam_release!(___frontier_30661_alt_30749_size_30786, glam_args)
                    __frontier_30661_est_30793 = glam_release!(__frontier_30661_est_30793, glam_args)
                    __frontier_alt_30685_size_30787 = glam_release!(__frontier_alt_30685_size_30787, glam_args)
                    __frontier_alt_30685_size_30789 = glam_release!(__frontier_alt_30685_size_30789, glam_args)
                    __unvisited_alt_30701_size_30788 = glam_release!(__unvisited_alt_30701_size_30788, glam_args)
                    __unvisited_alt_30701_stored_30792 = glam_release!(__unvisited_alt_30701_stored_30792, glam_args)
                    _G_size_30790 = glam_release!(_G_size_30790, glam_args)
                    if __frontier_30661_use_dense_30784[]
                        ___frontier_30661_alt_30749_nnz_count_30753 = glam_release!(___frontier_30661_alt_30749_nnz_count_30753, glam_args)
                        __frontier_30661_alt_30749 = glam_release!(__frontier_30661_alt_30749, glam_args)
                        __frontier_30661_alt_30749 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(_frontier_alt_30685, 0), finch_size(G, 1), ))
                        ___frontier_30661_alt_30749_nnz_count_30753 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (__G_T_30672_stored_30680, __G_T_30672_stored_30777, __G_T_30672_stored_30807, __G_T_30672_stored_30837, __G_T_30672_stored_30868, __frontier_30661_alt_30749, _G_T_30672, _G_stored_30677, _G_stored_30761, _G_stored_30791, _G_stored_30821, _G_stored_30852, _frontier_30661, _frontier_alt_30685, _unvisited_alt_30701, _unvisited_in_dense_30704, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ___frontier_30661_alt_30749_nnz_count_30753, ) = kernel_f3e5b3af7e1c44db805b50871d56dd72(_frontier_alt_30685, G, _unvisited_alt_30701, __G_T_30672_stored_30680, __G_T_30672_stored_30777, __G_T_30672_stored_30807, __G_T_30672_stored_30837, __G_T_30672_stored_30868, _G_T_30672, _G_stored_30677, _G_stored_30761, _G_stored_30791, _G_stored_30821, _G_stored_30852, _frontier_30661, _unvisited_in_dense_30704, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_30661_alt_30749, ___frontier_30661_alt_30749_nnz_count_30753, finch_size(_frontier_alt_30685, 0), finch_size(_frontier_alt_30685, 1), finch_size(G, 1))
                        __frontier_30661_use_dense_30784 = glam_release!(__frontier_30661_use_dense_30784, glam_args)
                        ___frontier_30661_alt_30749_stored_30794 = glam_nnz(__frontier_30661_alt_30749, ___frontier_30661_alt_30749_nnz_count_30753, 0)
                        ___frontier_30661_alt_30749_stored_30795 = glam_nnz(__frontier_30661_alt_30749, ___frontier_30661_alt_30749_nnz_count_30753, 1)
                        ___frontier_30661_alt_30749_size_30796 = glam_size(__frontier_30661_alt_30749, 0)
                        ___frontier_30661_alt_30749_size_30797 = glam_size(__frontier_30661_alt_30749, 1)
                        __frontier_30661_use_dense_30784 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __frontier_30661_to_sparse_30798 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__G_T_30672_stored_30680, __G_T_30672_stored_30777, __G_T_30672_stored_30807, __G_T_30672_stored_30837, __G_T_30672_stored_30868, __frontier_30661_alt_30749, __frontier_30661_to_sparse_30798, __frontier_30661_use_dense_30784, _G_T_30672, _G_stored_30677, _G_stored_30761, _G_stored_30791, _G_stored_30821, _G_stored_30852, _frontier_30661, _frontier_alt_30685, _unvisited_alt_30701, _unvisited_in_dense_30704, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_51c1f070f6844d34be39cf101d068361(___frontier_30661_alt_30749_stored_30794, ___frontier_30661_alt_30749_stored_30795, ___frontier_30661_alt_30749_size_30796, ___frontier_30661_alt_30749_size_30797, __G_T_30672_stored_30680, __G_T_30672_stored_30777, __G_T_30672_stored_30807, __G_T_30672_stored_30837, __G_T_30672_stored_30868, __frontier_30661_alt_30749, _G_T_30672, _G_stored_30677, _G_stored_30761, _G_stored_30791, _G_stored_30821, _G_stored_30852, _frontier_30661, _frontier_alt_30685, _unvisited_alt_30701, _unvisited_in_dense_30704, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_30661_use_dense_30784, __frontier_30661_to_sparse_30798)
                        ___frontier_30661_alt_30749_size_30796 = glam_release!(___frontier_30661_alt_30749_size_30796, glam_args)
                        ___frontier_30661_alt_30749_size_30797 = glam_release!(___frontier_30661_alt_30749_size_30797, glam_args)
                        ___frontier_30661_alt_30749_stored_30794 = glam_release!(___frontier_30661_alt_30749_stored_30794, glam_args)
                        ___frontier_30661_alt_30749_stored_30795 = glam_release!(___frontier_30661_alt_30749_stored_30795, glam_args)
                        if __frontier_30661_to_sparse_30798[]
                            __frontier_30661_to_sparse_30798 = glam_release!(__frontier_30661_to_sparse_30798, glam_args)
                            _frontier_30661 = glam_release!(_frontier_30661, glam_args)
                            _frontier_30661 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_30661_alt_30749, 0), finch_size(__frontier_30661_alt_30749, 1), ))
                            (__G_T_30672_stored_30680, __G_T_30672_stored_30777, __G_T_30672_stored_30807, __G_T_30672_stored_30837, __G_T_30672_stored_30868, __frontier_30661_alt_30749, __frontier_30661_use_dense_30784, _G_T_30672, _G_stored_30677, _G_stored_30761, _G_stored_30791, _G_stored_30821, _G_stored_30852, _frontier_30661, _frontier_alt_30685, _unvisited_alt_30701, _unvisited_in_dense_30704, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_e8cf92b1851c44d5a3217fb92bb5f60a(__frontier_30661_alt_30749, __G_T_30672_stored_30680, __G_T_30672_stored_30777, __G_T_30672_stored_30807, __G_T_30672_stored_30837, __G_T_30672_stored_30868, __frontier_30661_use_dense_30784, _G_T_30672, _G_stored_30677, _G_stored_30761, _G_stored_30791, _G_stored_30821, _G_stored_30852, _frontier_alt_30685, _unvisited_alt_30701, _unvisited_in_dense_30704, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_30661, finch_size(__frontier_30661_alt_30749, 0), finch_size(__frontier_30661_alt_30749, 1))
                        else
                            __frontier_30661_to_sparse_30798 = glam_release!(__frontier_30661_to_sparse_30798, glam_args)
                        end
                    else
                        _frontier_30661 = glam_release!(_frontier_30661, glam_args)
                        _frontier_30661 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_frontier_alt_30685, 0), finch_size(G, 1), ))
                        (__G_T_30672_stored_30680, __G_T_30672_stored_30777, __G_T_30672_stored_30807, __G_T_30672_stored_30837, __G_T_30672_stored_30868, __frontier_30661_alt_30749, __frontier_30661_use_dense_30784, _G_T_30672, _G_stored_30677, _G_stored_30761, _G_stored_30791, _G_stored_30821, _G_stored_30852, _frontier_30661, _frontier_alt_30685, _unvisited_alt_30701, _unvisited_in_dense_30704, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_8f7c142f5e45477190932c647c2449b3(_frontier_alt_30685, G, _unvisited_alt_30701, __G_T_30672_stored_30680, __G_T_30672_stored_30777, __G_T_30672_stored_30807, __G_T_30672_stored_30837, __G_T_30672_stored_30868, __frontier_30661_alt_30749, __frontier_30661_use_dense_30784, _G_T_30672, _G_stored_30677, _G_stored_30761, _G_stored_30791, _G_stored_30821, _G_stored_30852, _unvisited_in_dense_30704, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_30661, finch_size(_frontier_alt_30685, 0), finch_size(_frontier_alt_30685, 1), finch_size(G, 1))
                    end
                    __frontier_30661_in_dense_30752 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_30672_stored_30680, __G_T_30672_stored_30777, __G_T_30672_stored_30807, __G_T_30672_stored_30837, __G_T_30672_stored_30868, __frontier_30661_alt_30749, __frontier_30661_in_dense_30752, _G_T_30672, _G_stored_30677, _G_stored_30761, _G_stored_30791, _G_stored_30821, _G_stored_30852, _frontier_30661, _frontier_alt_30685, _unvisited_alt_30701, _unvisited_in_dense_30704, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_02a713d8b44540cca80482f33a4d941d(__frontier_30661_use_dense_30784, __G_T_30672_stored_30680, __G_T_30672_stored_30777, __G_T_30672_stored_30807, __G_T_30672_stored_30837, __G_T_30672_stored_30868, __frontier_30661_alt_30749, _G_T_30672, _G_stored_30677, _G_stored_30761, _G_stored_30791, _G_stored_30821, _G_stored_30852, _frontier_30661, _frontier_alt_30685, _unvisited_alt_30701, _unvisited_in_dense_30704, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_30661_in_dense_30752)
                    __frontier_30661_use_dense_30784 = glam_release!(__frontier_30661_use_dense_30784, glam_args)
                else
                    _push_pull_condition_30684 = glam_release!(_push_pull_condition_30684, glam_args)
                    ___frontier_30661_alt_30749_size_30800 = glam_size(__frontier_30661_alt_30749, 0)
                    ___frontier_30661_alt_30749_size_30801 = glam_size(__frontier_30661_alt_30749, 1)
                    __frontier_alt_30685_size_30802 = glam_size(_frontier_alt_30685, 0)
                    __unvisited_alt_30701_size_30803 = glam_size(_unvisited_alt_30701, 0)
                    __G_T_30672_size_30804 = glam_size(_G_T_30672, 0)
                    __unvisited_alt_30701_stored_30805 = glam_dimension_size(_unvisited_alt_30701, 1)
                    __frontier_alt_30685_size_30806 = glam_size(_frontier_alt_30685, 1)
                    __frontier_30661_est_30808 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    __frontier_30661_use_dense_30799 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_30672_stored_30680, __G_T_30672_stored_30777, __G_T_30672_stored_30807, __G_T_30672_stored_30837, __G_T_30672_stored_30868, __frontier_30661_alt_30749, __frontier_30661_use_dense_30799, _G_T_30672, _G_stored_30677, _G_stored_30761, _G_stored_30791, _G_stored_30821, _G_stored_30852, _frontier_30661, _frontier_alt_30685, _unvisited_alt_30701, _unvisited_in_dense_30704, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_0babc4414eef4737a8d34134898b686d(__frontier_alt_30685_size_30802, __unvisited_alt_30701_size_30803, __G_T_30672_size_30804, __unvisited_alt_30701_stored_30805, __frontier_alt_30685_size_30806, __G_T_30672_stored_30807, ___frontier_30661_alt_30749_size_30800, ___frontier_30661_alt_30749_size_30801, __G_T_30672_stored_30680, __G_T_30672_stored_30777, __G_T_30672_stored_30837, __G_T_30672_stored_30868, __frontier_30661_alt_30749, _G_T_30672, _G_stored_30677, _G_stored_30761, _G_stored_30791, _G_stored_30821, _G_stored_30852, _frontier_30661, _frontier_alt_30685, _unvisited_alt_30701, _unvisited_in_dense_30704, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_30661_est_30808, __frontier_30661_use_dense_30799)
                    ___frontier_30661_alt_30749_size_30800 = glam_release!(___frontier_30661_alt_30749_size_30800, glam_args)
                    ___frontier_30661_alt_30749_size_30801 = glam_release!(___frontier_30661_alt_30749_size_30801, glam_args)
                    __G_T_30672_size_30804 = glam_release!(__G_T_30672_size_30804, glam_args)
                    __frontier_30661_est_30808 = glam_release!(__frontier_30661_est_30808, glam_args)
                    __frontier_alt_30685_size_30802 = glam_release!(__frontier_alt_30685_size_30802, glam_args)
                    __frontier_alt_30685_size_30806 = glam_release!(__frontier_alt_30685_size_30806, glam_args)
                    __unvisited_alt_30701_size_30803 = glam_release!(__unvisited_alt_30701_size_30803, glam_args)
                    __unvisited_alt_30701_stored_30805 = glam_release!(__unvisited_alt_30701_stored_30805, glam_args)
                    if __frontier_30661_use_dense_30799[]
                        ___frontier_30661_alt_30749_nnz_count_30753 = glam_release!(___frontier_30661_alt_30749_nnz_count_30753, glam_args)
                        __frontier_30661_alt_30749 = glam_release!(__frontier_30661_alt_30749, glam_args)
                        __frontier_30661_alt_30749 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(_frontier_alt_30685, 0), finch_size(_G_T_30672, 0), ))
                        ___frontier_30661_alt_30749_nnz_count_30753 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        _short_circuit_34270 = Finch.ShortCircuitScalar{0.0, Float64}()
                        (__G_T_30672_stored_30680, __G_T_30672_stored_30777, __G_T_30672_stored_30807, __G_T_30672_stored_30837, __G_T_30672_stored_30868, __frontier_30661_alt_30749, _G_T_30672, _G_stored_30677, _G_stored_30761, _G_stored_30791, _G_stored_30821, _G_stored_30852, _frontier_30661, _frontier_alt_30685, _unvisited_alt_30701, _unvisited_in_dense_30704, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ___frontier_30661_alt_30749_nnz_count_30753, ) = kernel_2200c5990447402a837290a185d4fff8(_frontier_alt_30685, _G_T_30672, _unvisited_alt_30701, __G_T_30672_stored_30680, __G_T_30672_stored_30777, __G_T_30672_stored_30807, __G_T_30672_stored_30837, __G_T_30672_stored_30868, _G_stored_30677, _G_stored_30761, _G_stored_30791, _G_stored_30821, _G_stored_30852, _frontier_30661, _unvisited_in_dense_30704, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_30661_alt_30749, ___frontier_30661_alt_30749_nnz_count_30753, _short_circuit_34270, finch_size(_frontier_alt_30685, 0), finch_size(_frontier_alt_30685, 1), finch_size(_G_T_30672, 0))
                        __frontier_30661_use_dense_30799 = glam_release!(__frontier_30661_use_dense_30799, glam_args)
                        _short_circuit_34270 = glam_release!(_short_circuit_34270, glam_args)
                        ___frontier_30661_alt_30749_stored_30809 = glam_nnz(__frontier_30661_alt_30749, ___frontier_30661_alt_30749_nnz_count_30753, 0)
                        ___frontier_30661_alt_30749_stored_30810 = glam_nnz(__frontier_30661_alt_30749, ___frontier_30661_alt_30749_nnz_count_30753, 1)
                        ___frontier_30661_alt_30749_size_30811 = glam_size(__frontier_30661_alt_30749, 0)
                        ___frontier_30661_alt_30749_size_30812 = glam_size(__frontier_30661_alt_30749, 1)
                        __frontier_30661_use_dense_30799 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __frontier_30661_to_sparse_30813 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__G_T_30672_stored_30680, __G_T_30672_stored_30777, __G_T_30672_stored_30807, __G_T_30672_stored_30837, __G_T_30672_stored_30868, __frontier_30661_alt_30749, __frontier_30661_to_sparse_30813, __frontier_30661_use_dense_30799, _G_T_30672, _G_stored_30677, _G_stored_30761, _G_stored_30791, _G_stored_30821, _G_stored_30852, _frontier_30661, _frontier_alt_30685, _unvisited_alt_30701, _unvisited_in_dense_30704, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_51c1f070f6844d34be39cf101d068361(___frontier_30661_alt_30749_stored_30809, ___frontier_30661_alt_30749_stored_30810, ___frontier_30661_alt_30749_size_30811, ___frontier_30661_alt_30749_size_30812, __G_T_30672_stored_30680, __G_T_30672_stored_30777, __G_T_30672_stored_30807, __G_T_30672_stored_30837, __G_T_30672_stored_30868, __frontier_30661_alt_30749, _G_T_30672, _G_stored_30677, _G_stored_30761, _G_stored_30791, _G_stored_30821, _G_stored_30852, _frontier_30661, _frontier_alt_30685, _unvisited_alt_30701, _unvisited_in_dense_30704, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_30661_use_dense_30799, __frontier_30661_to_sparse_30813)
                        ___frontier_30661_alt_30749_size_30811 = glam_release!(___frontier_30661_alt_30749_size_30811, glam_args)
                        ___frontier_30661_alt_30749_size_30812 = glam_release!(___frontier_30661_alt_30749_size_30812, glam_args)
                        ___frontier_30661_alt_30749_stored_30809 = glam_release!(___frontier_30661_alt_30749_stored_30809, glam_args)
                        ___frontier_30661_alt_30749_stored_30810 = glam_release!(___frontier_30661_alt_30749_stored_30810, glam_args)
                        if __frontier_30661_to_sparse_30813[]
                            __frontier_30661_to_sparse_30813 = glam_release!(__frontier_30661_to_sparse_30813, glam_args)
                            _frontier_30661 = glam_release!(_frontier_30661, glam_args)
                            _frontier_30661 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_30661_alt_30749, 0), finch_size(__frontier_30661_alt_30749, 1), ))
                            (__G_T_30672_stored_30680, __G_T_30672_stored_30777, __G_T_30672_stored_30807, __G_T_30672_stored_30837, __G_T_30672_stored_30868, __frontier_30661_alt_30749, __frontier_30661_use_dense_30799, _G_T_30672, _G_stored_30677, _G_stored_30761, _G_stored_30791, _G_stored_30821, _G_stored_30852, _frontier_30661, _frontier_alt_30685, _unvisited_alt_30701, _unvisited_in_dense_30704, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_e8cf92b1851c44d5a3217fb92bb5f60a(__frontier_30661_alt_30749, __G_T_30672_stored_30680, __G_T_30672_stored_30777, __G_T_30672_stored_30807, __G_T_30672_stored_30837, __G_T_30672_stored_30868, __frontier_30661_use_dense_30799, _G_T_30672, _G_stored_30677, _G_stored_30761, _G_stored_30791, _G_stored_30821, _G_stored_30852, _frontier_alt_30685, _unvisited_alt_30701, _unvisited_in_dense_30704, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_30661, finch_size(__frontier_30661_alt_30749, 0), finch_size(__frontier_30661_alt_30749, 1))
                        else
                            __frontier_30661_to_sparse_30813 = glam_release!(__frontier_30661_to_sparse_30813, glam_args)
                        end
                    else
                        _frontier_30661 = glam_release!(_frontier_30661, glam_args)
                        _frontier_30661 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_frontier_alt_30685, 0), finch_size(_G_T_30672, 0), ))
                        _short_circuit_34357 = Finch.ShortCircuitScalar{0.0, Float64}()
                        (__G_T_30672_stored_30680, __G_T_30672_stored_30777, __G_T_30672_stored_30807, __G_T_30672_stored_30837, __G_T_30672_stored_30868, __frontier_30661_alt_30749, __frontier_30661_use_dense_30799, _G_T_30672, _G_stored_30677, _G_stored_30761, _G_stored_30791, _G_stored_30821, _G_stored_30852, _frontier_30661, _frontier_alt_30685, _unvisited_alt_30701, _unvisited_in_dense_30704, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_b7664a391a98446ab8ff8764cca2adc7(_frontier_alt_30685, _G_T_30672, _unvisited_alt_30701, __G_T_30672_stored_30680, __G_T_30672_stored_30777, __G_T_30672_stored_30807, __G_T_30672_stored_30837, __G_T_30672_stored_30868, __frontier_30661_alt_30749, __frontier_30661_use_dense_30799, _G_stored_30677, _G_stored_30761, _G_stored_30791, _G_stored_30821, _G_stored_30852, _unvisited_in_dense_30704, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_30661, _short_circuit_34357, finch_size(_frontier_alt_30685, 0), finch_size(_frontier_alt_30685, 1), finch_size(_G_T_30672, 0))
                        _short_circuit_34357 = glam_release!(_short_circuit_34357, glam_args)
                    end
                    __frontier_30661_in_dense_30752 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_30672_stored_30680, __G_T_30672_stored_30777, __G_T_30672_stored_30807, __G_T_30672_stored_30837, __G_T_30672_stored_30868, __frontier_30661_alt_30749, __frontier_30661_in_dense_30752, _G_T_30672, _G_stored_30677, _G_stored_30761, _G_stored_30791, _G_stored_30821, _G_stored_30852, _frontier_30661, _frontier_alt_30685, _unvisited_alt_30701, _unvisited_in_dense_30704, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_02a713d8b44540cca80482f33a4d941d(__frontier_30661_use_dense_30799, __G_T_30672_stored_30680, __G_T_30672_stored_30777, __G_T_30672_stored_30807, __G_T_30672_stored_30837, __G_T_30672_stored_30868, __frontier_30661_alt_30749, _G_T_30672, _G_stored_30677, _G_stored_30761, _G_stored_30791, _G_stored_30821, _G_stored_30852, _frontier_30661, _frontier_alt_30685, _unvisited_alt_30701, _unvisited_in_dense_30704, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_30661_in_dense_30752)
                    __frontier_30661_use_dense_30799 = glam_release!(__frontier_30661_use_dense_30799, glam_args)
                end
            end
        else
            _frontier_in_dense_30688 = glam_release!(_frontier_in_dense_30688, glam_args)
            _init_arg_30668 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (__G_T_30672_stored_30680, __G_T_30672_stored_30777, __G_T_30672_stored_30807, __G_T_30672_stored_30837, __G_T_30672_stored_30868, __frontier_30661_alt_30749, _G_T_30672, _G_stored_30677, _G_stored_30761, _G_stored_30791, _G_stored_30821, _G_stored_30852, _frontier_30661, _frontier_alt_30685, _unvisited_alt_30701, _unvisited_in_dense_30704, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_c33542e29c9f41c1a664b22d11c76efa(d, H, frontier, __G_T_30672_stored_30680, __G_T_30672_stored_30777, __G_T_30672_stored_30807, __G_T_30672_stored_30837, __G_T_30672_stored_30868, __frontier_30661_alt_30749, _G_T_30672, _G_stored_30677, _G_stored_30761, _G_stored_30791, _G_stored_30821, _G_stored_30852, _frontier_30661, _frontier_alt_30685, _unvisited_alt_30701, _unvisited_in_dense_30704, G, W, bc_update, nS0, paths, unvisited, upd, _init_arg_30668, finch_size(frontier, 0), finch_size(frontier, 1))
            _init_arg_30668 = glam_release!(_init_arg_30668, glam_args)
            if _unvisited_in_dense_30704[]
                _unvisited_in_dense_30704 = glam_release!(_unvisited_in_dense_30704, glam_args)
                _unvisited_size_30728 = glam_size(unvisited, 0)
                _unvisited_size_30729 = glam_size(unvisited, 1)
                _unvisited_stored_30730 = glam_nnz(unvisited, _unvisited_nnz_count_30705, 0)
                _unvisited_stored_30731 = glam_nnz(unvisited, _unvisited_nnz_count_30705, 1)
                _unvisited_est_30732 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                _unvisited_use_dense_30727 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_30672_stored_30680, __G_T_30672_stored_30777, __G_T_30672_stored_30807, __G_T_30672_stored_30837, __G_T_30672_stored_30868, __frontier_30661_alt_30749, _G_T_30672, _G_stored_30677, _G_stored_30761, _G_stored_30791, _G_stored_30821, _G_stored_30852, _frontier_30661, _frontier_alt_30685, _unvisited_alt_30701, _unvisited_use_dense_30727, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_ecac311955724d0697487a02ddc60aad(_unvisited_stored_30730, _unvisited_stored_30731, _unvisited_size_30728, _unvisited_size_30729, __G_T_30672_stored_30680, __G_T_30672_stored_30777, __G_T_30672_stored_30807, __G_T_30672_stored_30837, __G_T_30672_stored_30868, __frontier_30661_alt_30749, _G_T_30672, _G_stored_30677, _G_stored_30761, _G_stored_30791, _G_stored_30821, _G_stored_30852, _frontier_30661, _frontier_alt_30685, _unvisited_alt_30701, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_est_30732, _unvisited_use_dense_30727)
                _unvisited_est_30732 = glam_release!(_unvisited_est_30732, glam_args)
                _unvisited_size_30728 = glam_release!(_unvisited_size_30728, glam_args)
                _unvisited_size_30729 = glam_release!(_unvisited_size_30729, glam_args)
                _unvisited_stored_30730 = glam_release!(_unvisited_stored_30730, glam_args)
                _unvisited_stored_30731 = glam_release!(_unvisited_stored_30731, glam_args)
                if _unvisited_use_dense_30727[]
                    _unvisited_nnz_delta_34871 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_30672_stored_30680, __G_T_30672_stored_30777, __G_T_30672_stored_30807, __G_T_30672_stored_30837, __G_T_30672_stored_30868, __frontier_30661_alt_30749, _G_T_30672, _G_stored_30677, _G_stored_30761, _G_stored_30791, _G_stored_30821, _G_stored_30852, _frontier_30661, _frontier_alt_30685, _unvisited_alt_30701, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_nnz_count_30705, ) = kernel_f3b797ae0bbb4f5b9f7e484ec4111a71(paths, frontier, unvisited, __G_T_30672_stored_30680, __G_T_30672_stored_30777, __G_T_30672_stored_30807, __G_T_30672_stored_30837, __G_T_30672_stored_30868, __frontier_30661_alt_30749, _G_T_30672, _G_stored_30677, _G_stored_30761, _G_stored_30791, _G_stored_30821, _G_stored_30852, _frontier_30661, _frontier_alt_30685, _unvisited_alt_30701, G, H, W, bc_update, d, nS0, upd, _unvisited_nnz_count_30705, _unvisited_nnz_delta_34871, finch_size(paths, 0), finch_size(paths, 1))
                    _unvisited_nnz_delta_34871 = glam_release!(_unvisited_nnz_delta_34871, glam_args)
                    _unvisited_use_dense_30727 = glam_release!(_unvisited_use_dense_30727, glam_args)
                    _unvisited_stored_30733 = glam_nnz(unvisited, _unvisited_nnz_count_30705, 0)
                    _unvisited_stored_30734 = glam_nnz(unvisited, _unvisited_nnz_count_30705, 1)
                    _unvisited_size_30735 = glam_size(unvisited, 0)
                    _unvisited_size_30736 = glam_size(unvisited, 1)
                    _unvisited_use_dense_30727 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _unvisited_to_sparse_30737 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_30672_stored_30680, __G_T_30672_stored_30777, __G_T_30672_stored_30807, __G_T_30672_stored_30837, __G_T_30672_stored_30868, __frontier_30661_alt_30749, _G_T_30672, _G_stored_30677, _G_stored_30761, _G_stored_30791, _G_stored_30821, _G_stored_30852, _frontier_30661, _frontier_alt_30685, _unvisited_alt_30701, _unvisited_to_sparse_30737, _unvisited_use_dense_30727, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_905dce36a30b484f908d62d156738f3f(_unvisited_stored_30733, _unvisited_stored_30734, _unvisited_size_30735, _unvisited_size_30736, __G_T_30672_stored_30680, __G_T_30672_stored_30777, __G_T_30672_stored_30807, __G_T_30672_stored_30837, __G_T_30672_stored_30868, __frontier_30661_alt_30749, _G_T_30672, _G_stored_30677, _G_stored_30761, _G_stored_30791, _G_stored_30821, _G_stored_30852, _frontier_30661, _frontier_alt_30685, _unvisited_alt_30701, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_use_dense_30727, _unvisited_to_sparse_30737)
                    _unvisited_size_30735 = glam_release!(_unvisited_size_30735, glam_args)
                    _unvisited_size_30736 = glam_release!(_unvisited_size_30736, glam_args)
                    _unvisited_stored_30733 = glam_release!(_unvisited_stored_30733, glam_args)
                    _unvisited_stored_30734 = glam_release!(_unvisited_stored_30734, glam_args)
                    if _unvisited_to_sparse_30737[]
                        _unvisited_to_sparse_30737 = glam_release!(_unvisited_to_sparse_30737, glam_args)
                        _unvisited_alt_30701 = glam_release!(_unvisited_alt_30701, glam_args)
                        _unvisited_alt_30701 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(unvisited, 0), finch_size(unvisited, 1), ))
                        (__G_T_30672_stored_30680, __G_T_30672_stored_30777, __G_T_30672_stored_30807, __G_T_30672_stored_30837, __G_T_30672_stored_30868, __frontier_30661_alt_30749, _G_T_30672, _G_stored_30677, _G_stored_30761, _G_stored_30791, _G_stored_30821, _G_stored_30852, _frontier_30661, _frontier_alt_30685, _unvisited_alt_30701, _unvisited_use_dense_30727, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_eb04776c34d343519e805cc74c418d52(unvisited, __G_T_30672_stored_30680, __G_T_30672_stored_30777, __G_T_30672_stored_30807, __G_T_30672_stored_30837, __G_T_30672_stored_30868, __frontier_30661_alt_30749, _G_T_30672, _G_stored_30677, _G_stored_30761, _G_stored_30791, _G_stored_30821, _G_stored_30852, _frontier_30661, _frontier_alt_30685, _unvisited_use_dense_30727, G, H, W, bc_update, d, frontier, nS0, paths, upd, _unvisited_alt_30701, finch_size(unvisited, 0), finch_size(unvisited, 1))
                    else
                        _unvisited_to_sparse_30737 = glam_release!(_unvisited_to_sparse_30737, glam_args)
                    end
                else
                    _unvisited_alt_30701 = glam_release!(_unvisited_alt_30701, glam_args)
                    _unvisited_alt_30701 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(paths, 0), finch_size(paths, 1), ))
                    (__G_T_30672_stored_30680, __G_T_30672_stored_30777, __G_T_30672_stored_30807, __G_T_30672_stored_30837, __G_T_30672_stored_30868, __frontier_30661_alt_30749, _G_T_30672, _G_stored_30677, _G_stored_30761, _G_stored_30791, _G_stored_30821, _G_stored_30852, _frontier_30661, _frontier_alt_30685, _unvisited_alt_30701, _unvisited_use_dense_30727, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_dee863501f804a8e88150cc4034d8ad5(paths, frontier, unvisited, __G_T_30672_stored_30680, __G_T_30672_stored_30777, __G_T_30672_stored_30807, __G_T_30672_stored_30837, __G_T_30672_stored_30868, __frontier_30661_alt_30749, _G_T_30672, _G_stored_30677, _G_stored_30761, _G_stored_30791, _G_stored_30821, _G_stored_30852, _frontier_30661, _frontier_alt_30685, _unvisited_use_dense_30727, G, H, W, bc_update, d, nS0, upd, _unvisited_alt_30701, finch_size(paths, 0), finch_size(paths, 1))
                end
            else
                _unvisited_in_dense_30704 = glam_release!(_unvisited_in_dense_30704, glam_args)
                _unvisited_size_30738 = glam_size(unvisited, 0)
                _unvisited_size_30739 = glam_size(unvisited, 1)
                __unvisited_alt_30701_stored_30740 = glam_dimension_size(_unvisited_alt_30701, 0)
                __unvisited_alt_30701_stored_30741 = glam_dimension_size(_unvisited_alt_30701, 1)
                _unvisited_est_30742 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                _unvisited_use_dense_30727 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_30672_stored_30680, __G_T_30672_stored_30777, __G_T_30672_stored_30807, __G_T_30672_stored_30837, __G_T_30672_stored_30868, __frontier_30661_alt_30749, _G_T_30672, _G_stored_30677, _G_stored_30761, _G_stored_30791, _G_stored_30821, _G_stored_30852, _frontier_30661, _frontier_alt_30685, _unvisited_alt_30701, _unvisited_use_dense_30727, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_ecac311955724d0697487a02ddc60aad(__unvisited_alt_30701_stored_30740, __unvisited_alt_30701_stored_30741, _unvisited_size_30738, _unvisited_size_30739, __G_T_30672_stored_30680, __G_T_30672_stored_30777, __G_T_30672_stored_30807, __G_T_30672_stored_30837, __G_T_30672_stored_30868, __frontier_30661_alt_30749, _G_T_30672, _G_stored_30677, _G_stored_30761, _G_stored_30791, _G_stored_30821, _G_stored_30852, _frontier_30661, _frontier_alt_30685, _unvisited_alt_30701, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_est_30742, _unvisited_use_dense_30727)
                __unvisited_alt_30701_stored_30740 = glam_release!(__unvisited_alt_30701_stored_30740, glam_args)
                __unvisited_alt_30701_stored_30741 = glam_release!(__unvisited_alt_30701_stored_30741, glam_args)
                _unvisited_est_30742 = glam_release!(_unvisited_est_30742, glam_args)
                _unvisited_size_30738 = glam_release!(_unvisited_size_30738, glam_args)
                _unvisited_size_30739 = glam_release!(_unvisited_size_30739, glam_args)
                if _unvisited_use_dense_30727[]
                    _unvisited_nnz_count_30705 = glam_release!(_unvisited_nnz_count_30705, glam_args)
                    unvisited = glam_release!(unvisited, glam_args)
                    unvisited = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(paths, 0), finch_size(paths, 1), ))
                    _unvisited_nnz_count_30705 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_30672_stored_30680, __G_T_30672_stored_30777, __G_T_30672_stored_30807, __G_T_30672_stored_30837, __G_T_30672_stored_30868, __frontier_30661_alt_30749, _G_T_30672, _G_stored_30677, _G_stored_30761, _G_stored_30791, _G_stored_30821, _G_stored_30852, _frontier_30661, _frontier_alt_30685, _unvisited_alt_30701, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_nnz_count_30705, ) = kernel_41448c0065024bc0b3954e77422c2180(paths, frontier, _unvisited_alt_30701, __G_T_30672_stored_30680, __G_T_30672_stored_30777, __G_T_30672_stored_30807, __G_T_30672_stored_30837, __G_T_30672_stored_30868, __frontier_30661_alt_30749, _G_T_30672, _G_stored_30677, _G_stored_30761, _G_stored_30791, _G_stored_30821, _G_stored_30852, _frontier_30661, _frontier_alt_30685, G, H, W, bc_update, d, nS0, upd, unvisited, _unvisited_nnz_count_30705, finch_size(paths, 0), finch_size(paths, 1))
                    _unvisited_use_dense_30727 = glam_release!(_unvisited_use_dense_30727, glam_args)
                    _unvisited_stored_30743 = glam_nnz(unvisited, _unvisited_nnz_count_30705, 0)
                    _unvisited_stored_30744 = glam_nnz(unvisited, _unvisited_nnz_count_30705, 1)
                    _unvisited_size_30745 = glam_size(unvisited, 0)
                    _unvisited_size_30746 = glam_size(unvisited, 1)
                    _unvisited_use_dense_30727 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _unvisited_to_sparse_30747 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_30672_stored_30680, __G_T_30672_stored_30777, __G_T_30672_stored_30807, __G_T_30672_stored_30837, __G_T_30672_stored_30868, __frontier_30661_alt_30749, _G_T_30672, _G_stored_30677, _G_stored_30761, _G_stored_30791, _G_stored_30821, _G_stored_30852, _frontier_30661, _frontier_alt_30685, _unvisited_alt_30701, _unvisited_to_sparse_30747, _unvisited_use_dense_30727, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_905dce36a30b484f908d62d156738f3f(_unvisited_stored_30743, _unvisited_stored_30744, _unvisited_size_30745, _unvisited_size_30746, __G_T_30672_stored_30680, __G_T_30672_stored_30777, __G_T_30672_stored_30807, __G_T_30672_stored_30837, __G_T_30672_stored_30868, __frontier_30661_alt_30749, _G_T_30672, _G_stored_30677, _G_stored_30761, _G_stored_30791, _G_stored_30821, _G_stored_30852, _frontier_30661, _frontier_alt_30685, _unvisited_alt_30701, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_use_dense_30727, _unvisited_to_sparse_30747)
                    _unvisited_size_30745 = glam_release!(_unvisited_size_30745, glam_args)
                    _unvisited_size_30746 = glam_release!(_unvisited_size_30746, glam_args)
                    _unvisited_stored_30743 = glam_release!(_unvisited_stored_30743, glam_args)
                    _unvisited_stored_30744 = glam_release!(_unvisited_stored_30744, glam_args)
                    if _unvisited_to_sparse_30747[]
                        _unvisited_to_sparse_30747 = glam_release!(_unvisited_to_sparse_30747, glam_args)
                        _unvisited_alt_30701 = glam_release!(_unvisited_alt_30701, glam_args)
                        _unvisited_alt_30701 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(unvisited, 0), finch_size(unvisited, 1), ))
                        (__G_T_30672_stored_30680, __G_T_30672_stored_30777, __G_T_30672_stored_30807, __G_T_30672_stored_30837, __G_T_30672_stored_30868, __frontier_30661_alt_30749, _G_T_30672, _G_stored_30677, _G_stored_30761, _G_stored_30791, _G_stored_30821, _G_stored_30852, _frontier_30661, _frontier_alt_30685, _unvisited_alt_30701, _unvisited_use_dense_30727, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_eb04776c34d343519e805cc74c418d52(unvisited, __G_T_30672_stored_30680, __G_T_30672_stored_30777, __G_T_30672_stored_30807, __G_T_30672_stored_30837, __G_T_30672_stored_30868, __frontier_30661_alt_30749, _G_T_30672, _G_stored_30677, _G_stored_30761, _G_stored_30791, _G_stored_30821, _G_stored_30852, _frontier_30661, _frontier_alt_30685, _unvisited_use_dense_30727, G, H, W, bc_update, d, frontier, nS0, paths, upd, _unvisited_alt_30701, finch_size(unvisited, 0), finch_size(unvisited, 1))
                    else
                        _unvisited_to_sparse_30747 = glam_release!(_unvisited_to_sparse_30747, glam_args)
                    end
                else
                    (__G_T_30672_stored_30680, __G_T_30672_stored_30777, __G_T_30672_stored_30807, __G_T_30672_stored_30837, __G_T_30672_stored_30868, __frontier_30661_alt_30749, _G_T_30672, _G_stored_30677, _G_stored_30761, _G_stored_30791, _G_stored_30821, _G_stored_30852, _frontier_30661, _frontier_alt_30685, _unvisited_alt_30701, _unvisited_use_dense_30727, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_1cf0f73d17744e0da7137fc2e1b7306a(paths, frontier, _unvisited_alt_30701, __G_T_30672_stored_30680, __G_T_30672_stored_30777, __G_T_30672_stored_30807, __G_T_30672_stored_30837, __G_T_30672_stored_30868, __frontier_30661_alt_30749, _G_T_30672, _G_stored_30677, _G_stored_30761, _G_stored_30791, _G_stored_30821, _G_stored_30852, _frontier_30661, _frontier_alt_30685, _unvisited_use_dense_30727, G, H, W, bc_update, d, nS0, unvisited, upd, finch_size(paths, 0), finch_size(paths, 1))
                end
            end
            _unvisited_in_dense_30704 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__G_T_30672_stored_30680, __G_T_30672_stored_30777, __G_T_30672_stored_30807, __G_T_30672_stored_30837, __G_T_30672_stored_30868, __frontier_30661_alt_30749, _G_T_30672, _G_stored_30677, _G_stored_30761, _G_stored_30791, _G_stored_30821, _G_stored_30852, _frontier_30661, _frontier_alt_30685, _unvisited_alt_30701, _unvisited_in_dense_30704, _unvisited_use_dense_30727, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_4cbae305c12f4f268a8f1969a850f834(_unvisited_use_dense_30727, __G_T_30672_stored_30680, __G_T_30672_stored_30777, __G_T_30672_stored_30807, __G_T_30672_stored_30837, __G_T_30672_stored_30868, __frontier_30661_alt_30749, _G_T_30672, _G_stored_30677, _G_stored_30761, _G_stored_30791, _G_stored_30821, _G_stored_30852, _frontier_30661, _frontier_alt_30685, _unvisited_alt_30701, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_in_dense_30704)
            _frontier_stored_30673 = glam_dimension_size(frontier, 0)
            if _unvisited_use_dense_30727[]
                _unvisited_use_dense_30727 = glam_release!(_unvisited_use_dense_30727, glam_args)
                _unvisited_stored_30674 = glam_nnz(unvisited, _unvisited_nnz_count_30705, 0)
                _frontier_stored_30675 = glam_dimension_size(frontier, 1)
                _G_size_30676 = glam_size(G, 0)
                _unvisited_stored_30678 = glam_nnz(unvisited, _unvisited_nnz_count_30705, 1)
                __G_T_30672_size_30679 = glam_size(_G_T_30672, 0)
                _frontier_size_30681 = glam_size(frontier, 1)
                _push_pull_cost_30682 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                _push_pull_cost_30683 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                _push_pull_condition_30684 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_30672_stored_30680, __G_T_30672_stored_30777, __G_T_30672_stored_30807, __G_T_30672_stored_30837, __G_T_30672_stored_30868, __frontier_30661_alt_30749, _G_T_30672, _G_stored_30677, _G_stored_30761, _G_stored_30791, _G_stored_30821, _G_stored_30852, _frontier_30661, _frontier_alt_30685, _push_pull_condition_30684, _unvisited_alt_30701, _unvisited_in_dense_30704, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_9a350cd656e94599a269e90ea3eb4c08(_frontier_stored_30673, _unvisited_stored_30674, _frontier_stored_30675, _G_size_30676, _G_stored_30677, _unvisited_stored_30678, __G_T_30672_size_30679, __G_T_30672_stored_30680, _frontier_size_30681, __G_T_30672_stored_30777, __G_T_30672_stored_30807, __G_T_30672_stored_30837, __G_T_30672_stored_30868, __frontier_30661_alt_30749, _G_T_30672, _G_stored_30761, _G_stored_30791, _G_stored_30821, _G_stored_30852, _frontier_30661, _frontier_alt_30685, _unvisited_alt_30701, _unvisited_in_dense_30704, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _push_pull_cost_30682, _push_pull_cost_30683, _push_pull_condition_30684)
                __G_T_30672_size_30679 = glam_release!(__G_T_30672_size_30679, glam_args)
                _G_size_30676 = glam_release!(_G_size_30676, glam_args)
                _frontier_size_30681 = glam_release!(_frontier_size_30681, glam_args)
                _frontier_stored_30673 = glam_release!(_frontier_stored_30673, glam_args)
                _frontier_stored_30675 = glam_release!(_frontier_stored_30675, glam_args)
                _push_pull_cost_30682 = glam_release!(_push_pull_cost_30682, glam_args)
                _push_pull_cost_30683 = glam_release!(_push_pull_cost_30683, glam_args)
                _unvisited_stored_30674 = glam_release!(_unvisited_stored_30674, glam_args)
                _unvisited_stored_30678 = glam_release!(_unvisited_stored_30678, glam_args)
                if _push_pull_condition_30684[]
                    _push_pull_condition_30684 = glam_release!(_push_pull_condition_30684, glam_args)
                    ___frontier_30661_alt_30749_size_30815 = glam_size(__frontier_30661_alt_30749, 0)
                    ___frontier_30661_alt_30749_size_30816 = glam_size(__frontier_30661_alt_30749, 1)
                    _frontier_stored_30817 = glam_dimension_size(frontier, 0)
                    _unvisited_stored_30818 = glam_nnz(unvisited, _unvisited_nnz_count_30705, 0)
                    _frontier_stored_30819 = glam_dimension_size(frontier, 1)
                    _G_size_30820 = glam_size(G, 0)
                    _unvisited_stored_30822 = glam_nnz(unvisited, _unvisited_nnz_count_30705, 1)
                    __frontier_30661_est_30823 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    __frontier_30661_use_dense_30814 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_30672_stored_30680, __G_T_30672_stored_30777, __G_T_30672_stored_30807, __G_T_30672_stored_30837, __G_T_30672_stored_30868, __frontier_30661_alt_30749, __frontier_30661_use_dense_30814, _G_T_30672, _G_stored_30677, _G_stored_30761, _G_stored_30791, _G_stored_30821, _G_stored_30852, _frontier_30661, _frontier_alt_30685, _unvisited_alt_30701, _unvisited_in_dense_30704, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_c19485bd67f445559596981f048ae0ae(_frontier_stored_30817, _unvisited_stored_30818, _frontier_stored_30819, _G_size_30820, _G_stored_30821, _unvisited_stored_30822, ___frontier_30661_alt_30749_size_30815, ___frontier_30661_alt_30749_size_30816, __G_T_30672_stored_30680, __G_T_30672_stored_30777, __G_T_30672_stored_30807, __G_T_30672_stored_30837, __G_T_30672_stored_30868, __frontier_30661_alt_30749, _G_T_30672, _G_stored_30677, _G_stored_30761, _G_stored_30791, _G_stored_30852, _frontier_30661, _frontier_alt_30685, _unvisited_alt_30701, _unvisited_in_dense_30704, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_30661_est_30823, __frontier_30661_use_dense_30814)
                    ___frontier_30661_alt_30749_size_30815 = glam_release!(___frontier_30661_alt_30749_size_30815, glam_args)
                    ___frontier_30661_alt_30749_size_30816 = glam_release!(___frontier_30661_alt_30749_size_30816, glam_args)
                    __frontier_30661_est_30823 = glam_release!(__frontier_30661_est_30823, glam_args)
                    _G_size_30820 = glam_release!(_G_size_30820, glam_args)
                    _frontier_stored_30817 = glam_release!(_frontier_stored_30817, glam_args)
                    _frontier_stored_30819 = glam_release!(_frontier_stored_30819, glam_args)
                    _unvisited_stored_30818 = glam_release!(_unvisited_stored_30818, glam_args)
                    _unvisited_stored_30822 = glam_release!(_unvisited_stored_30822, glam_args)
                    if __frontier_30661_use_dense_30814[]
                        ___frontier_30661_alt_30749_nnz_count_30753 = glam_release!(___frontier_30661_alt_30749_nnz_count_30753, glam_args)
                        __frontier_30661_alt_30749 = glam_release!(__frontier_30661_alt_30749, glam_args)
                        __frontier_30661_alt_30749 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(frontier, 0), finch_size(G, 1), ))
                        ___frontier_30661_alt_30749_nnz_count_30753 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (__G_T_30672_stored_30680, __G_T_30672_stored_30777, __G_T_30672_stored_30807, __G_T_30672_stored_30837, __G_T_30672_stored_30868, __frontier_30661_alt_30749, _G_T_30672, _G_stored_30677, _G_stored_30761, _G_stored_30791, _G_stored_30821, _G_stored_30852, _frontier_30661, _frontier_alt_30685, _unvisited_alt_30701, _unvisited_in_dense_30704, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ___frontier_30661_alt_30749_nnz_count_30753, ) = kernel_4b8a1358956c437c84c692aa44203f24(frontier, G, unvisited, __G_T_30672_stored_30680, __G_T_30672_stored_30777, __G_T_30672_stored_30807, __G_T_30672_stored_30837, __G_T_30672_stored_30868, _G_T_30672, _G_stored_30677, _G_stored_30761, _G_stored_30791, _G_stored_30821, _G_stored_30852, _frontier_30661, _frontier_alt_30685, _unvisited_alt_30701, _unvisited_in_dense_30704, H, W, bc_update, d, nS0, paths, upd, __frontier_30661_alt_30749, ___frontier_30661_alt_30749_nnz_count_30753, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(G, 1))
                        __frontier_30661_use_dense_30814 = glam_release!(__frontier_30661_use_dense_30814, glam_args)
                        ___frontier_30661_alt_30749_stored_30824 = glam_nnz(__frontier_30661_alt_30749, ___frontier_30661_alt_30749_nnz_count_30753, 0)
                        ___frontier_30661_alt_30749_stored_30825 = glam_nnz(__frontier_30661_alt_30749, ___frontier_30661_alt_30749_nnz_count_30753, 1)
                        ___frontier_30661_alt_30749_size_30826 = glam_size(__frontier_30661_alt_30749, 0)
                        ___frontier_30661_alt_30749_size_30827 = glam_size(__frontier_30661_alt_30749, 1)
                        __frontier_30661_use_dense_30814 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __frontier_30661_to_sparse_30828 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__G_T_30672_stored_30680, __G_T_30672_stored_30777, __G_T_30672_stored_30807, __G_T_30672_stored_30837, __G_T_30672_stored_30868, __frontier_30661_alt_30749, __frontier_30661_to_sparse_30828, __frontier_30661_use_dense_30814, _G_T_30672, _G_stored_30677, _G_stored_30761, _G_stored_30791, _G_stored_30821, _G_stored_30852, _frontier_30661, _frontier_alt_30685, _unvisited_alt_30701, _unvisited_in_dense_30704, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_51c1f070f6844d34be39cf101d068361(___frontier_30661_alt_30749_stored_30824, ___frontier_30661_alt_30749_stored_30825, ___frontier_30661_alt_30749_size_30826, ___frontier_30661_alt_30749_size_30827, __G_T_30672_stored_30680, __G_T_30672_stored_30777, __G_T_30672_stored_30807, __G_T_30672_stored_30837, __G_T_30672_stored_30868, __frontier_30661_alt_30749, _G_T_30672, _G_stored_30677, _G_stored_30761, _G_stored_30791, _G_stored_30821, _G_stored_30852, _frontier_30661, _frontier_alt_30685, _unvisited_alt_30701, _unvisited_in_dense_30704, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_30661_use_dense_30814, __frontier_30661_to_sparse_30828)
                        ___frontier_30661_alt_30749_size_30826 = glam_release!(___frontier_30661_alt_30749_size_30826, glam_args)
                        ___frontier_30661_alt_30749_size_30827 = glam_release!(___frontier_30661_alt_30749_size_30827, glam_args)
                        ___frontier_30661_alt_30749_stored_30824 = glam_release!(___frontier_30661_alt_30749_stored_30824, glam_args)
                        ___frontier_30661_alt_30749_stored_30825 = glam_release!(___frontier_30661_alt_30749_stored_30825, glam_args)
                        if __frontier_30661_to_sparse_30828[]
                            __frontier_30661_to_sparse_30828 = glam_release!(__frontier_30661_to_sparse_30828, glam_args)
                            _frontier_30661 = glam_release!(_frontier_30661, glam_args)
                            _frontier_30661 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_30661_alt_30749, 0), finch_size(__frontier_30661_alt_30749, 1), ))
                            (__G_T_30672_stored_30680, __G_T_30672_stored_30777, __G_T_30672_stored_30807, __G_T_30672_stored_30837, __G_T_30672_stored_30868, __frontier_30661_alt_30749, __frontier_30661_use_dense_30814, _G_T_30672, _G_stored_30677, _G_stored_30761, _G_stored_30791, _G_stored_30821, _G_stored_30852, _frontier_30661, _frontier_alt_30685, _unvisited_alt_30701, _unvisited_in_dense_30704, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_e8cf92b1851c44d5a3217fb92bb5f60a(__frontier_30661_alt_30749, __G_T_30672_stored_30680, __G_T_30672_stored_30777, __G_T_30672_stored_30807, __G_T_30672_stored_30837, __G_T_30672_stored_30868, __frontier_30661_use_dense_30814, _G_T_30672, _G_stored_30677, _G_stored_30761, _G_stored_30791, _G_stored_30821, _G_stored_30852, _frontier_alt_30685, _unvisited_alt_30701, _unvisited_in_dense_30704, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_30661, finch_size(__frontier_30661_alt_30749, 0), finch_size(__frontier_30661_alt_30749, 1))
                        else
                            __frontier_30661_to_sparse_30828 = glam_release!(__frontier_30661_to_sparse_30828, glam_args)
                        end
                    else
                        _frontier_30661 = glam_release!(_frontier_30661, glam_args)
                        _frontier_30661 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(frontier, 0), finch_size(G, 1), ))
                        (__G_T_30672_stored_30680, __G_T_30672_stored_30777, __G_T_30672_stored_30807, __G_T_30672_stored_30837, __G_T_30672_stored_30868, __frontier_30661_alt_30749, __frontier_30661_use_dense_30814, _G_T_30672, _G_stored_30677, _G_stored_30761, _G_stored_30791, _G_stored_30821, _G_stored_30852, _frontier_30661, _frontier_alt_30685, _unvisited_alt_30701, _unvisited_in_dense_30704, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_a034438bc3fb488c8884553808c3fccf(frontier, G, unvisited, __G_T_30672_stored_30680, __G_T_30672_stored_30777, __G_T_30672_stored_30807, __G_T_30672_stored_30837, __G_T_30672_stored_30868, __frontier_30661_alt_30749, __frontier_30661_use_dense_30814, _G_T_30672, _G_stored_30677, _G_stored_30761, _G_stored_30791, _G_stored_30821, _G_stored_30852, _frontier_alt_30685, _unvisited_alt_30701, _unvisited_in_dense_30704, H, W, bc_update, d, nS0, paths, upd, _frontier_30661, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(G, 1))
                    end
                    __frontier_30661_in_dense_30752 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_30672_stored_30680, __G_T_30672_stored_30777, __G_T_30672_stored_30807, __G_T_30672_stored_30837, __G_T_30672_stored_30868, __frontier_30661_alt_30749, __frontier_30661_in_dense_30752, _G_T_30672, _G_stored_30677, _G_stored_30761, _G_stored_30791, _G_stored_30821, _G_stored_30852, _frontier_30661, _frontier_alt_30685, _unvisited_alt_30701, _unvisited_in_dense_30704, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_02a713d8b44540cca80482f33a4d941d(__frontier_30661_use_dense_30814, __G_T_30672_stored_30680, __G_T_30672_stored_30777, __G_T_30672_stored_30807, __G_T_30672_stored_30837, __G_T_30672_stored_30868, __frontier_30661_alt_30749, _G_T_30672, _G_stored_30677, _G_stored_30761, _G_stored_30791, _G_stored_30821, _G_stored_30852, _frontier_30661, _frontier_alt_30685, _unvisited_alt_30701, _unvisited_in_dense_30704, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_30661_in_dense_30752)
                    __frontier_30661_use_dense_30814 = glam_release!(__frontier_30661_use_dense_30814, glam_args)
                else
                    _push_pull_condition_30684 = glam_release!(_push_pull_condition_30684, glam_args)
                    ___frontier_30661_alt_30749_size_30830 = glam_size(__frontier_30661_alt_30749, 0)
                    ___frontier_30661_alt_30749_size_30831 = glam_size(__frontier_30661_alt_30749, 1)
                    _frontier_stored_30832 = glam_dimension_size(frontier, 0)
                    _unvisited_stored_30833 = glam_nnz(unvisited, _unvisited_nnz_count_30705, 0)
                    __G_T_30672_size_30834 = glam_size(_G_T_30672, 0)
                    _unvisited_stored_30835 = glam_nnz(unvisited, _unvisited_nnz_count_30705, 1)
                    _frontier_stored_30836 = glam_dimension_size(frontier, 1)
                    _frontier_size_30838 = glam_size(frontier, 1)
                    __frontier_30661_est_30839 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    __frontier_30661_use_dense_30829 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_30672_stored_30680, __G_T_30672_stored_30777, __G_T_30672_stored_30807, __G_T_30672_stored_30837, __G_T_30672_stored_30868, __frontier_30661_alt_30749, __frontier_30661_use_dense_30829, _G_T_30672, _G_stored_30677, _G_stored_30761, _G_stored_30791, _G_stored_30821, _G_stored_30852, _frontier_30661, _frontier_alt_30685, _unvisited_alt_30701, _unvisited_in_dense_30704, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_8c6533d35dea47a99cb121b3f308b7ff(_frontier_stored_30832, _unvisited_stored_30833, __G_T_30672_size_30834, _unvisited_stored_30835, _frontier_stored_30836, __G_T_30672_stored_30837, _frontier_size_30838, ___frontier_30661_alt_30749_size_30830, ___frontier_30661_alt_30749_size_30831, __G_T_30672_stored_30680, __G_T_30672_stored_30777, __G_T_30672_stored_30807, __G_T_30672_stored_30868, __frontier_30661_alt_30749, _G_T_30672, _G_stored_30677, _G_stored_30761, _G_stored_30791, _G_stored_30821, _G_stored_30852, _frontier_30661, _frontier_alt_30685, _unvisited_alt_30701, _unvisited_in_dense_30704, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_30661_est_30839, __frontier_30661_use_dense_30829)
                    ___frontier_30661_alt_30749_size_30830 = glam_release!(___frontier_30661_alt_30749_size_30830, glam_args)
                    ___frontier_30661_alt_30749_size_30831 = glam_release!(___frontier_30661_alt_30749_size_30831, glam_args)
                    __G_T_30672_size_30834 = glam_release!(__G_T_30672_size_30834, glam_args)
                    __frontier_30661_est_30839 = glam_release!(__frontier_30661_est_30839, glam_args)
                    _frontier_size_30838 = glam_release!(_frontier_size_30838, glam_args)
                    _frontier_stored_30832 = glam_release!(_frontier_stored_30832, glam_args)
                    _frontier_stored_30836 = glam_release!(_frontier_stored_30836, glam_args)
                    _unvisited_stored_30833 = glam_release!(_unvisited_stored_30833, glam_args)
                    _unvisited_stored_30835 = glam_release!(_unvisited_stored_30835, glam_args)
                    if __frontier_30661_use_dense_30829[]
                        ___frontier_30661_alt_30749_nnz_count_30753 = glam_release!(___frontier_30661_alt_30749_nnz_count_30753, glam_args)
                        __frontier_30661_alt_30749 = glam_release!(__frontier_30661_alt_30749, glam_args)
                        __frontier_30661_alt_30749 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(frontier, 0), finch_size(_G_T_30672, 0), ))
                        ___frontier_30661_alt_30749_nnz_count_30753 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        _short_circuit_36359 = Finch.ShortCircuitScalar{0.0, Float64}()
                        (__G_T_30672_stored_30680, __G_T_30672_stored_30777, __G_T_30672_stored_30807, __G_T_30672_stored_30837, __G_T_30672_stored_30868, __frontier_30661_alt_30749, _G_T_30672, _G_stored_30677, _G_stored_30761, _G_stored_30791, _G_stored_30821, _G_stored_30852, _frontier_30661, _frontier_alt_30685, _unvisited_alt_30701, _unvisited_in_dense_30704, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ___frontier_30661_alt_30749_nnz_count_30753, ) = kernel_942e224066fb426b927e7f6804bbb615(frontier, _G_T_30672, unvisited, __G_T_30672_stored_30680, __G_T_30672_stored_30777, __G_T_30672_stored_30807, __G_T_30672_stored_30837, __G_T_30672_stored_30868, _G_stored_30677, _G_stored_30761, _G_stored_30791, _G_stored_30821, _G_stored_30852, _frontier_30661, _frontier_alt_30685, _unvisited_alt_30701, _unvisited_in_dense_30704, G, H, W, bc_update, d, nS0, paths, upd, __frontier_30661_alt_30749, ___frontier_30661_alt_30749_nnz_count_30753, _short_circuit_36359, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(_G_T_30672, 0))
                        __frontier_30661_use_dense_30829 = glam_release!(__frontier_30661_use_dense_30829, glam_args)
                        _short_circuit_36359 = glam_release!(_short_circuit_36359, glam_args)
                        ___frontier_30661_alt_30749_stored_30840 = glam_nnz(__frontier_30661_alt_30749, ___frontier_30661_alt_30749_nnz_count_30753, 0)
                        ___frontier_30661_alt_30749_stored_30841 = glam_nnz(__frontier_30661_alt_30749, ___frontier_30661_alt_30749_nnz_count_30753, 1)
                        ___frontier_30661_alt_30749_size_30842 = glam_size(__frontier_30661_alt_30749, 0)
                        ___frontier_30661_alt_30749_size_30843 = glam_size(__frontier_30661_alt_30749, 1)
                        __frontier_30661_use_dense_30829 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __frontier_30661_to_sparse_30844 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__G_T_30672_stored_30680, __G_T_30672_stored_30777, __G_T_30672_stored_30807, __G_T_30672_stored_30837, __G_T_30672_stored_30868, __frontier_30661_alt_30749, __frontier_30661_to_sparse_30844, __frontier_30661_use_dense_30829, _G_T_30672, _G_stored_30677, _G_stored_30761, _G_stored_30791, _G_stored_30821, _G_stored_30852, _frontier_30661, _frontier_alt_30685, _unvisited_alt_30701, _unvisited_in_dense_30704, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_51c1f070f6844d34be39cf101d068361(___frontier_30661_alt_30749_stored_30840, ___frontier_30661_alt_30749_stored_30841, ___frontier_30661_alt_30749_size_30842, ___frontier_30661_alt_30749_size_30843, __G_T_30672_stored_30680, __G_T_30672_stored_30777, __G_T_30672_stored_30807, __G_T_30672_stored_30837, __G_T_30672_stored_30868, __frontier_30661_alt_30749, _G_T_30672, _G_stored_30677, _G_stored_30761, _G_stored_30791, _G_stored_30821, _G_stored_30852, _frontier_30661, _frontier_alt_30685, _unvisited_alt_30701, _unvisited_in_dense_30704, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_30661_use_dense_30829, __frontier_30661_to_sparse_30844)
                        ___frontier_30661_alt_30749_size_30842 = glam_release!(___frontier_30661_alt_30749_size_30842, glam_args)
                        ___frontier_30661_alt_30749_size_30843 = glam_release!(___frontier_30661_alt_30749_size_30843, glam_args)
                        ___frontier_30661_alt_30749_stored_30840 = glam_release!(___frontier_30661_alt_30749_stored_30840, glam_args)
                        ___frontier_30661_alt_30749_stored_30841 = glam_release!(___frontier_30661_alt_30749_stored_30841, glam_args)
                        if __frontier_30661_to_sparse_30844[]
                            __frontier_30661_to_sparse_30844 = glam_release!(__frontier_30661_to_sparse_30844, glam_args)
                            _frontier_30661 = glam_release!(_frontier_30661, glam_args)
                            _frontier_30661 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_30661_alt_30749, 0), finch_size(__frontier_30661_alt_30749, 1), ))
                            (__G_T_30672_stored_30680, __G_T_30672_stored_30777, __G_T_30672_stored_30807, __G_T_30672_stored_30837, __G_T_30672_stored_30868, __frontier_30661_alt_30749, __frontier_30661_use_dense_30829, _G_T_30672, _G_stored_30677, _G_stored_30761, _G_stored_30791, _G_stored_30821, _G_stored_30852, _frontier_30661, _frontier_alt_30685, _unvisited_alt_30701, _unvisited_in_dense_30704, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_e8cf92b1851c44d5a3217fb92bb5f60a(__frontier_30661_alt_30749, __G_T_30672_stored_30680, __G_T_30672_stored_30777, __G_T_30672_stored_30807, __G_T_30672_stored_30837, __G_T_30672_stored_30868, __frontier_30661_use_dense_30829, _G_T_30672, _G_stored_30677, _G_stored_30761, _G_stored_30791, _G_stored_30821, _G_stored_30852, _frontier_alt_30685, _unvisited_alt_30701, _unvisited_in_dense_30704, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_30661, finch_size(__frontier_30661_alt_30749, 0), finch_size(__frontier_30661_alt_30749, 1))
                        else
                            __frontier_30661_to_sparse_30844 = glam_release!(__frontier_30661_to_sparse_30844, glam_args)
                        end
                    else
                        _frontier_30661 = glam_release!(_frontier_30661, glam_args)
                        _frontier_30661 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(frontier, 0), finch_size(_G_T_30672, 0), ))
                        _short_circuit_36446 = Finch.ShortCircuitScalar{0.0, Float64}()
                        (__G_T_30672_stored_30680, __G_T_30672_stored_30777, __G_T_30672_stored_30807, __G_T_30672_stored_30837, __G_T_30672_stored_30868, __frontier_30661_alt_30749, __frontier_30661_use_dense_30829, _G_T_30672, _G_stored_30677, _G_stored_30761, _G_stored_30791, _G_stored_30821, _G_stored_30852, _frontier_30661, _frontier_alt_30685, _unvisited_alt_30701, _unvisited_in_dense_30704, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_ca9046c3971c480485c94ba419465ece(frontier, _G_T_30672, unvisited, __G_T_30672_stored_30680, __G_T_30672_stored_30777, __G_T_30672_stored_30807, __G_T_30672_stored_30837, __G_T_30672_stored_30868, __frontier_30661_alt_30749, __frontier_30661_use_dense_30829, _G_stored_30677, _G_stored_30761, _G_stored_30791, _G_stored_30821, _G_stored_30852, _frontier_alt_30685, _unvisited_alt_30701, _unvisited_in_dense_30704, G, H, W, bc_update, d, nS0, paths, upd, _frontier_30661, _short_circuit_36446, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(_G_T_30672, 0))
                        _short_circuit_36446 = glam_release!(_short_circuit_36446, glam_args)
                    end
                    __frontier_30661_in_dense_30752 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_30672_stored_30680, __G_T_30672_stored_30777, __G_T_30672_stored_30807, __G_T_30672_stored_30837, __G_T_30672_stored_30868, __frontier_30661_alt_30749, __frontier_30661_in_dense_30752, _G_T_30672, _G_stored_30677, _G_stored_30761, _G_stored_30791, _G_stored_30821, _G_stored_30852, _frontier_30661, _frontier_alt_30685, _unvisited_alt_30701, _unvisited_in_dense_30704, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_02a713d8b44540cca80482f33a4d941d(__frontier_30661_use_dense_30829, __G_T_30672_stored_30680, __G_T_30672_stored_30777, __G_T_30672_stored_30807, __G_T_30672_stored_30837, __G_T_30672_stored_30868, __frontier_30661_alt_30749, _G_T_30672, _G_stored_30677, _G_stored_30761, _G_stored_30791, _G_stored_30821, _G_stored_30852, _frontier_30661, _frontier_alt_30685, _unvisited_alt_30701, _unvisited_in_dense_30704, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_30661_in_dense_30752)
                    __frontier_30661_use_dense_30829 = glam_release!(__frontier_30661_use_dense_30829, glam_args)
                end
            else
                _unvisited_use_dense_30727 = glam_release!(_unvisited_use_dense_30727, glam_args)
                _unvisited_stored_30674 = glam_dimension_size(_unvisited_alt_30701, 0)
                _frontier_stored_30675 = glam_dimension_size(frontier, 1)
                _G_size_30676 = glam_size(G, 0)
                _unvisited_stored_30678 = glam_dimension_size(_unvisited_alt_30701, 1)
                __G_T_30672_size_30679 = glam_size(_G_T_30672, 0)
                _frontier_size_30681 = glam_size(frontier, 1)
                _push_pull_cost_30682 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                _push_pull_cost_30683 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                _push_pull_condition_30684 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_30672_stored_30680, __G_T_30672_stored_30777, __G_T_30672_stored_30807, __G_T_30672_stored_30837, __G_T_30672_stored_30868, __frontier_30661_alt_30749, _G_T_30672, _G_stored_30677, _G_stored_30761, _G_stored_30791, _G_stored_30821, _G_stored_30852, _frontier_30661, _frontier_alt_30685, _push_pull_condition_30684, _unvisited_alt_30701, _unvisited_in_dense_30704, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_9a350cd656e94599a269e90ea3eb4c08(_frontier_stored_30673, _unvisited_stored_30674, _frontier_stored_30675, _G_size_30676, _G_stored_30677, _unvisited_stored_30678, __G_T_30672_size_30679, __G_T_30672_stored_30680, _frontier_size_30681, __G_T_30672_stored_30777, __G_T_30672_stored_30807, __G_T_30672_stored_30837, __G_T_30672_stored_30868, __frontier_30661_alt_30749, _G_T_30672, _G_stored_30761, _G_stored_30791, _G_stored_30821, _G_stored_30852, _frontier_30661, _frontier_alt_30685, _unvisited_alt_30701, _unvisited_in_dense_30704, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _push_pull_cost_30682, _push_pull_cost_30683, _push_pull_condition_30684)
                __G_T_30672_size_30679 = glam_release!(__G_T_30672_size_30679, glam_args)
                _G_size_30676 = glam_release!(_G_size_30676, glam_args)
                _frontier_size_30681 = glam_release!(_frontier_size_30681, glam_args)
                _frontier_stored_30673 = glam_release!(_frontier_stored_30673, glam_args)
                _frontier_stored_30675 = glam_release!(_frontier_stored_30675, glam_args)
                _push_pull_cost_30682 = glam_release!(_push_pull_cost_30682, glam_args)
                _push_pull_cost_30683 = glam_release!(_push_pull_cost_30683, glam_args)
                _unvisited_stored_30674 = glam_release!(_unvisited_stored_30674, glam_args)
                _unvisited_stored_30678 = glam_release!(_unvisited_stored_30678, glam_args)
                if _push_pull_condition_30684[]
                    _push_pull_condition_30684 = glam_release!(_push_pull_condition_30684, glam_args)
                    ___frontier_30661_alt_30749_size_30846 = glam_size(__frontier_30661_alt_30749, 0)
                    ___frontier_30661_alt_30749_size_30847 = glam_size(__frontier_30661_alt_30749, 1)
                    _frontier_stored_30848 = glam_dimension_size(frontier, 0)
                    __unvisited_alt_30701_size_30849 = glam_size(_unvisited_alt_30701, 0)
                    _frontier_stored_30850 = glam_dimension_size(frontier, 1)
                    _G_size_30851 = glam_size(G, 0)
                    __unvisited_alt_30701_stored_30853 = glam_dimension_size(_unvisited_alt_30701, 1)
                    __frontier_30661_est_30854 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    __frontier_30661_use_dense_30845 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_30672_stored_30680, __G_T_30672_stored_30777, __G_T_30672_stored_30807, __G_T_30672_stored_30837, __G_T_30672_stored_30868, __frontier_30661_alt_30749, __frontier_30661_use_dense_30845, _G_T_30672, _G_stored_30677, _G_stored_30761, _G_stored_30791, _G_stored_30821, _G_stored_30852, _frontier_30661, _frontier_alt_30685, _unvisited_alt_30701, _unvisited_in_dense_30704, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_054dcfb739714e94b2ff94d26b040ded(_frontier_stored_30848, __unvisited_alt_30701_size_30849, _frontier_stored_30850, _G_size_30851, _G_stored_30852, __unvisited_alt_30701_stored_30853, ___frontier_30661_alt_30749_size_30846, ___frontier_30661_alt_30749_size_30847, __G_T_30672_stored_30680, __G_T_30672_stored_30777, __G_T_30672_stored_30807, __G_T_30672_stored_30837, __G_T_30672_stored_30868, __frontier_30661_alt_30749, _G_T_30672, _G_stored_30677, _G_stored_30761, _G_stored_30791, _G_stored_30821, _frontier_30661, _frontier_alt_30685, _unvisited_alt_30701, _unvisited_in_dense_30704, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_30661_est_30854, __frontier_30661_use_dense_30845)
                    ___frontier_30661_alt_30749_size_30846 = glam_release!(___frontier_30661_alt_30749_size_30846, glam_args)
                    ___frontier_30661_alt_30749_size_30847 = glam_release!(___frontier_30661_alt_30749_size_30847, glam_args)
                    __frontier_30661_est_30854 = glam_release!(__frontier_30661_est_30854, glam_args)
                    __unvisited_alt_30701_size_30849 = glam_release!(__unvisited_alt_30701_size_30849, glam_args)
                    __unvisited_alt_30701_stored_30853 = glam_release!(__unvisited_alt_30701_stored_30853, glam_args)
                    _G_size_30851 = glam_release!(_G_size_30851, glam_args)
                    _frontier_stored_30848 = glam_release!(_frontier_stored_30848, glam_args)
                    _frontier_stored_30850 = glam_release!(_frontier_stored_30850, glam_args)
                    if __frontier_30661_use_dense_30845[]
                        ___frontier_30661_alt_30749_nnz_count_30753 = glam_release!(___frontier_30661_alt_30749_nnz_count_30753, glam_args)
                        __frontier_30661_alt_30749 = glam_release!(__frontier_30661_alt_30749, glam_args)
                        __frontier_30661_alt_30749 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(frontier, 0), finch_size(G, 1), ))
                        ___frontier_30661_alt_30749_nnz_count_30753 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (__G_T_30672_stored_30680, __G_T_30672_stored_30777, __G_T_30672_stored_30807, __G_T_30672_stored_30837, __G_T_30672_stored_30868, __frontier_30661_alt_30749, _G_T_30672, _G_stored_30677, _G_stored_30761, _G_stored_30791, _G_stored_30821, _G_stored_30852, _frontier_30661, _frontier_alt_30685, _unvisited_alt_30701, _unvisited_in_dense_30704, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ___frontier_30661_alt_30749_nnz_count_30753, ) = kernel_eaf395393cc14bf78184fbd2682e5d2b(frontier, G, _unvisited_alt_30701, __G_T_30672_stored_30680, __G_T_30672_stored_30777, __G_T_30672_stored_30807, __G_T_30672_stored_30837, __G_T_30672_stored_30868, _G_T_30672, _G_stored_30677, _G_stored_30761, _G_stored_30791, _G_stored_30821, _G_stored_30852, _frontier_30661, _frontier_alt_30685, _unvisited_in_dense_30704, H, W, bc_update, d, nS0, paths, unvisited, upd, __frontier_30661_alt_30749, ___frontier_30661_alt_30749_nnz_count_30753, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(G, 1))
                        __frontier_30661_use_dense_30845 = glam_release!(__frontier_30661_use_dense_30845, glam_args)
                        ___frontier_30661_alt_30749_stored_30855 = glam_nnz(__frontier_30661_alt_30749, ___frontier_30661_alt_30749_nnz_count_30753, 0)
                        ___frontier_30661_alt_30749_stored_30856 = glam_nnz(__frontier_30661_alt_30749, ___frontier_30661_alt_30749_nnz_count_30753, 1)
                        ___frontier_30661_alt_30749_size_30857 = glam_size(__frontier_30661_alt_30749, 0)
                        ___frontier_30661_alt_30749_size_30858 = glam_size(__frontier_30661_alt_30749, 1)
                        __frontier_30661_use_dense_30845 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __frontier_30661_to_sparse_30859 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__G_T_30672_stored_30680, __G_T_30672_stored_30777, __G_T_30672_stored_30807, __G_T_30672_stored_30837, __G_T_30672_stored_30868, __frontier_30661_alt_30749, __frontier_30661_to_sparse_30859, __frontier_30661_use_dense_30845, _G_T_30672, _G_stored_30677, _G_stored_30761, _G_stored_30791, _G_stored_30821, _G_stored_30852, _frontier_30661, _frontier_alt_30685, _unvisited_alt_30701, _unvisited_in_dense_30704, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_51c1f070f6844d34be39cf101d068361(___frontier_30661_alt_30749_stored_30855, ___frontier_30661_alt_30749_stored_30856, ___frontier_30661_alt_30749_size_30857, ___frontier_30661_alt_30749_size_30858, __G_T_30672_stored_30680, __G_T_30672_stored_30777, __G_T_30672_stored_30807, __G_T_30672_stored_30837, __G_T_30672_stored_30868, __frontier_30661_alt_30749, _G_T_30672, _G_stored_30677, _G_stored_30761, _G_stored_30791, _G_stored_30821, _G_stored_30852, _frontier_30661, _frontier_alt_30685, _unvisited_alt_30701, _unvisited_in_dense_30704, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_30661_use_dense_30845, __frontier_30661_to_sparse_30859)
                        ___frontier_30661_alt_30749_size_30857 = glam_release!(___frontier_30661_alt_30749_size_30857, glam_args)
                        ___frontier_30661_alt_30749_size_30858 = glam_release!(___frontier_30661_alt_30749_size_30858, glam_args)
                        ___frontier_30661_alt_30749_stored_30855 = glam_release!(___frontier_30661_alt_30749_stored_30855, glam_args)
                        ___frontier_30661_alt_30749_stored_30856 = glam_release!(___frontier_30661_alt_30749_stored_30856, glam_args)
                        if __frontier_30661_to_sparse_30859[]
                            __frontier_30661_to_sparse_30859 = glam_release!(__frontier_30661_to_sparse_30859, glam_args)
                            _frontier_30661 = glam_release!(_frontier_30661, glam_args)
                            _frontier_30661 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_30661_alt_30749, 0), finch_size(__frontier_30661_alt_30749, 1), ))
                            (__G_T_30672_stored_30680, __G_T_30672_stored_30777, __G_T_30672_stored_30807, __G_T_30672_stored_30837, __G_T_30672_stored_30868, __frontier_30661_alt_30749, __frontier_30661_use_dense_30845, _G_T_30672, _G_stored_30677, _G_stored_30761, _G_stored_30791, _G_stored_30821, _G_stored_30852, _frontier_30661, _frontier_alt_30685, _unvisited_alt_30701, _unvisited_in_dense_30704, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_e8cf92b1851c44d5a3217fb92bb5f60a(__frontier_30661_alt_30749, __G_T_30672_stored_30680, __G_T_30672_stored_30777, __G_T_30672_stored_30807, __G_T_30672_stored_30837, __G_T_30672_stored_30868, __frontier_30661_use_dense_30845, _G_T_30672, _G_stored_30677, _G_stored_30761, _G_stored_30791, _G_stored_30821, _G_stored_30852, _frontier_alt_30685, _unvisited_alt_30701, _unvisited_in_dense_30704, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_30661, finch_size(__frontier_30661_alt_30749, 0), finch_size(__frontier_30661_alt_30749, 1))
                        else
                            __frontier_30661_to_sparse_30859 = glam_release!(__frontier_30661_to_sparse_30859, glam_args)
                        end
                    else
                        _frontier_30661 = glam_release!(_frontier_30661, glam_args)
                        _frontier_30661 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(frontier, 0), finch_size(G, 1), ))
                        (__G_T_30672_stored_30680, __G_T_30672_stored_30777, __G_T_30672_stored_30807, __G_T_30672_stored_30837, __G_T_30672_stored_30868, __frontier_30661_alt_30749, __frontier_30661_use_dense_30845, _G_T_30672, _G_stored_30677, _G_stored_30761, _G_stored_30791, _G_stored_30821, _G_stored_30852, _frontier_30661, _frontier_alt_30685, _unvisited_alt_30701, _unvisited_in_dense_30704, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_be0164ce8c3a42cd9186c2b1291294c5(frontier, G, _unvisited_alt_30701, __G_T_30672_stored_30680, __G_T_30672_stored_30777, __G_T_30672_stored_30807, __G_T_30672_stored_30837, __G_T_30672_stored_30868, __frontier_30661_alt_30749, __frontier_30661_use_dense_30845, _G_T_30672, _G_stored_30677, _G_stored_30761, _G_stored_30791, _G_stored_30821, _G_stored_30852, _frontier_alt_30685, _unvisited_in_dense_30704, H, W, bc_update, d, nS0, paths, unvisited, upd, _frontier_30661, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(G, 1))
                    end
                    __frontier_30661_in_dense_30752 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_30672_stored_30680, __G_T_30672_stored_30777, __G_T_30672_stored_30807, __G_T_30672_stored_30837, __G_T_30672_stored_30868, __frontier_30661_alt_30749, __frontier_30661_in_dense_30752, _G_T_30672, _G_stored_30677, _G_stored_30761, _G_stored_30791, _G_stored_30821, _G_stored_30852, _frontier_30661, _frontier_alt_30685, _unvisited_alt_30701, _unvisited_in_dense_30704, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_02a713d8b44540cca80482f33a4d941d(__frontier_30661_use_dense_30845, __G_T_30672_stored_30680, __G_T_30672_stored_30777, __G_T_30672_stored_30807, __G_T_30672_stored_30837, __G_T_30672_stored_30868, __frontier_30661_alt_30749, _G_T_30672, _G_stored_30677, _G_stored_30761, _G_stored_30791, _G_stored_30821, _G_stored_30852, _frontier_30661, _frontier_alt_30685, _unvisited_alt_30701, _unvisited_in_dense_30704, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_30661_in_dense_30752)
                    __frontier_30661_use_dense_30845 = glam_release!(__frontier_30661_use_dense_30845, glam_args)
                else
                    _push_pull_condition_30684 = glam_release!(_push_pull_condition_30684, glam_args)
                    ___frontier_30661_alt_30749_size_30861 = glam_size(__frontier_30661_alt_30749, 0)
                    ___frontier_30661_alt_30749_size_30862 = glam_size(__frontier_30661_alt_30749, 1)
                    _frontier_stored_30863 = glam_dimension_size(frontier, 0)
                    __unvisited_alt_30701_size_30864 = glam_size(_unvisited_alt_30701, 0)
                    __G_T_30672_size_30865 = glam_size(_G_T_30672, 0)
                    __unvisited_alt_30701_stored_30866 = glam_dimension_size(_unvisited_alt_30701, 1)
                    _frontier_stored_30867 = glam_dimension_size(frontier, 1)
                    _frontier_size_30869 = glam_size(frontier, 1)
                    __frontier_30661_est_30870 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    __frontier_30661_use_dense_30860 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_30672_stored_30680, __G_T_30672_stored_30777, __G_T_30672_stored_30807, __G_T_30672_stored_30837, __G_T_30672_stored_30868, __frontier_30661_alt_30749, __frontier_30661_use_dense_30860, _G_T_30672, _G_stored_30677, _G_stored_30761, _G_stored_30791, _G_stored_30821, _G_stored_30852, _frontier_30661, _frontier_alt_30685, _unvisited_alt_30701, _unvisited_in_dense_30704, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_43a47dedbe9d449c92a5f68b0ac81055(_frontier_stored_30863, __unvisited_alt_30701_size_30864, __G_T_30672_size_30865, __unvisited_alt_30701_stored_30866, _frontier_stored_30867, __G_T_30672_stored_30868, _frontier_size_30869, ___frontier_30661_alt_30749_size_30861, ___frontier_30661_alt_30749_size_30862, __G_T_30672_stored_30680, __G_T_30672_stored_30777, __G_T_30672_stored_30807, __G_T_30672_stored_30837, __frontier_30661_alt_30749, _G_T_30672, _G_stored_30677, _G_stored_30761, _G_stored_30791, _G_stored_30821, _G_stored_30852, _frontier_30661, _frontier_alt_30685, _unvisited_alt_30701, _unvisited_in_dense_30704, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_30661_est_30870, __frontier_30661_use_dense_30860)
                    ___frontier_30661_alt_30749_size_30861 = glam_release!(___frontier_30661_alt_30749_size_30861, glam_args)
                    ___frontier_30661_alt_30749_size_30862 = glam_release!(___frontier_30661_alt_30749_size_30862, glam_args)
                    __G_T_30672_size_30865 = glam_release!(__G_T_30672_size_30865, glam_args)
                    __frontier_30661_est_30870 = glam_release!(__frontier_30661_est_30870, glam_args)
                    __unvisited_alt_30701_size_30864 = glam_release!(__unvisited_alt_30701_size_30864, glam_args)
                    __unvisited_alt_30701_stored_30866 = glam_release!(__unvisited_alt_30701_stored_30866, glam_args)
                    _frontier_size_30869 = glam_release!(_frontier_size_30869, glam_args)
                    _frontier_stored_30863 = glam_release!(_frontier_stored_30863, glam_args)
                    _frontier_stored_30867 = glam_release!(_frontier_stored_30867, glam_args)
                    if __frontier_30661_use_dense_30860[]
                        ___frontier_30661_alt_30749_nnz_count_30753 = glam_release!(___frontier_30661_alt_30749_nnz_count_30753, glam_args)
                        __frontier_30661_alt_30749 = glam_release!(__frontier_30661_alt_30749, glam_args)
                        __frontier_30661_alt_30749 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(frontier, 0), finch_size(_G_T_30672, 0), ))
                        ___frontier_30661_alt_30749_nnz_count_30753 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        _short_circuit_37512 = Finch.ShortCircuitScalar{0.0, Float64}()
                        (__G_T_30672_stored_30680, __G_T_30672_stored_30777, __G_T_30672_stored_30807, __G_T_30672_stored_30837, __G_T_30672_stored_30868, __frontier_30661_alt_30749, _G_T_30672, _G_stored_30677, _G_stored_30761, _G_stored_30791, _G_stored_30821, _G_stored_30852, _frontier_30661, _frontier_alt_30685, _unvisited_alt_30701, _unvisited_in_dense_30704, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ___frontier_30661_alt_30749_nnz_count_30753, ) = kernel_9bf38dedd36f430a8a6372455e938b60(frontier, _G_T_30672, _unvisited_alt_30701, __G_T_30672_stored_30680, __G_T_30672_stored_30777, __G_T_30672_stored_30807, __G_T_30672_stored_30837, __G_T_30672_stored_30868, _G_stored_30677, _G_stored_30761, _G_stored_30791, _G_stored_30821, _G_stored_30852, _frontier_30661, _frontier_alt_30685, _unvisited_in_dense_30704, G, H, W, bc_update, d, nS0, paths, unvisited, upd, __frontier_30661_alt_30749, ___frontier_30661_alt_30749_nnz_count_30753, _short_circuit_37512, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(_G_T_30672, 0))
                        __frontier_30661_use_dense_30860 = glam_release!(__frontier_30661_use_dense_30860, glam_args)
                        _short_circuit_37512 = glam_release!(_short_circuit_37512, glam_args)
                        ___frontier_30661_alt_30749_stored_30871 = glam_nnz(__frontier_30661_alt_30749, ___frontier_30661_alt_30749_nnz_count_30753, 0)
                        ___frontier_30661_alt_30749_stored_30872 = glam_nnz(__frontier_30661_alt_30749, ___frontier_30661_alt_30749_nnz_count_30753, 1)
                        ___frontier_30661_alt_30749_size_30873 = glam_size(__frontier_30661_alt_30749, 0)
                        ___frontier_30661_alt_30749_size_30874 = glam_size(__frontier_30661_alt_30749, 1)
                        __frontier_30661_use_dense_30860 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __frontier_30661_to_sparse_30875 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__G_T_30672_stored_30680, __G_T_30672_stored_30777, __G_T_30672_stored_30807, __G_T_30672_stored_30837, __G_T_30672_stored_30868, __frontier_30661_alt_30749, __frontier_30661_to_sparse_30875, __frontier_30661_use_dense_30860, _G_T_30672, _G_stored_30677, _G_stored_30761, _G_stored_30791, _G_stored_30821, _G_stored_30852, _frontier_30661, _frontier_alt_30685, _unvisited_alt_30701, _unvisited_in_dense_30704, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_51c1f070f6844d34be39cf101d068361(___frontier_30661_alt_30749_stored_30871, ___frontier_30661_alt_30749_stored_30872, ___frontier_30661_alt_30749_size_30873, ___frontier_30661_alt_30749_size_30874, __G_T_30672_stored_30680, __G_T_30672_stored_30777, __G_T_30672_stored_30807, __G_T_30672_stored_30837, __G_T_30672_stored_30868, __frontier_30661_alt_30749, _G_T_30672, _G_stored_30677, _G_stored_30761, _G_stored_30791, _G_stored_30821, _G_stored_30852, _frontier_30661, _frontier_alt_30685, _unvisited_alt_30701, _unvisited_in_dense_30704, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_30661_use_dense_30860, __frontier_30661_to_sparse_30875)
                        ___frontier_30661_alt_30749_size_30873 = glam_release!(___frontier_30661_alt_30749_size_30873, glam_args)
                        ___frontier_30661_alt_30749_size_30874 = glam_release!(___frontier_30661_alt_30749_size_30874, glam_args)
                        ___frontier_30661_alt_30749_stored_30871 = glam_release!(___frontier_30661_alt_30749_stored_30871, glam_args)
                        ___frontier_30661_alt_30749_stored_30872 = glam_release!(___frontier_30661_alt_30749_stored_30872, glam_args)
                        if __frontier_30661_to_sparse_30875[]
                            __frontier_30661_to_sparse_30875 = glam_release!(__frontier_30661_to_sparse_30875, glam_args)
                            _frontier_30661 = glam_release!(_frontier_30661, glam_args)
                            _frontier_30661 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_30661_alt_30749, 0), finch_size(__frontier_30661_alt_30749, 1), ))
                            (__G_T_30672_stored_30680, __G_T_30672_stored_30777, __G_T_30672_stored_30807, __G_T_30672_stored_30837, __G_T_30672_stored_30868, __frontier_30661_alt_30749, __frontier_30661_use_dense_30860, _G_T_30672, _G_stored_30677, _G_stored_30761, _G_stored_30791, _G_stored_30821, _G_stored_30852, _frontier_30661, _frontier_alt_30685, _unvisited_alt_30701, _unvisited_in_dense_30704, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_e8cf92b1851c44d5a3217fb92bb5f60a(__frontier_30661_alt_30749, __G_T_30672_stored_30680, __G_T_30672_stored_30777, __G_T_30672_stored_30807, __G_T_30672_stored_30837, __G_T_30672_stored_30868, __frontier_30661_use_dense_30860, _G_T_30672, _G_stored_30677, _G_stored_30761, _G_stored_30791, _G_stored_30821, _G_stored_30852, _frontier_alt_30685, _unvisited_alt_30701, _unvisited_in_dense_30704, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_30661, finch_size(__frontier_30661_alt_30749, 0), finch_size(__frontier_30661_alt_30749, 1))
                        else
                            __frontier_30661_to_sparse_30875 = glam_release!(__frontier_30661_to_sparse_30875, glam_args)
                        end
                    else
                        _frontier_30661 = glam_release!(_frontier_30661, glam_args)
                        _frontier_30661 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(frontier, 0), finch_size(_G_T_30672, 0), ))
                        _short_circuit_37599 = Finch.ShortCircuitScalar{0.0, Float64}()
                        (__G_T_30672_stored_30680, __G_T_30672_stored_30777, __G_T_30672_stored_30807, __G_T_30672_stored_30837, __G_T_30672_stored_30868, __frontier_30661_alt_30749, __frontier_30661_use_dense_30860, _G_T_30672, _G_stored_30677, _G_stored_30761, _G_stored_30791, _G_stored_30821, _G_stored_30852, _frontier_30661, _frontier_alt_30685, _unvisited_alt_30701, _unvisited_in_dense_30704, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_0c53e1366e964248a694544c4e8fb4d3(frontier, _G_T_30672, _unvisited_alt_30701, __G_T_30672_stored_30680, __G_T_30672_stored_30777, __G_T_30672_stored_30807, __G_T_30672_stored_30837, __G_T_30672_stored_30868, __frontier_30661_alt_30749, __frontier_30661_use_dense_30860, _G_stored_30677, _G_stored_30761, _G_stored_30791, _G_stored_30821, _G_stored_30852, _frontier_alt_30685, _unvisited_in_dense_30704, G, H, W, bc_update, d, nS0, paths, unvisited, upd, _frontier_30661, _short_circuit_37599, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(_G_T_30672, 0))
                        _short_circuit_37599 = glam_release!(_short_circuit_37599, glam_args)
                    end
                    __frontier_30661_in_dense_30752 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_30672_stored_30680, __G_T_30672_stored_30777, __G_T_30672_stored_30807, __G_T_30672_stored_30837, __G_T_30672_stored_30868, __frontier_30661_alt_30749, __frontier_30661_in_dense_30752, _G_T_30672, _G_stored_30677, _G_stored_30761, _G_stored_30791, _G_stored_30821, _G_stored_30852, _frontier_30661, _frontier_alt_30685, _unvisited_alt_30701, _unvisited_in_dense_30704, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_02a713d8b44540cca80482f33a4d941d(__frontier_30661_use_dense_30860, __G_T_30672_stored_30680, __G_T_30672_stored_30777, __G_T_30672_stored_30807, __G_T_30672_stored_30837, __G_T_30672_stored_30868, __frontier_30661_alt_30749, _G_T_30672, _G_stored_30677, _G_stored_30761, _G_stored_30791, _G_stored_30821, _G_stored_30852, _frontier_30661, _frontier_alt_30685, _unvisited_alt_30701, _unvisited_in_dense_30704, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_30661_in_dense_30752)
                    __frontier_30661_use_dense_30860 = glam_release!(__frontier_30661_use_dense_30860, glam_args)
                end
            end
        end
        __frontier_alt_30685_size_30691 = glam_size(_frontier_alt_30685, 0)
        __frontier_alt_30685_size_30692 = glam_size(_frontier_alt_30685, 1)
        if __frontier_30661_in_dense_30752[]
            __frontier_30661_stored_30693 = glam_nnz(__frontier_30661_alt_30749, ___frontier_30661_alt_30749_nnz_count_30753, 0)
            __frontier_30661_stored_30694 = glam_nnz(__frontier_30661_alt_30749, ___frontier_30661_alt_30749_nnz_count_30753, 1)
            _frontier_est_30695 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            _frontier_use_dense_30690 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__G_T_30672_stored_30680, __G_T_30672_stored_30777, __G_T_30672_stored_30807, __G_T_30672_stored_30837, __G_T_30672_stored_30868, __frontier_30661_alt_30749, __frontier_30661_in_dense_30752, _G_T_30672, _G_stored_30677, _G_stored_30761, _G_stored_30791, _G_stored_30821, _G_stored_30852, _frontier_30661, _frontier_alt_30685, _frontier_use_dense_30690, _unvisited_alt_30701, _unvisited_in_dense_30704, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_a1e1f93b0cfc4e46bc2da63771a67d34(__frontier_30661_stored_30693, __frontier_30661_stored_30694, __frontier_alt_30685_size_30691, __frontier_alt_30685_size_30692, __G_T_30672_stored_30680, __G_T_30672_stored_30777, __G_T_30672_stored_30807, __G_T_30672_stored_30837, __G_T_30672_stored_30868, __frontier_30661_alt_30749, __frontier_30661_in_dense_30752, _G_T_30672, _G_stored_30677, _G_stored_30761, _G_stored_30791, _G_stored_30821, _G_stored_30852, _frontier_30661, _frontier_alt_30685, _unvisited_alt_30701, _unvisited_in_dense_30704, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_est_30695, _frontier_use_dense_30690)
            __frontier_30661_stored_30693 = glam_release!(__frontier_30661_stored_30693, glam_args)
            __frontier_30661_stored_30694 = glam_release!(__frontier_30661_stored_30694, glam_args)
            __frontier_alt_30685_size_30691 = glam_release!(__frontier_alt_30685_size_30691, glam_args)
            __frontier_alt_30685_size_30692 = glam_release!(__frontier_alt_30685_size_30692, glam_args)
            _frontier_est_30695 = glam_release!(_frontier_est_30695, glam_args)
            if _frontier_use_dense_30690[]
                __frontier_alt_30685_nnz_count_30689 = glam_release!(__frontier_alt_30685_nnz_count_30689, glam_args)
                _frontier_alt_30685 = glam_release!(_frontier_alt_30685, glam_args)
                _frontier_alt_30685 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(__frontier_30661_alt_30749, 0), finch_size(__frontier_30661_alt_30749, 1), ))
                __frontier_alt_30685_nnz_count_30689 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__G_T_30672_stored_30680, __G_T_30672_stored_30777, __G_T_30672_stored_30807, __G_T_30672_stored_30837, __G_T_30672_stored_30868, __frontier_30661_alt_30749, __frontier_30661_in_dense_30752, _G_T_30672, _G_stored_30677, _G_stored_30761, _G_stored_30791, _G_stored_30821, _G_stored_30852, _frontier_30661, _frontier_alt_30685, _unvisited_alt_30701, _unvisited_in_dense_30704, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_alt_30685_nnz_count_30689, ) = kernel_2433c2accfa5408b96740e7320f11036(__frontier_30661_alt_30749, __G_T_30672_stored_30680, __G_T_30672_stored_30777, __G_T_30672_stored_30807, __G_T_30672_stored_30837, __G_T_30672_stored_30868, __frontier_30661_in_dense_30752, _G_T_30672, _G_stored_30677, _G_stored_30761, _G_stored_30791, _G_stored_30821, _G_stored_30852, _frontier_30661, _unvisited_alt_30701, _unvisited_in_dense_30704, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_alt_30685, __frontier_alt_30685_nnz_count_30689, finch_size(__frontier_30661_alt_30749, 0), finch_size(__frontier_30661_alt_30749, 1))
                _frontier_use_dense_30690 = glam_release!(_frontier_use_dense_30690, glam_args)
                __frontier_alt_30685_stored_30696 = glam_nnz(_frontier_alt_30685, __frontier_alt_30685_nnz_count_30689, 0)
                __frontier_alt_30685_stored_30697 = glam_nnz(_frontier_alt_30685, __frontier_alt_30685_nnz_count_30689, 1)
                __frontier_alt_30685_size_30698 = glam_size(_frontier_alt_30685, 0)
                __frontier_alt_30685_size_30699 = glam_size(_frontier_alt_30685, 1)
                _frontier_use_dense_30690 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _frontier_to_sparse_30700 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_30672_stored_30680, __G_T_30672_stored_30777, __G_T_30672_stored_30807, __G_T_30672_stored_30837, __G_T_30672_stored_30868, __frontier_30661_alt_30749, __frontier_30661_in_dense_30752, _G_T_30672, _G_stored_30677, _G_stored_30761, _G_stored_30791, _G_stored_30821, _G_stored_30852, _frontier_30661, _frontier_alt_30685, _frontier_to_sparse_30700, _frontier_use_dense_30690, _unvisited_alt_30701, _unvisited_in_dense_30704, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_52fe667e34934eb1bb962da097778514(__frontier_alt_30685_stored_30696, __frontier_alt_30685_stored_30697, __frontier_alt_30685_size_30698, __frontier_alt_30685_size_30699, __G_T_30672_stored_30680, __G_T_30672_stored_30777, __G_T_30672_stored_30807, __G_T_30672_stored_30837, __G_T_30672_stored_30868, __frontier_30661_alt_30749, __frontier_30661_in_dense_30752, _G_T_30672, _G_stored_30677, _G_stored_30761, _G_stored_30791, _G_stored_30821, _G_stored_30852, _frontier_30661, _frontier_alt_30685, _unvisited_alt_30701, _unvisited_in_dense_30704, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_use_dense_30690, _frontier_to_sparse_30700)
                __frontier_alt_30685_size_30698 = glam_release!(__frontier_alt_30685_size_30698, glam_args)
                __frontier_alt_30685_size_30699 = glam_release!(__frontier_alt_30685_size_30699, glam_args)
                __frontier_alt_30685_stored_30696 = glam_release!(__frontier_alt_30685_stored_30696, glam_args)
                __frontier_alt_30685_stored_30697 = glam_release!(__frontier_alt_30685_stored_30697, glam_args)
                if _frontier_to_sparse_30700[]
                    _frontier_to_sparse_30700 = glam_release!(_frontier_to_sparse_30700, glam_args)
                    frontier = glam_release!(frontier, glam_args)
                    frontier = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_30661_alt_30749, 0), finch_size(__frontier_30661_alt_30749, 1), ))
                    (__G_T_30672_stored_30680, __G_T_30672_stored_30777, __G_T_30672_stored_30807, __G_T_30672_stored_30837, __G_T_30672_stored_30868, __frontier_30661_alt_30749, __frontier_30661_in_dense_30752, _G_T_30672, _G_stored_30677, _G_stored_30761, _G_stored_30791, _G_stored_30821, _G_stored_30852, _frontier_30661, _frontier_alt_30685, _frontier_use_dense_30690, _unvisited_alt_30701, _unvisited_in_dense_30704, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_bbcd25d4a2184ec180751de7ae20b9e3(__frontier_30661_alt_30749, __G_T_30672_stored_30680, __G_T_30672_stored_30777, __G_T_30672_stored_30807, __G_T_30672_stored_30837, __G_T_30672_stored_30868, __frontier_30661_in_dense_30752, _G_T_30672, _G_stored_30677, _G_stored_30761, _G_stored_30791, _G_stored_30821, _G_stored_30852, _frontier_30661, _frontier_alt_30685, _frontier_use_dense_30690, _unvisited_alt_30701, _unvisited_in_dense_30704, G, H, W, bc_update, d, nS0, paths, unvisited, upd, frontier, finch_size(__frontier_30661_alt_30749, 0), finch_size(__frontier_30661_alt_30749, 1))
                else
                    _frontier_to_sparse_30700 = glam_release!(_frontier_to_sparse_30700, glam_args)
                end
            else
                frontier = glam_release!(frontier, glam_args)
                frontier = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_30661_alt_30749, 0), finch_size(__frontier_30661_alt_30749, 1), ))
                (__G_T_30672_stored_30680, __G_T_30672_stored_30777, __G_T_30672_stored_30807, __G_T_30672_stored_30837, __G_T_30672_stored_30868, __frontier_30661_alt_30749, __frontier_30661_in_dense_30752, _G_T_30672, _G_stored_30677, _G_stored_30761, _G_stored_30791, _G_stored_30821, _G_stored_30852, _frontier_30661, _frontier_alt_30685, _frontier_use_dense_30690, _unvisited_alt_30701, _unvisited_in_dense_30704, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_bbcd25d4a2184ec180751de7ae20b9e3(__frontier_30661_alt_30749, __G_T_30672_stored_30680, __G_T_30672_stored_30777, __G_T_30672_stored_30807, __G_T_30672_stored_30837, __G_T_30672_stored_30868, __frontier_30661_in_dense_30752, _G_T_30672, _G_stored_30677, _G_stored_30761, _G_stored_30791, _G_stored_30821, _G_stored_30852, _frontier_30661, _frontier_alt_30685, _frontier_use_dense_30690, _unvisited_alt_30701, _unvisited_in_dense_30704, G, H, W, bc_update, d, nS0, paths, unvisited, upd, frontier, finch_size(__frontier_30661_alt_30749, 0), finch_size(__frontier_30661_alt_30749, 1))
            end
        else
            __frontier_30661_stored_30693 = glam_dimension_size(_frontier_30661, 0)
            __frontier_30661_stored_30694 = glam_dimension_size(_frontier_30661, 1)
            _frontier_est_30695 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            _frontier_use_dense_30690 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__G_T_30672_stored_30680, __G_T_30672_stored_30777, __G_T_30672_stored_30807, __G_T_30672_stored_30837, __G_T_30672_stored_30868, __frontier_30661_alt_30749, __frontier_30661_in_dense_30752, _G_T_30672, _G_stored_30677, _G_stored_30761, _G_stored_30791, _G_stored_30821, _G_stored_30852, _frontier_30661, _frontier_alt_30685, _frontier_use_dense_30690, _unvisited_alt_30701, _unvisited_in_dense_30704, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_a1e1f93b0cfc4e46bc2da63771a67d34(__frontier_30661_stored_30693, __frontier_30661_stored_30694, __frontier_alt_30685_size_30691, __frontier_alt_30685_size_30692, __G_T_30672_stored_30680, __G_T_30672_stored_30777, __G_T_30672_stored_30807, __G_T_30672_stored_30837, __G_T_30672_stored_30868, __frontier_30661_alt_30749, __frontier_30661_in_dense_30752, _G_T_30672, _G_stored_30677, _G_stored_30761, _G_stored_30791, _G_stored_30821, _G_stored_30852, _frontier_30661, _frontier_alt_30685, _unvisited_alt_30701, _unvisited_in_dense_30704, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_est_30695, _frontier_use_dense_30690)
            __frontier_30661_stored_30693 = glam_release!(__frontier_30661_stored_30693, glam_args)
            __frontier_30661_stored_30694 = glam_release!(__frontier_30661_stored_30694, glam_args)
            __frontier_alt_30685_size_30691 = glam_release!(__frontier_alt_30685_size_30691, glam_args)
            __frontier_alt_30685_size_30692 = glam_release!(__frontier_alt_30685_size_30692, glam_args)
            _frontier_est_30695 = glam_release!(_frontier_est_30695, glam_args)
            if _frontier_use_dense_30690[]
                __frontier_alt_30685_nnz_count_30689 = glam_release!(__frontier_alt_30685_nnz_count_30689, glam_args)
                _frontier_alt_30685 = glam_release!(_frontier_alt_30685, glam_args)
                _frontier_alt_30685 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(_frontier_30661, 0), finch_size(_frontier_30661, 1), ))
                __frontier_alt_30685_nnz_count_30689 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__G_T_30672_stored_30680, __G_T_30672_stored_30777, __G_T_30672_stored_30807, __G_T_30672_stored_30837, __G_T_30672_stored_30868, __frontier_30661_alt_30749, __frontier_30661_in_dense_30752, _G_T_30672, _G_stored_30677, _G_stored_30761, _G_stored_30791, _G_stored_30821, _G_stored_30852, _frontier_30661, _frontier_alt_30685, _unvisited_alt_30701, _unvisited_in_dense_30704, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_alt_30685_nnz_count_30689, ) = kernel_6890bb0062444c80a248bba30f3e9ae2(_frontier_30661, __G_T_30672_stored_30680, __G_T_30672_stored_30777, __G_T_30672_stored_30807, __G_T_30672_stored_30837, __G_T_30672_stored_30868, __frontier_30661_alt_30749, __frontier_30661_in_dense_30752, _G_T_30672, _G_stored_30677, _G_stored_30761, _G_stored_30791, _G_stored_30821, _G_stored_30852, _unvisited_alt_30701, _unvisited_in_dense_30704, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_alt_30685, __frontier_alt_30685_nnz_count_30689, finch_size(_frontier_30661, 0), finch_size(_frontier_30661, 1))
                _frontier_use_dense_30690 = glam_release!(_frontier_use_dense_30690, glam_args)
                __frontier_alt_30685_stored_30696 = glam_nnz(_frontier_alt_30685, __frontier_alt_30685_nnz_count_30689, 0)
                __frontier_alt_30685_stored_30697 = glam_nnz(_frontier_alt_30685, __frontier_alt_30685_nnz_count_30689, 1)
                __frontier_alt_30685_size_30698 = glam_size(_frontier_alt_30685, 0)
                __frontier_alt_30685_size_30699 = glam_size(_frontier_alt_30685, 1)
                _frontier_use_dense_30690 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _frontier_to_sparse_30700 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_30672_stored_30680, __G_T_30672_stored_30777, __G_T_30672_stored_30807, __G_T_30672_stored_30837, __G_T_30672_stored_30868, __frontier_30661_alt_30749, __frontier_30661_in_dense_30752, _G_T_30672, _G_stored_30677, _G_stored_30761, _G_stored_30791, _G_stored_30821, _G_stored_30852, _frontier_30661, _frontier_alt_30685, _frontier_to_sparse_30700, _frontier_use_dense_30690, _unvisited_alt_30701, _unvisited_in_dense_30704, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_52fe667e34934eb1bb962da097778514(__frontier_alt_30685_stored_30696, __frontier_alt_30685_stored_30697, __frontier_alt_30685_size_30698, __frontier_alt_30685_size_30699, __G_T_30672_stored_30680, __G_T_30672_stored_30777, __G_T_30672_stored_30807, __G_T_30672_stored_30837, __G_T_30672_stored_30868, __frontier_30661_alt_30749, __frontier_30661_in_dense_30752, _G_T_30672, _G_stored_30677, _G_stored_30761, _G_stored_30791, _G_stored_30821, _G_stored_30852, _frontier_30661, _frontier_alt_30685, _unvisited_alt_30701, _unvisited_in_dense_30704, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_use_dense_30690, _frontier_to_sparse_30700)
                __frontier_alt_30685_size_30698 = glam_release!(__frontier_alt_30685_size_30698, glam_args)
                __frontier_alt_30685_size_30699 = glam_release!(__frontier_alt_30685_size_30699, glam_args)
                __frontier_alt_30685_stored_30696 = glam_release!(__frontier_alt_30685_stored_30696, glam_args)
                __frontier_alt_30685_stored_30697 = glam_release!(__frontier_alt_30685_stored_30697, glam_args)
                if _frontier_to_sparse_30700[]
                    _frontier_to_sparse_30700 = glam_release!(_frontier_to_sparse_30700, glam_args)
                    frontier = glam_release!(frontier, glam_args)
                    frontier = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_frontier_alt_30685, 0), finch_size(_frontier_alt_30685, 1), ))
                    (__G_T_30672_stored_30680, __G_T_30672_stored_30777, __G_T_30672_stored_30807, __G_T_30672_stored_30837, __G_T_30672_stored_30868, __frontier_30661_alt_30749, __frontier_30661_in_dense_30752, _G_T_30672, _G_stored_30677, _G_stored_30761, _G_stored_30791, _G_stored_30821, _G_stored_30852, _frontier_30661, _frontier_alt_30685, _frontier_use_dense_30690, _unvisited_alt_30701, _unvisited_in_dense_30704, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_feb0ac43f4664fb887190f2e0e2f0f9a(_frontier_alt_30685, __G_T_30672_stored_30680, __G_T_30672_stored_30777, __G_T_30672_stored_30807, __G_T_30672_stored_30837, __G_T_30672_stored_30868, __frontier_30661_alt_30749, __frontier_30661_in_dense_30752, _G_T_30672, _G_stored_30677, _G_stored_30761, _G_stored_30791, _G_stored_30821, _G_stored_30852, _frontier_30661, _frontier_use_dense_30690, _unvisited_alt_30701, _unvisited_in_dense_30704, G, H, W, bc_update, d, nS0, paths, unvisited, upd, frontier, finch_size(_frontier_alt_30685, 0), finch_size(_frontier_alt_30685, 1))
                else
                    _frontier_to_sparse_30700 = glam_release!(_frontier_to_sparse_30700, glam_args)
                end
            else
                frontier = glam_release!(frontier, glam_args)
                frontier = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_frontier_30661, 0), finch_size(_frontier_30661, 1), ))
                (__G_T_30672_stored_30680, __G_T_30672_stored_30777, __G_T_30672_stored_30807, __G_T_30672_stored_30837, __G_T_30672_stored_30868, __frontier_30661_alt_30749, __frontier_30661_in_dense_30752, _G_T_30672, _G_stored_30677, _G_stored_30761, _G_stored_30791, _G_stored_30821, _G_stored_30852, _frontier_30661, _frontier_alt_30685, _frontier_use_dense_30690, _unvisited_alt_30701, _unvisited_in_dense_30704, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_6f9a90d5cde74d3cb4a44fe7ec5db59b(_frontier_30661, __G_T_30672_stored_30680, __G_T_30672_stored_30777, __G_T_30672_stored_30807, __G_T_30672_stored_30837, __G_T_30672_stored_30868, __frontier_30661_alt_30749, __frontier_30661_in_dense_30752, _G_T_30672, _G_stored_30677, _G_stored_30761, _G_stored_30791, _G_stored_30821, _G_stored_30852, _frontier_alt_30685, _frontier_use_dense_30690, _unvisited_alt_30701, _unvisited_in_dense_30704, G, H, W, bc_update, d, nS0, paths, unvisited, upd, frontier, finch_size(_frontier_30661, 0), finch_size(_frontier_30661, 1))
            end
        end
        _frontier_in_dense_30688 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (__G_T_30672_stored_30680, __G_T_30672_stored_30777, __G_T_30672_stored_30807, __G_T_30672_stored_30837, __G_T_30672_stored_30868, __frontier_30661_alt_30749, __frontier_30661_in_dense_30752, _G_T_30672, _G_stored_30677, _G_stored_30761, _G_stored_30791, _G_stored_30821, _G_stored_30852, _frontier_30661, _frontier_alt_30685, _frontier_in_dense_30688, _frontier_use_dense_30690, _unvisited_alt_30701, _unvisited_in_dense_30704, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_78672b1149e8421a9d0ec548e0695dfa(_frontier_use_dense_30690, __G_T_30672_stored_30680, __G_T_30672_stored_30777, __G_T_30672_stored_30807, __G_T_30672_stored_30837, __G_T_30672_stored_30868, __frontier_30661_alt_30749, __frontier_30661_in_dense_30752, _G_T_30672, _G_stored_30677, _G_stored_30761, _G_stored_30791, _G_stored_30821, _G_stored_30852, _frontier_30661, _frontier_alt_30685, _unvisited_alt_30701, _unvisited_in_dense_30704, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_in_dense_30688)
        if _frontier_use_dense_30690[]
            _frontier_use_dense_30690 = glam_release!(_frontier_use_dense_30690, glam_args)
            nonempty = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__G_T_30672_stored_30680, __G_T_30672_stored_30777, __G_T_30672_stored_30807, __G_T_30672_stored_30837, __G_T_30672_stored_30868, __frontier_30661_alt_30749, __frontier_30661_in_dense_30752, _G_T_30672, _G_stored_30677, _G_stored_30761, _G_stored_30791, _G_stored_30821, _G_stored_30852, _frontier_30661, _frontier_alt_30685, _frontier_in_dense_30688, _unvisited_alt_30701, _unvisited_in_dense_30704, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, ) = kernel_077bd9d355004d0a9523a860a41b420f(_frontier_alt_30685, __G_T_30672_stored_30680, __G_T_30672_stored_30777, __G_T_30672_stored_30807, __G_T_30672_stored_30837, __G_T_30672_stored_30868, __frontier_30661_alt_30749, __frontier_30661_in_dense_30752, _G_T_30672, _G_stored_30677, _G_stored_30761, _G_stored_30791, _G_stored_30821, _G_stored_30852, _frontier_30661, _frontier_in_dense_30688, _unvisited_alt_30701, _unvisited_in_dense_30704, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, nonempty, finch_size(_frontier_alt_30685, 0), finch_size(_frontier_alt_30685, 1))
        else
            _frontier_use_dense_30690 = glam_release!(_frontier_use_dense_30690, glam_args)
            nonempty = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__G_T_30672_stored_30680, __G_T_30672_stored_30777, __G_T_30672_stored_30807, __G_T_30672_stored_30837, __G_T_30672_stored_30868, __frontier_30661_alt_30749, __frontier_30661_in_dense_30752, _G_T_30672, _G_stored_30677, _G_stored_30761, _G_stored_30791, _G_stored_30821, _G_stored_30852, _frontier_30661, _frontier_alt_30685, _frontier_in_dense_30688, _unvisited_alt_30701, _unvisited_in_dense_30704, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, ) = kernel_0ae2e543446c41fcb64f32b28e45075e(frontier, __G_T_30672_stored_30680, __G_T_30672_stored_30777, __G_T_30672_stored_30807, __G_T_30672_stored_30837, __G_T_30672_stored_30868, __frontier_30661_alt_30749, __frontier_30661_in_dense_30752, _G_T_30672, _G_stored_30677, _G_stored_30761, _G_stored_30791, _G_stored_30821, _G_stored_30852, _frontier_30661, _frontier_alt_30685, _frontier_in_dense_30688, _unvisited_alt_30701, _unvisited_in_dense_30704, G, H, W, bc_update, d, nS0, paths, unvisited, upd, nonempty, finch_size(frontier, 0), finch_size(frontier, 1))
        end
    end
    nonempty = glam_release!(nonempty, glam_args)
    ___frontier_30661_alt_30749_nnz_count_30753 = glam_release!(___frontier_30661_alt_30749_nnz_count_30753, glam_args)
    __G_T_30672_stored_30680 = glam_release!(__G_T_30672_stored_30680, glam_args)
    __G_T_30672_stored_30777 = glam_release!(__G_T_30672_stored_30777, glam_args)
    __G_T_30672_stored_30807 = glam_release!(__G_T_30672_stored_30807, glam_args)
    __G_T_30672_stored_30837 = glam_release!(__G_T_30672_stored_30837, glam_args)
    __G_T_30672_stored_30868 = glam_release!(__G_T_30672_stored_30868, glam_args)
    __frontier_30661_alt_30749 = glam_release!(__frontier_30661_alt_30749, glam_args)
    __frontier_alt_30685_nnz_count_30689 = glam_release!(__frontier_alt_30685_nnz_count_30689, glam_args)
    _G_T_30672 = glam_release!(_G_T_30672, glam_args)
    _G_stored_30677 = glam_release!(_G_stored_30677, glam_args)
    _G_stored_30761 = glam_release!(_G_stored_30761, glam_args)
    _G_stored_30791 = glam_release!(_G_stored_30791, glam_args)
    _G_stored_30821 = glam_release!(_G_stored_30821, glam_args)
    _G_stored_30852 = glam_release!(_G_stored_30852, glam_args)
    _frontier_30661 = glam_release!(_frontier_30661, glam_args)
    _frontier_alt_30685 = glam_release!(_frontier_alt_30685, glam_args)
    _unvisited_alt_30701 = glam_release!(_unvisited_alt_30701, glam_args)
    _unvisited_nnz_count_30705 = glam_release!(_unvisited_nnz_count_30705, glam_args)
    frontier = glam_release!(frontier, glam_args)
    unvisited = glam_release!(unvisited, glam_args)
    if _frontier_in_dense_30688[]
        _frontier_in_dense_30688 = glam_release!(_frontier_in_dense_30688, glam_args)
    else
        _frontier_in_dense_30688 = glam_release!(_frontier_in_dense_30688, glam_args)
    end
    _unvisited_in_alt_30748 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (__frontier_30661_in_dense_30752, _unvisited_in_alt_30748, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_3903e0a647bf43e597517d46ecc60b17(_unvisited_in_dense_30704, __frontier_30661_in_dense_30752, G, H, W, bc_update, d, nS0, paths, upd, _unvisited_in_alt_30748)
    _unvisited_in_dense_30704 = glam_release!(_unvisited_in_dense_30704, glam_args)
    if _unvisited_in_alt_30748[]
        _unvisited_in_alt_30748 = glam_release!(_unvisited_in_alt_30748, glam_args)
    else
        _unvisited_in_alt_30748 = glam_release!(_unvisited_in_alt_30748, glam_args)
    end
    if __frontier_30661_in_dense_30752[]
        __frontier_30661_in_dense_30752 = glam_release!(__frontier_30661_in_dense_30752, glam_args)
    else
        __frontier_30661_in_dense_30752 = glam_release!(__frontier_30661_in_dense_30752, glam_args)
    end
    _condition_30669 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (_condition_30669, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_f603f749e38f43639abf98bf36224e4e(bc_update, d, G, H, W, nS0, paths, upd, _condition_30669, finch_size(bc_update, 0), finch_size(bc_update, 1))
    _init_arg_30877 = glam_size(W, 0)
    _init_arg_30878 = glam_size(W, 1)
    _W_alt_30876 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(_init_arg_30877[]) * Int(_init_arg_30878[]))), Int(_init_arg_30878[])), Int(_init_arg_30877[])))
    _init_arg_30877 = glam_release!(_init_arg_30877, glam_args)
    _init_arg_30878 = glam_release!(_init_arg_30878, glam_args)
    __W_alt_30876_nnz_count_30880 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
    __W_alt_30876_nnz_count_30880 = glam_release!(__W_alt_30876_nnz_count_30880, glam_args)
    _W_in_dense_30879 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (_W_alt_30876, _W_in_dense_30879, _condition_30669, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_e3fad85b361543119799001294f5263b(_W_alt_30876, _condition_30669, G, H, W, bc_update, d, nS0, paths, upd, _W_in_dense_30879)
    _init_arg_30893 = glam_size(upd, 0)
    _init_arg_30894 = glam_size(upd, 1)
    _upd_alt_30892 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(_init_arg_30893[]) * Int(_init_arg_30894[]))), Int(_init_arg_30894[])), Int(_init_arg_30893[])))
    _init_arg_30893 = glam_release!(_init_arg_30893, glam_args)
    _init_arg_30894 = glam_release!(_init_arg_30894, glam_args)
    __upd_alt_30892_nnz_count_30896 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
    __upd_alt_30892_nnz_count_30896 = glam_release!(__upd_alt_30892_nnz_count_30896, glam_args)
    _upd_in_dense_30895 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (_W_alt_30876, _W_in_dense_30879, _condition_30669, _upd_alt_30892, _upd_in_dense_30895, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_f0d3242bb4574a32b578664a30a25286(_W_alt_30876, _W_in_dense_30879, _condition_30669, _upd_alt_30892, G, H, W, bc_update, d, nS0, paths, upd, _upd_in_dense_30895)
    while _condition_30669[]
        _condition_30669 = glam_release!(_condition_30669, glam_args)
        _H_size_30656 = glam_size(H, 1)
        _W_in_dense_30879 = glam_release!(_W_in_dense_30879, glam_args)
        _upd_in_dense_30895 = glam_release!(_upd_in_dense_30895, glam_args)
        _H_size_30657 = glam_size(H, 2)
        _H_slice_30655 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, fill(Bool(false), 0)), Int(_H_size_30657[]), Finch.PlusOneVector(zeros(Int64, Int(_H_size_30656[]) + 1)), Finch.PlusOneVector(Int64[])), Int(_H_size_30656[])))
        _init_arg_30670 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        (_H_size_30656, _H_size_30657, _H_slice_30655, _W_alt_30876, _upd_alt_30892, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_5b064b4ddc3445b4bb2c047878a5ab18(d, _H_slice_30655, H, _H_size_30656, _H_size_30657, _W_alt_30876, _upd_alt_30892, G, W, bc_update, nS0, paths, upd, _init_arg_30670, finch_size(H, 1), finch_size(H, 2))
        _init_arg_30670 = glam_release!(_init_arg_30670, glam_args)
        __W_alt_30876_size_30882 = glam_size(_W_alt_30876, 0)
        __W_alt_30876_size_30883 = glam_size(_W_alt_30876, 1)
        __H_slice_30655_stored_30884 = glam_dimension_size(_H_slice_30655, 0)
        __H_slice_30655_stored_30885 = glam_dimension_size(_H_slice_30655, 1)
        _W_est_30886 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
        _W_use_dense_30881 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (_H_size_30656, _H_size_30657, _H_slice_30655, _W_alt_30876, _W_use_dense_30881, _upd_alt_30892, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_2bae81af249247438dd722c9f0f89c8c(__H_slice_30655_stored_30884, __H_slice_30655_stored_30885, __W_alt_30876_size_30882, __W_alt_30876_size_30883, _H_size_30656, _H_size_30657, _H_slice_30655, _W_alt_30876, _upd_alt_30892, G, H, W, bc_update, d, nS0, paths, upd, _W_est_30886, _W_use_dense_30881)
        __H_slice_30655_stored_30884 = glam_release!(__H_slice_30655_stored_30884, glam_args)
        __H_slice_30655_stored_30885 = glam_release!(__H_slice_30655_stored_30885, glam_args)
        __W_alt_30876_size_30882 = glam_release!(__W_alt_30876_size_30882, glam_args)
        __W_alt_30876_size_30883 = glam_release!(__W_alt_30876_size_30883, glam_args)
        _W_est_30886 = glam_release!(_W_est_30886, glam_args)
        if _W_use_dense_30881[]
            _W_alt_30876 = glam_release!(_W_alt_30876, glam_args)
            _W_alt_30876 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(_H_slice_30655, 0), finch_size(_H_slice_30655, 1), ))
            __W_alt_30876_nnz_count_30880 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (_H_size_30656, _H_size_30657, _W_alt_30876, _upd_alt_30892, G, H, W, bc_update, d, nS0, paths, upd, __W_alt_30876_nnz_count_30880, ) = kernel_7899d628b76f406db538b22a45e2e925(_H_slice_30655, bc_update, paths, _H_size_30656, _H_size_30657, _upd_alt_30892, G, H, W, d, nS0, upd, _W_alt_30876, __W_alt_30876_nnz_count_30880, finch_size(_H_slice_30655, 0), finch_size(_H_slice_30655, 1))
            _H_slice_30655 = glam_release!(_H_slice_30655, glam_args)
            _W_use_dense_30881 = glam_release!(_W_use_dense_30881, glam_args)
            __W_alt_30876_stored_30887 = glam_nnz(_W_alt_30876, __W_alt_30876_nnz_count_30880, 0)
            __W_alt_30876_stored_30888 = glam_nnz(_W_alt_30876, __W_alt_30876_nnz_count_30880, 1)
            __W_alt_30876_nnz_count_30880 = glam_release!(__W_alt_30876_nnz_count_30880, glam_args)
            __W_alt_30876_size_30889 = glam_size(_W_alt_30876, 0)
            __W_alt_30876_size_30890 = glam_size(_W_alt_30876, 1)
            _W_use_dense_30881 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            _W_to_sparse_30891 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_H_size_30656, _H_size_30657, _W_alt_30876, _W_to_sparse_30891, _W_use_dense_30881, _upd_alt_30892, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_f7edcb7e0553442cb813ec9b6eb0b00a(__W_alt_30876_stored_30887, __W_alt_30876_stored_30888, __W_alt_30876_size_30889, __W_alt_30876_size_30890, _H_size_30656, _H_size_30657, _W_alt_30876, _upd_alt_30892, G, H, W, bc_update, d, nS0, paths, upd, _W_use_dense_30881, _W_to_sparse_30891)
            __W_alt_30876_size_30889 = glam_release!(__W_alt_30876_size_30889, glam_args)
            __W_alt_30876_size_30890 = glam_release!(__W_alt_30876_size_30890, glam_args)
            __W_alt_30876_stored_30887 = glam_release!(__W_alt_30876_stored_30887, glam_args)
            __W_alt_30876_stored_30888 = glam_release!(__W_alt_30876_stored_30888, glam_args)
            if _W_to_sparse_30891[]
                _W_to_sparse_30891 = glam_release!(_W_to_sparse_30891, glam_args)
                W = glam_release!(W, glam_args)
                W = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_W_alt_30876, 0), finch_size(_W_alt_30876, 1), ))
                (_H_size_30656, _H_size_30657, _W_alt_30876, _W_use_dense_30881, _upd_alt_30892, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_293e07c8c3cb495f8ea2eda9dbb2365e(_W_alt_30876, _H_size_30656, _H_size_30657, _W_use_dense_30881, _upd_alt_30892, G, H, bc_update, d, nS0, paths, upd, W, finch_size(_W_alt_30876, 0), finch_size(_W_alt_30876, 1))
            else
                _W_to_sparse_30891 = glam_release!(_W_to_sparse_30891, glam_args)
            end
        else
            W = glam_release!(W, glam_args)
            W = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_H_slice_30655, 0), finch_size(_H_slice_30655, 1), ))
            (_H_size_30656, _H_size_30657, _W_alt_30876, _W_use_dense_30881, _upd_alt_30892, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_b16cb97044e14433b85eb5e3f6346384(_H_slice_30655, bc_update, paths, _H_size_30656, _H_size_30657, _W_alt_30876, _W_use_dense_30881, _upd_alt_30892, G, H, d, nS0, upd, W, finch_size(_H_slice_30655, 0), finch_size(_H_slice_30655, 1))
            _H_slice_30655 = glam_release!(_H_slice_30655, glam_args)
        end
        _W_in_dense_30879 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (_H_size_30656, _H_size_30657, _W_alt_30876, _W_in_dense_30879, _W_use_dense_30881, _upd_alt_30892, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_0eb08bcf51a849518e6deba013411de0(_W_use_dense_30881, _H_size_30656, _H_size_30657, _W_alt_30876, _upd_alt_30892, G, H, W, bc_update, d, nS0, paths, upd, _W_in_dense_30879)
        _H_slice_30658 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, fill(Bool(false), 0)), Int(_H_size_30657[]), Finch.PlusOneVector(zeros(Int64, Int(_H_size_30656[]) + 1)), Finch.PlusOneVector(Int64[])), Int(_H_size_30656[])))
        _H_size_30656 = glam_release!(_H_size_30656, glam_args)
        _H_size_30657 = glam_release!(_H_size_30657, glam_args)
        _init_arg_30671 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        (_H_slice_30658, _W_alt_30876, _W_in_dense_30879, _W_use_dense_30881, _upd_alt_30892, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_2f4bf1521ba04a10add6ccdf4d6d3869(d, _H_slice_30658, H, _W_alt_30876, _W_in_dense_30879, _W_use_dense_30881, _upd_alt_30892, G, W, bc_update, nS0, paths, upd, _init_arg_30671, finch_size(H, 1), finch_size(H, 2))
        _init_arg_30671 = glam_release!(_init_arg_30671, glam_args)
        if _W_use_dense_30881[]
            _W_use_dense_30881 = glam_release!(_W_use_dense_30881, glam_args)
            __upd_alt_30892_size_30898 = glam_size(_upd_alt_30892, 0)
            __upd_alt_30892_size_30899 = glam_size(_upd_alt_30892, 1)
            __H_slice_30658_stored_30900 = glam_dimension_size(_H_slice_30658, 0)
            __H_slice_30658_stored_30901 = glam_dimension_size(_H_slice_30658, 1)
            _upd_est_30902 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            _upd_use_dense_30897 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_H_slice_30658, _W_alt_30876, _W_in_dense_30879, _upd_alt_30892, _upd_use_dense_30897, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_4e339e107f3f4546b5874d893f5baef5(__H_slice_30658_stored_30900, __H_slice_30658_stored_30901, __upd_alt_30892_size_30898, __upd_alt_30892_size_30899, _H_slice_30658, _W_alt_30876, _W_in_dense_30879, _upd_alt_30892, G, H, W, bc_update, d, nS0, paths, upd, _upd_est_30902, _upd_use_dense_30897)
            __H_slice_30658_stored_30900 = glam_release!(__H_slice_30658_stored_30900, glam_args)
            __H_slice_30658_stored_30901 = glam_release!(__H_slice_30658_stored_30901, glam_args)
            __upd_alt_30892_size_30898 = glam_release!(__upd_alt_30892_size_30898, glam_args)
            __upd_alt_30892_size_30899 = glam_release!(__upd_alt_30892_size_30899, glam_args)
            _upd_est_30902 = glam_release!(_upd_est_30902, glam_args)
            if _upd_use_dense_30897[]
                _upd_alt_30892 = glam_release!(_upd_alt_30892, glam_args)
                _upd_alt_30892 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(_H_slice_30658, 0), finch_size(_H_slice_30658, 1), ))
                __upd_alt_30892_nnz_count_30896 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (_W_alt_30876, _W_in_dense_30879, _upd_alt_30892, G, H, W, bc_update, d, nS0, paths, upd, __upd_alt_30892_nnz_count_30896, ) = kernel_e892fcd939c0425eb15f2f6bc0c701fd(_H_slice_30658, G, _W_alt_30876, _W_in_dense_30879, H, W, bc_update, d, nS0, paths, upd, _upd_alt_30892, __upd_alt_30892_nnz_count_30896, finch_size(_H_slice_30658, 0), finch_size(_H_slice_30658, 1), finch_size(G, 1))
                _H_slice_30658 = glam_release!(_H_slice_30658, glam_args)
                _upd_use_dense_30897 = glam_release!(_upd_use_dense_30897, glam_args)
                __upd_alt_30892_stored_30903 = glam_nnz(_upd_alt_30892, __upd_alt_30892_nnz_count_30896, 0)
                __upd_alt_30892_stored_30904 = glam_nnz(_upd_alt_30892, __upd_alt_30892_nnz_count_30896, 1)
                __upd_alt_30892_nnz_count_30896 = glam_release!(__upd_alt_30892_nnz_count_30896, glam_args)
                __upd_alt_30892_size_30905 = glam_size(_upd_alt_30892, 0)
                __upd_alt_30892_size_30906 = glam_size(_upd_alt_30892, 1)
                _upd_use_dense_30897 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _upd_to_sparse_30907 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_W_alt_30876, _W_in_dense_30879, _upd_alt_30892, _upd_to_sparse_30907, _upd_use_dense_30897, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_911ed59722de496d8133f73f6cd812e3(__upd_alt_30892_stored_30903, __upd_alt_30892_stored_30904, __upd_alt_30892_size_30905, __upd_alt_30892_size_30906, _W_alt_30876, _W_in_dense_30879, _upd_alt_30892, G, H, W, bc_update, d, nS0, paths, upd, _upd_use_dense_30897, _upd_to_sparse_30907)
                __upd_alt_30892_size_30905 = glam_release!(__upd_alt_30892_size_30905, glam_args)
                __upd_alt_30892_size_30906 = glam_release!(__upd_alt_30892_size_30906, glam_args)
                __upd_alt_30892_stored_30903 = glam_release!(__upd_alt_30892_stored_30903, glam_args)
                __upd_alt_30892_stored_30904 = glam_release!(__upd_alt_30892_stored_30904, glam_args)
                if _upd_to_sparse_30907[]
                    _upd_to_sparse_30907 = glam_release!(_upd_to_sparse_30907, glam_args)
                    upd = glam_release!(upd, glam_args)
                    upd = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_upd_alt_30892, 0), finch_size(_upd_alt_30892, 1), ))
                    (_W_alt_30876, _W_in_dense_30879, _upd_alt_30892, _upd_use_dense_30897, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_06b6622d56d740f6a8c97e536ca658be(_upd_alt_30892, _W_alt_30876, _W_in_dense_30879, _upd_use_dense_30897, G, H, W, bc_update, d, nS0, paths, upd, finch_size(_upd_alt_30892, 0), finch_size(_upd_alt_30892, 1))
                else
                    _upd_to_sparse_30907 = glam_release!(_upd_to_sparse_30907, glam_args)
                end
            else
                upd = glam_release!(upd, glam_args)
                upd = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_H_slice_30658, 0), finch_size(_H_slice_30658, 1), ))
                (_W_alt_30876, _W_in_dense_30879, _upd_alt_30892, _upd_use_dense_30897, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_3ae5c32b384342669abbb668027e753f(_H_slice_30658, G, _W_alt_30876, _W_in_dense_30879, _upd_alt_30892, _upd_use_dense_30897, H, W, bc_update, d, nS0, paths, upd, finch_size(_H_slice_30658, 0), finch_size(_H_slice_30658, 1), finch_size(G, 1))
                _H_slice_30658 = glam_release!(_H_slice_30658, glam_args)
            end
            _upd_in_dense_30895 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_W_alt_30876, _W_in_dense_30879, _upd_alt_30892, _upd_in_dense_30895, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_629e61ced59b4985aca421cf5adff1fa(_upd_use_dense_30897, _W_alt_30876, _W_in_dense_30879, _upd_alt_30892, G, H, W, bc_update, d, nS0, paths, upd, _upd_in_dense_30895)
            _upd_use_dense_30897 = glam_release!(_upd_use_dense_30897, glam_args)
        else
            _W_use_dense_30881 = glam_release!(_W_use_dense_30881, glam_args)
            __upd_alt_30892_size_30909 = glam_size(_upd_alt_30892, 0)
            __upd_alt_30892_size_30910 = glam_size(_upd_alt_30892, 1)
            __H_slice_30658_stored_30911 = glam_dimension_size(_H_slice_30658, 0)
            __H_slice_30658_stored_30912 = glam_dimension_size(_H_slice_30658, 1)
            _upd_est_30913 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            _upd_use_dense_30908 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_H_slice_30658, _W_alt_30876, _W_in_dense_30879, _upd_alt_30892, _upd_use_dense_30908, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_4e339e107f3f4546b5874d893f5baef5(__H_slice_30658_stored_30911, __H_slice_30658_stored_30912, __upd_alt_30892_size_30909, __upd_alt_30892_size_30910, _H_slice_30658, _W_alt_30876, _W_in_dense_30879, _upd_alt_30892, G, H, W, bc_update, d, nS0, paths, upd, _upd_est_30913, _upd_use_dense_30908)
            __H_slice_30658_stored_30911 = glam_release!(__H_slice_30658_stored_30911, glam_args)
            __H_slice_30658_stored_30912 = glam_release!(__H_slice_30658_stored_30912, glam_args)
            __upd_alt_30892_size_30909 = glam_release!(__upd_alt_30892_size_30909, glam_args)
            __upd_alt_30892_size_30910 = glam_release!(__upd_alt_30892_size_30910, glam_args)
            _upd_est_30913 = glam_release!(_upd_est_30913, glam_args)
            if _upd_use_dense_30908[]
                _upd_alt_30892 = glam_release!(_upd_alt_30892, glam_args)
                _upd_alt_30892 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(_H_slice_30658, 0), finch_size(_H_slice_30658, 1), ))
                __upd_alt_30892_nnz_count_30896 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (_W_alt_30876, _W_in_dense_30879, _upd_alt_30892, G, H, W, bc_update, d, nS0, paths, upd, __upd_alt_30892_nnz_count_30896, ) = kernel_d07eb38a5dd546198370313d4f4e95b2(_H_slice_30658, G, W, _W_alt_30876, _W_in_dense_30879, H, bc_update, d, nS0, paths, upd, _upd_alt_30892, __upd_alt_30892_nnz_count_30896, finch_size(_H_slice_30658, 0), finch_size(_H_slice_30658, 1), finch_size(G, 1))
                _H_slice_30658 = glam_release!(_H_slice_30658, glam_args)
                _upd_use_dense_30908 = glam_release!(_upd_use_dense_30908, glam_args)
                __upd_alt_30892_stored_30914 = glam_nnz(_upd_alt_30892, __upd_alt_30892_nnz_count_30896, 0)
                __upd_alt_30892_stored_30915 = glam_nnz(_upd_alt_30892, __upd_alt_30892_nnz_count_30896, 1)
                __upd_alt_30892_nnz_count_30896 = glam_release!(__upd_alt_30892_nnz_count_30896, glam_args)
                __upd_alt_30892_size_30916 = glam_size(_upd_alt_30892, 0)
                __upd_alt_30892_size_30917 = glam_size(_upd_alt_30892, 1)
                _upd_use_dense_30908 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _upd_to_sparse_30918 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_W_alt_30876, _W_in_dense_30879, _upd_alt_30892, _upd_to_sparse_30918, _upd_use_dense_30908, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_911ed59722de496d8133f73f6cd812e3(__upd_alt_30892_stored_30914, __upd_alt_30892_stored_30915, __upd_alt_30892_size_30916, __upd_alt_30892_size_30917, _W_alt_30876, _W_in_dense_30879, _upd_alt_30892, G, H, W, bc_update, d, nS0, paths, upd, _upd_use_dense_30908, _upd_to_sparse_30918)
                __upd_alt_30892_size_30916 = glam_release!(__upd_alt_30892_size_30916, glam_args)
                __upd_alt_30892_size_30917 = glam_release!(__upd_alt_30892_size_30917, glam_args)
                __upd_alt_30892_stored_30914 = glam_release!(__upd_alt_30892_stored_30914, glam_args)
                __upd_alt_30892_stored_30915 = glam_release!(__upd_alt_30892_stored_30915, glam_args)
                if _upd_to_sparse_30918[]
                    _upd_to_sparse_30918 = glam_release!(_upd_to_sparse_30918, glam_args)
                    upd = glam_release!(upd, glam_args)
                    upd = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_upd_alt_30892, 0), finch_size(_upd_alt_30892, 1), ))
                    (_W_alt_30876, _W_in_dense_30879, _upd_alt_30892, _upd_use_dense_30908, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_06b6622d56d740f6a8c97e536ca658be(_upd_alt_30892, _W_alt_30876, _W_in_dense_30879, _upd_use_dense_30908, G, H, W, bc_update, d, nS0, paths, upd, finch_size(_upd_alt_30892, 0), finch_size(_upd_alt_30892, 1))
                else
                    _upd_to_sparse_30918 = glam_release!(_upd_to_sparse_30918, glam_args)
                end
            else
                upd = glam_release!(upd, glam_args)
                upd = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_H_slice_30658, 0), finch_size(_H_slice_30658, 1), ))
                (_W_alt_30876, _W_in_dense_30879, _upd_alt_30892, _upd_use_dense_30908, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_a2c884e865574525873c895db9ce7072(_H_slice_30658, G, W, _W_alt_30876, _W_in_dense_30879, _upd_alt_30892, _upd_use_dense_30908, H, bc_update, d, nS0, paths, upd, finch_size(_H_slice_30658, 0), finch_size(_H_slice_30658, 1), finch_size(G, 1))
                _H_slice_30658 = glam_release!(_H_slice_30658, glam_args)
            end
            _upd_in_dense_30895 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_W_alt_30876, _W_in_dense_30879, _upd_alt_30892, _upd_in_dense_30895, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_629e61ced59b4985aca421cf5adff1fa(_upd_use_dense_30908, _W_alt_30876, _W_in_dense_30879, _upd_alt_30892, G, H, W, bc_update, d, nS0, paths, upd, _upd_in_dense_30895)
            _upd_use_dense_30908 = glam_release!(_upd_use_dense_30908, glam_args)
        end
        if _upd_in_dense_30895[]
            (_W_alt_30876, _W_in_dense_30879, _upd_alt_30892, _upd_in_dense_30895, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_d23f71e733ee4edda348f9dd9d3b9b9d(bc_update, _upd_alt_30892, paths, _W_alt_30876, _W_in_dense_30879, _upd_in_dense_30895, G, H, W, d, nS0, upd, finch_size(bc_update, 0), finch_size(bc_update, 1))
        else
            (_W_alt_30876, _W_in_dense_30879, _upd_alt_30892, _upd_in_dense_30895, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_dd1cdc6ff58e4e53a154aa0ddb23c39e(bc_update, upd, paths, _W_alt_30876, _W_in_dense_30879, _upd_alt_30892, _upd_in_dense_30895, G, H, W, d, nS0, finch_size(bc_update, 0), finch_size(bc_update, 1))
        end
        _d_30666 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        _condition_30669 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        glam_release!(d, glam_args)
        (_W_alt_30876, _W_in_dense_30879, _condition_30669, _upd_alt_30892, _upd_in_dense_30895, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_0f63d298618b4a558414421e2fbdef8b(d, _W_alt_30876, _W_in_dense_30879, _upd_alt_30892, _upd_in_dense_30895, G, H, W, bc_update, nS0, paths, upd, _d_30666, _condition_30669)
    end
    _condition_30669 = glam_release!(_condition_30669, glam_args)
    _W_alt_30876 = glam_release!(_W_alt_30876, glam_args)
    _upd_alt_30892 = glam_release!(_upd_alt_30892, glam_args)
    H = glam_release!(H, glam_args)
    W = glam_release!(W, glam_args)
    d = glam_release!(d, glam_args)
    paths = glam_release!(paths, glam_args)
    upd = glam_release!(upd, glam_args)
    if _W_in_dense_30879[]
        _W_in_dense_30879 = glam_release!(_W_in_dense_30879, glam_args)
    else
        _W_in_dense_30879 = glam_release!(_W_in_dense_30879, glam_args)
    end
    if _upd_in_dense_30895[]
        _upd_in_dense_30895 = glam_release!(_upd_in_dense_30895, glam_args)
    else
        _upd_in_dense_30895 = glam_release!(_upd_in_dense_30895, glam_args)
    end
    centrality = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(bc_update, 1), ))
    _centrality_30664 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(bc_update, 1), ))
    glam_release!(centrality, glam_args)
    (centrality, ) = kernel_4d150c0928f744a2b2175503eecc30d1(bc_update, nS0, centrality, _centrality_30664, finch_size(bc_update, 0), finch_size(bc_update, 1))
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
