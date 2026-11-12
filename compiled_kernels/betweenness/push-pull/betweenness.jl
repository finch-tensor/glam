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
# arguments: S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_nnz_count#30825 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, #unvisited_nnz_count#30825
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
    Finch.@finch_kernel function kernel_7c2261c31c8d4ef4bc6b8656fe6ab49f_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v17,v18)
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

function kernel_7c2261c31c8d4ef4bc6b8656fe6ab49f(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v17, v18)
    glam_s_v7 = Finch.Scalar{0, Int64}(glam_scalar_value(v7))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_results = kernel_7c2261c31c8d4ef4bc6b8656fe6ab49f_scalars(v0, v1, v2, v3, v4, v5, v6, glam_s_v7, v8, v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, v17, v18)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    return map(x -> x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v7 ? v7 : x, glam_results)
end

# block kernel 1
# arguments: ##G_T#30792_stored#30800 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#30792 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30781 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30805 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_in_dense#30808 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30792_stored#30800, #G_T#30792, #G_stored#30797, #frontier#30781, #frontier_alt#30805, #frontier_in_dense#30808, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_e7ec6906baee4010a455af6393c3d6f3_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v16[] := false
        return v0,v1,v2,v3,v4,v16,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

function kernel_e7ec6906baee4010a455af6393c3d6f3(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{false, Bool}(glam_scalar_value(v12))
    glam_s_v16 = Finch.Scalar{false, Bool}(glam_scalar_value(v16))
    glam_results = kernel_e7ec6906baee4010a455af6393c3d6f3_scalars(glam_s_v0, v1, glam_s_v2, v3, v4, v5, v6, v7, v8, glam_s_v9, v10, glam_s_v11, glam_s_v12, v13, v14, v15, glam_s_v16)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v16, glam_s_v16)
    return map(x -> x === glam_s_v16 ? v16 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v9 ? v9 : x === glam_s_v2 ? v2 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 2
# arguments: ##G_T#30792_stored#30800 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#30792 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30781 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30805 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_in_dense#30808 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#30821 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_dense#30824 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30792_stored#30800, #G_T#30792, #G_stored#30797, #frontier#30781, #frontier_alt#30805, #frontier_in_dense#30808, #unvisited_alt#30821, #unvisited_in_dense#30824, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_11d682b36ba348c5a44b26c2c37c8d85_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v18[] := true
        return v0,v1,v2,v3,v4,v5,v6,v18,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17
    end
end)

function kernel_11d682b36ba348c5a44b26c2c37c8d85(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{false, Bool}(glam_scalar_value(v14))
    glam_s_v18 = Finch.Scalar{false, Bool}(glam_scalar_value(v18))
    glam_results = kernel_11d682b36ba348c5a44b26c2c37c8d85_scalars(glam_s_v0, v1, glam_s_v2, v3, v4, glam_s_v5, v6, v7, v8, v9, v10, glam_s_v11, v12, glam_s_v13, glam_s_v14, v15, v16, v17, glam_s_v18)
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
# arguments: ##G_T#30792_stored#30800 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30781_alt#30869 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30792 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30781 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30805 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_in_dense#30808 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#30821 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30824 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30781_in_dense#30872 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30792_stored#30800, ##frontier#30781_alt#30869, ##frontier#30781_in_dense#30872, #G_T#30792, #G_stored#30797, #frontier#30781, #frontier_alt#30805, #frontier_in_dense#30808, #unvisited_alt#30821, #unvisited_in_dense#30824, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_4856368d33a94ce0ab9d358c281a8f11_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v20[] := false
        return v0,v1,v20,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19
    end
end)

function kernel_4856368d33a94ce0ab9d358c281a8f11(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v8 = Finch.Scalar{false, Bool}(glam_scalar_value(v8))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_s_v15 = Finch.Scalar{0, Int64}(glam_scalar_value(v15))
    glam_s_v16 = Finch.Scalar{false, Bool}(glam_scalar_value(v16))
    glam_s_v20 = Finch.Scalar{false, Bool}(glam_scalar_value(v20))
    glam_results = kernel_4856368d33a94ce0ab9d358c281a8f11_scalars(glam_s_v0, v1, v2, glam_s_v3, v4, v5, glam_s_v6, v7, glam_s_v8, v9, v10, v11, v12, glam_s_v13, v14, glam_s_v15, glam_s_v16, v17, v18, v19, glam_s_v20)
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
# arguments: d :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#30792_stored#30800 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30897 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30927 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30988 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30781_alt#30869 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30792 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30881 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30911 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30781 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30805 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_in_dense#30808 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#30821 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30824 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#30792_stored#30800, ##G_T#30792_stored#30897, ##G_T#30792_stored#30927, ##G_T#30792_stored#30957, ##G_T#30792_stored#30988, ##frontier#30781_alt#30869, #G_T#30792, #G_stored#30797, #G_stored#30881, #G_stored#30911, #G_stored#30941, #G_stored#30972, #frontier#30781, #frontier_alt#30805, #frontier_in_dense#30808, #unvisited_alt#30821, #unvisited_in_dense#30824, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_30ca5c23ed3d4f48ba3a08d5d63bf05a_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26)
        v0[] += 1
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v0,v22,v23,v24,v25,v26
    end
end)

function kernel_30ca5c23ed3d4f48ba3a08d5d63bf05a(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26)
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
    glam_results = kernel_30ca5c23ed3d4f48ba3a08d5d63bf05a_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, glam_s_v15, v16, glam_s_v17, v18, v19, v20, v21, v22, glam_s_v23, v24, v25, v26)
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
# arguments: paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30805 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), ##G_T#30792_stored#30800 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30897 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30927 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30988 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30781_alt#30869 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30792 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30881 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30911 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30781 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30821 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30824 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #init_arg#30788 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#30792_stored#30800, ##G_T#30792_stored#30897, ##G_T#30792_stored#30927, ##G_T#30792_stored#30957, ##G_T#30792_stored#30988, ##frontier#30781_alt#30869, #G_T#30792, #G_stored#30797, #G_stored#30881, #G_stored#30911, #G_stored#30941, #G_stored#30972, #frontier#30781, #frontier_alt#30805, #unvisited_alt#30821, #unvisited_in_dense#30824, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v2 = Finch.Scalar{0, Int64}(0)
        v3 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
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
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Scalar{false, Bool}(false)
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v23 = Finch.Scalar{0, Int64}(0)
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v26 = Finch.Scalar{0, Int64}(0)
        v27 = 1
        v28 = 1
    Finch.@finch_kernel function kernel_a3859e794e5d4b9c9d782fd626773dbf_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28)
        for v54 = 1:v27
            for v55 = 1:v28
                v0[v55,v54] += v1[v55,v54]
            end
        end
        v26[] := (v2[] - 1)
        for v56 = 1:v27
            for v57 = 1:v28
                let v58 = v1[v57,v56]
                    if !isequal((v58 > 0.0),false)
                        v3[v57,v56,identity(v26[] + 1)] <<Finch.initwrite(false)>>= (v58 > 0.0)
                    end
                end
            end
        end
        return v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v1,v17,v18,v19,v3,v20,v21,v2,v22,v23,v0,v24,v25
    end
end)

function kernel_a3859e794e5d4b9c9d782fd626773dbf(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28)
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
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
    glam_s_v18 = Finch.Scalar{false, Bool}(glam_scalar_value(v18))
    glam_s_v23 = Finch.Scalar{0, Int64}(glam_scalar_value(v23))
    glam_s_v26 = Finch.Scalar{0, Int64}(glam_scalar_value(v26))
    glam_results = kernel_a3859e794e5d4b9c9d782fd626773dbf_scalars(v0, v1, glam_s_v2, v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, v9, v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, v16, v17, glam_s_v18, v19, v20, v21, v22, glam_s_v23, v24, v25, glam_s_v26, v27, v28)
    glam_scalar_store!(v2, glam_s_v2)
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
    glam_scalar_store!(v18, glam_s_v18)
    glam_scalar_store!(v23, glam_s_v23)
    glam_scalar_store!(v26, glam_s_v26)
    return map(x -> x === glam_s_v26 ? v26 : x === glam_s_v23 ? v23 : x === glam_s_v18 ? v18 : x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 6
# arguments: #unvisited_stored#30829 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#30830 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#30827 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#30828 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#30792_stored#30800 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30897 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30927 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30988 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30781_alt#30869 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30792 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30881 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30911 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30781 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30805 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30821 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_est#30831 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_use_dense#30826 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30792_stored#30800, ##G_T#30792_stored#30897, ##G_T#30792_stored#30927, ##G_T#30792_stored#30957, ##G_T#30792_stored#30988, ##frontier#30781_alt#30869, #G_T#30792, #G_stored#30797, #G_stored#30881, #G_stored#30911, #G_stored#30941, #G_stored#30972, #frontier#30781, #frontier_alt#30805, #unvisited_alt#30821, #unvisited_use_dense#30826, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_4f2c166e78584087a94b49a91cb2685e_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30)
        v29[] := min((v0[] * v1[]),(v2[] * v3[]))
        v30[] := (v29[] > (0.04 * (v2[] * v3[])))
        return v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v30,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28
    end
end)

function kernel_4f2c166e78584087a94b49a91cb2685e(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v29, v30)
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
    glam_results = kernel_4f2c166e78584087a94b49a91cb2685e_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, v9, v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, v16, v17, v18, v19, v20, v21, v22, glam_s_v23, v24, glam_s_v25, v26, v27, v28, glam_s_v29, glam_s_v30)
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
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#30805 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#30792_stored#30800 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30897 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30927 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30988 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30781_alt#30869 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30792 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30881 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30911 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30781 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30821 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_nnz_count#30825 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_nnz_delta#31698 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#30792_stored#30800, ##G_T#30792_stored#30897, ##G_T#30792_stored#30927, ##G_T#30792_stored#30957, ##G_T#30792_stored#30988, ##frontier#30781_alt#30869, #G_T#30792, #G_stored#30797, #G_stored#30881, #G_stored#30911, #G_stored#30941, #G_stored#30972, #frontier#30781, #frontier_alt#30805, #unvisited_alt#30821, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, #unvisited_nnz_count#30825
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v20 = Finch.Scalar{0, Int64}(0)
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v22 = Finch.Scalar{0, Int64}(0)
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v25 = Finch.Scalar{0, Int64}(0)
        v26 = Finch.Scalar{0, Int64}(0)
        v27 = 1
        v28 = 1
    Finch.@finch_kernel function kernel_bd991f4c19414684a763cd6a7db2fa04_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28)
        v26 .= 0
        for v54 = 1:v27
            for v55 = 1:v28
                v26[] += Finch.and(v0[v55,v54],!(isequal(v1[v55,v54],0.0)))
            end
        end
        v25[] += -(v26[])
        for v56 = 1:v27
            for v57 = 1:v28
                v0[v57,v56] &= isequal(v1[v57,v56],0.0)
            end
        end
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v1,v15,v16,v17,v18,v19,v20,v21,v22,v23,v0,v24,v25
    end
end)

function kernel_bd991f4c19414684a763cd6a7db2fa04(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28)
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v20 = Finch.Scalar{0, Int64}(glam_scalar_value(v20))
    glam_s_v22 = Finch.Scalar{0, Int64}(glam_scalar_value(v22))
    glam_s_v25 = Finch.Scalar{0, Int64}(glam_scalar_value(v25))
    glam_s_v26 = Finch.Scalar{0, Int64}(glam_scalar_value(v26))
    glam_results = kernel_bd991f4c19414684a763cd6a7db2fa04_scalars(v0, v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, v15, v16, v17, v18, v19, glam_s_v20, v21, glam_s_v22, v23, v24, glam_s_v25, glam_s_v26, v27, v28)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v20, glam_s_v20)
    glam_scalar_store!(v22, glam_s_v22)
    glam_scalar_store!(v25, glam_s_v25)
    glam_scalar_store!(v26, glam_s_v26)
    return map(x -> x === glam_s_v26 ? v26 : x === glam_s_v25 ? v25 : x === glam_s_v22 ? v22 : x === glam_s_v20 ? v20 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 8
# arguments: #unvisited_stored#30832 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#30833 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#30834 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#30835 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#30792_stored#30800 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30897 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30927 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30988 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30781_alt#30869 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30792 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30881 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30911 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30781 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30805 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30821 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#30826 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_to_sparse#30836 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30792_stored#30800, ##G_T#30792_stored#30897, ##G_T#30792_stored#30927, ##G_T#30792_stored#30957, ##G_T#30792_stored#30988, ##frontier#30781_alt#30869, #G_T#30792, #G_stored#30797, #G_stored#30881, #G_stored#30911, #G_stored#30941, #G_stored#30972, #frontier#30781, #frontier_alt#30805, #unvisited_alt#30821, #unvisited_to_sparse#30836, #unvisited_use_dense#30826, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_3663cc69f0c94f47aa80a5ef5f4eb394_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30)
        v29[] := ((v0[] * v1[]) > (0.04 * (v2[] * v3[])))
        v30 .= false
        v30[] <<Finch.initwrite(false)>>= !(v29[])
        return v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v30,v29,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28
    end
end)

function kernel_3663cc69f0c94f47aa80a5ef5f4eb394(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v29, v30)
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
    glam_results = kernel_3663cc69f0c94f47aa80a5ef5f4eb394_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, v9, v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, v16, v17, v18, v19, v20, v21, v22, glam_s_v23, v24, glam_s_v25, v26, v27, v28, glam_s_v29, glam_s_v30)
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
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#30792_stored#30800 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30897 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30927 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30988 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30781_alt#30869 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30792 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30881 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30911 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30781 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30805 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#30826 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30821 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#30792_stored#30800, ##G_T#30792_stored#30897, ##G_T#30792_stored#30927, ##G_T#30792_stored#30957, ##G_T#30792_stored#30988, ##frontier#30781_alt#30869, #G_T#30792, #G_stored#30797, #G_stored#30881, #G_stored#30911, #G_stored#30941, #G_stored#30972, #frontier#30781, #frontier_alt#30805, #unvisited_alt#30821, #unvisited_use_dense#30826, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_f5e6fa46804f4cc3999caa3a00a17730_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27)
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

function kernel_f5e6fa46804f4cc3999caa3a00a17730(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27)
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
    glam_results = kernel_f5e6fa46804f4cc3999caa3a00a17730_scalars(v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, glam_s_v15, v16, v17, v18, v19, glam_s_v20, v21, glam_s_v22, v23, v24, v25, v26, v27)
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
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#30805 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#30792_stored#30800 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30897 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30927 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30988 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30781_alt#30869 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30792 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30881 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30911 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30781 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#30826 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30821 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#30792_stored#30800, ##G_T#30792_stored#30897, ##G_T#30792_stored#30927, ##G_T#30792_stored#30957, ##G_T#30792_stored#30988, ##frontier#30781_alt#30869, #G_T#30792, #G_stored#30797, #G_stored#30881, #G_stored#30911, #G_stored#30941, #G_stored#30972, #frontier#30781, #frontier_alt#30805, #unvisited_alt#30821, #unvisited_use_dense#30826, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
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
    Finch.@finch_kernel function kernel_87aed56188ae4299b248746e09bd2f29_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27)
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

function kernel_87aed56188ae4299b248746e09bd2f29(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27)
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v15 = Finch.Scalar{false, Bool}(glam_scalar_value(v15))
    glam_s_v20 = Finch.Scalar{0, Int64}(glam_scalar_value(v20))
    glam_s_v22 = Finch.Scalar{0, Int64}(glam_scalar_value(v22))
    glam_results = kernel_87aed56188ae4299b248746e09bd2f29_scalars(v0, v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, glam_s_v15, v16, v17, v18, v19, glam_s_v20, v21, glam_s_v22, v23, v24, v25, v26, v27)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v20, glam_s_v20)
    glam_scalar_store!(v22, glam_s_v22)
    return map(x -> x === glam_s_v22 ? v22 : x === glam_s_v20 ? v20 : x === glam_s_v15 ? v15 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 11
# arguments: ##unvisited_alt#30821_stored#30839 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##unvisited_alt#30821_stored#30840 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#30837 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#30838 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#30792_stored#30800 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30897 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30927 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30988 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30781_alt#30869 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30792 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30881 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30911 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30781 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30805 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30821 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_est#30841 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_use_dense#30826 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30792_stored#30800, ##G_T#30792_stored#30897, ##G_T#30792_stored#30927, ##G_T#30792_stored#30957, ##G_T#30792_stored#30988, ##frontier#30781_alt#30869, #G_T#30792, #G_stored#30797, #G_stored#30881, #G_stored#30911, #G_stored#30941, #G_stored#30972, #frontier#30781, #frontier_alt#30805, #unvisited_alt#30821, #unvisited_use_dense#30826, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_4f2c166e78584087a94b49a91cb2685e

# block kernel 12
# arguments: #unvisited_alt#30821 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#30805 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#30792_stored#30800 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30897 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30927 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30988 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30781_alt#30869 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30792 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30881 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30911 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30781 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #unvisited_nnz_count#30825 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#30792_stored#30800, ##G_T#30792_stored#30897, ##G_T#30792_stored#30927, ##G_T#30792_stored#30957, ##G_T#30792_stored#30988, ##frontier#30781_alt#30869, #G_T#30792, #G_stored#30797, #G_stored#30881, #G_stored#30911, #G_stored#30941, #G_stored#30972, #frontier#30781, #frontier_alt#30805, #unvisited_alt#30821, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, #unvisited_nnz_count#30825
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v19 = Finch.Scalar{0, Int64}(0)
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v21 = Finch.Scalar{0, Int64}(0)
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v25 = Finch.Scalar{0, Int64}(0)
        v26 = 1
        v27 = 1
    Finch.@finch_kernel function kernel_e2bb9c7909a14a2b9bc568062eb2778a_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27)
        v24 .= false
        v25 .= 0
        for v53 = 1:v26
            for v54 = 1:v27
                let v55 = v1[v54,v53]
                    let v56 = v0[v54,v53]
                        v24[v54,v53] <<Finch.initwrite(false)>>= Finch.and(v56,isequal(v55,0.0))
                        v25[] += !isequal(Finch.and(v56,isequal(v55,0.0)),false)
                    end
                end
            end
        end
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v1,v0,v15,v16,v17,v18,v19,v20,v21,v22,v24,v23,v25
    end
end)

function kernel_e2bb9c7909a14a2b9bc568062eb2778a(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27)
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v19 = Finch.Scalar{0, Int64}(glam_scalar_value(v19))
    glam_s_v21 = Finch.Scalar{0, Int64}(glam_scalar_value(v21))
    glam_s_v25 = Finch.Scalar{0, Int64}(glam_scalar_value(v25))
    glam_results = kernel_e2bb9c7909a14a2b9bc568062eb2778a_scalars(v0, v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, v15, v16, v17, v18, glam_s_v19, v20, glam_s_v21, v22, v23, v24, glam_s_v25, v26, v27)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v19, glam_s_v19)
    glam_scalar_store!(v21, glam_s_v21)
    glam_scalar_store!(v25, glam_s_v25)
    return map(x -> x === glam_s_v25 ? v25 : x === glam_s_v21 ? v21 : x === glam_s_v19 ? v19 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 13
# arguments: #unvisited_stored#30842 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#30843 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#30844 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#30845 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#30792_stored#30800 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30897 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30927 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30988 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30781_alt#30869 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30792 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30881 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30911 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30781 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30805 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30821 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#30826 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_to_sparse#30846 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30792_stored#30800, ##G_T#30792_stored#30897, ##G_T#30792_stored#30927, ##G_T#30792_stored#30957, ##G_T#30792_stored#30988, ##frontier#30781_alt#30869, #G_T#30792, #G_stored#30797, #G_stored#30881, #G_stored#30911, #G_stored#30941, #G_stored#30972, #frontier#30781, #frontier_alt#30805, #unvisited_alt#30821, #unvisited_to_sparse#30846, #unvisited_use_dense#30826, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_3663cc69f0c94f47aa80a5ef5f4eb394

# block kernel 14
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#30792_stored#30800 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30897 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30927 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30988 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30781_alt#30869 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30792 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30881 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30911 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30781 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30805 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#30826 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30821 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#30792_stored#30800, ##G_T#30792_stored#30897, ##G_T#30792_stored#30927, ##G_T#30792_stored#30957, ##G_T#30792_stored#30988, ##frontier#30781_alt#30869, #G_T#30792, #G_stored#30797, #G_stored#30881, #G_stored#30911, #G_stored#30941, #G_stored#30972, #frontier#30781, #frontier_alt#30805, #unvisited_alt#30821, #unvisited_use_dense#30826, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_f5e6fa46804f4cc3999caa3a00a17730

# block kernel 15
# arguments: #unvisited_alt#30821 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#30805 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#30792_stored#30800 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30897 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30927 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30988 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30781_alt#30869 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30792 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30881 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30911 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30781 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#30826 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#30792_stored#30800, ##G_T#30792_stored#30897, ##G_T#30792_stored#30927, ##G_T#30792_stored#30957, ##G_T#30792_stored#30988, ##frontier#30781_alt#30869, #G_T#30792, #G_stored#30797, #G_stored#30881, #G_stored#30911, #G_stored#30941, #G_stored#30972, #frontier#30781, #frontier_alt#30805, #unvisited_alt#30821, #unvisited_use_dense#30826, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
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
        v26 = 1
        v27 = 1
    Finch.@finch_kernel function kernel_97b1d503c3174e068e1716ac9b882520_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27)
        for v53 = 1:v26
            for v54 = 1:v27
                v0[v54,v53] &= isequal(v1[v54,v53],0.0)
            end
        end
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v1,v0,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25
    end
end)

function kernel_97b1d503c3174e068e1716ac9b882520(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27)
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v15 = Finch.Scalar{false, Bool}(glam_scalar_value(v15))
    glam_s_v20 = Finch.Scalar{0, Int64}(glam_scalar_value(v20))
    glam_s_v22 = Finch.Scalar{0, Int64}(glam_scalar_value(v22))
    glam_results = kernel_97b1d503c3174e068e1716ac9b882520_scalars(v0, v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, glam_s_v15, v16, v17, v18, v19, glam_s_v20, v21, glam_s_v22, v23, v24, v25, v26, v27)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v20, glam_s_v20)
    glam_scalar_store!(v22, glam_s_v22)
    return map(x -> x === glam_s_v22 ? v22 : x === glam_s_v20 ? v20 : x === glam_s_v15 ? v15 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 16
# arguments: #unvisited_use_dense#30826 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#30792_stored#30800 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30897 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30927 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30988 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30781_alt#30869 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30792 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30881 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30911 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30781 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30805 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30821 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_dense#30824 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30792_stored#30800, ##G_T#30792_stored#30897, ##G_T#30792_stored#30927, ##G_T#30792_stored#30957, ##G_T#30792_stored#30988, ##frontier#30781_alt#30869, #G_T#30792, #G_stored#30797, #G_stored#30881, #G_stored#30911, #G_stored#30941, #G_stored#30972, #frontier#30781, #frontier_alt#30805, #unvisited_alt#30821, #unvisited_in_dense#30824, #unvisited_use_dense#30826, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_eb0297d4ad0947389b777acff92e3dc6_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26)
        v26 .= false
        v26[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v26,v0,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25
    end
end)

function kernel_eb0297d4ad0947389b777acff92e3dc6(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26)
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
    glam_results = kernel_eb0297d4ad0947389b777acff92e3dc6_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, v15, v16, v17, v18, v19, glam_s_v20, v21, glam_s_v22, v23, v24, v25, glam_s_v26)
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
# arguments: #frontier_stored#30793 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#30794 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_stored#30795 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_size#30796 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#30798 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_size#30799 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#30792_stored#30800 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_size#30801 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#30792_stored#30897 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30927 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30988 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30781_alt#30869 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30792 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30881 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30911 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30781 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30805 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30821 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30824 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #push_pull_cost#30802 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#30803 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#30804 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30792_stored#30800, ##G_T#30792_stored#30897, ##G_T#30792_stored#30927, ##G_T#30792_stored#30957, ##G_T#30792_stored#30988, ##frontier#30781_alt#30869, #G_T#30792, #G_stored#30797, #G_stored#30881, #G_stored#30911, #G_stored#30941, #G_stored#30972, #frontier#30781, #frontier_alt#30805, #push_pull_condition#30804, #unvisited_alt#30821, #unvisited_in_dense#30824, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_c4dee1ff82954fadb233df6cd7761938_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35)
        v33[] := ((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)) * max(min(v4[],v5[]),1))
        v34[] := ((max(min(v0[],v1[]),1) * max(min(v6[],v5[]),1)) * max(min(min(v2[],v7[]),(v8[] / max(max(v2[],v7[]),1))),1))
        v35[] := (v33[] <= v34[])
        return v7,v9,v10,v11,v12,v13,v14,v4,v15,v16,v17,v18,v19,v20,v35,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32
    end
end)

function kernel_c4dee1ff82954fadb233df6cd7761938(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v29, v30, v31, v32, v33, v34, v35)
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
    glam_results = kernel_c4dee1ff82954fadb233df6cd7761938_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, glam_s_v15, glam_s_v16, glam_s_v17, glam_s_v18, v19, v20, v21, glam_s_v22, v23, v24, v25, v26, glam_s_v27, v28, glam_s_v29, v30, v31, v32, glam_s_v33, glam_s_v34, glam_s_v35)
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
# arguments: ##frontier_alt#30805_size#30877 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_stored#30878 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#30805_size#30879 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_size#30880 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#30881 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#30882 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#30781_alt#30869_size#30875 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#30781_alt#30869_size#30876 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#30792_stored#30800 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30897 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30927 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30988 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30781_alt#30869 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30792 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30911 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30781 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30805 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30821 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30824 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30781_est#30883 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30781_use_dense#30874 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30792_stored#30800, ##G_T#30792_stored#30897, ##G_T#30792_stored#30927, ##G_T#30792_stored#30957, ##G_T#30792_stored#30988, ##frontier#30781_alt#30869, ##frontier#30781_use_dense#30874, #G_T#30792, #G_stored#30797, #G_stored#30881, #G_stored#30911, #G_stored#30941, #G_stored#30972, #frontier#30781, #frontier_alt#30805, #unvisited_alt#30821, #unvisited_in_dense#30824, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_d2fa2a80594048b6baeeb81fc08a000d_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34)
        v33[] := min(((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)) * max(min(v4[],v5[]),1)),(v6[] * v7[]))
        v34[] := (v33[] > (0.04 * (v6[] * v7[])))
        return v8,v9,v10,v11,v12,v13,v34,v14,v15,v4,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32
    end
end)

function kernel_d2fa2a80594048b6baeeb81fc08a000d(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v29, v30, v31, v32, v33, v34)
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
    glam_results = kernel_d2fa2a80594048b6baeeb81fc08a000d_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, glam_s_v15, glam_s_v16, glam_s_v17, glam_s_v18, v19, v20, v21, glam_s_v22, v23, v24, v25, v26, glam_s_v27, v28, glam_s_v29, v30, v31, v32, glam_s_v33, glam_s_v34)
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
# arguments: #frontier_alt#30805 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#30792_stored#30800 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30897 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30927 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30988 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#30792 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30881 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30911 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30781 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30821 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30824 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30781_alt#30869 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ###frontier#30781_alt#30869_nnz_count#30873 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#30792_stored#30800, ##G_T#30792_stored#30897, ##G_T#30792_stored#30927, ##G_T#30792_stored#30957, ##G_T#30792_stored#30988, ##frontier#30781_alt#30869, #G_T#30792, #G_stored#30797, #G_stored#30881, #G_stored#30911, #G_stored#30941, #G_stored#30972, #frontier#30781, #frontier_alt#30805, #unvisited_alt#30821, #unvisited_in_dense#30824, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ###frontier#30781_alt#30869_nnz_count#30873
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
    Finch.@finch_kernel function kernel_8df2214d62264b69aba594b2308f46ad_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v30)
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

function kernel_8df2214d62264b69aba594b2308f46ad(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v30)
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
    glam_results = kernel_8df2214d62264b69aba594b2308f46ad_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, v15, glam_s_v16, v17, v18, v19, glam_s_v20, v21, glam_s_v22, v23, v24, v25, glam_s_v26, v27, v28, v30)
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
# arguments: ###frontier#30781_alt#30869_stored#30884 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#30781_alt#30869_stored#30885 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#30781_alt#30869_size#30886 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#30781_alt#30869_size#30887 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#30792_stored#30800 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30897 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30927 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30988 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30781_alt#30869 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30792 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30881 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30911 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30781 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30805 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30821 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30824 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30781_use_dense#30874 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#30781_to_sparse#30888 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30792_stored#30800, ##G_T#30792_stored#30897, ##G_T#30792_stored#30927, ##G_T#30792_stored#30957, ##G_T#30792_stored#30988, ##frontier#30781_alt#30869, ##frontier#30781_to_sparse#30888, ##frontier#30781_use_dense#30874, #G_T#30792, #G_stored#30797, #G_stored#30881, #G_stored#30911, #G_stored#30941, #G_stored#30972, #frontier#30781, #frontier_alt#30805, #unvisited_alt#30821, #unvisited_in_dense#30824, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_d3b0ee4ab18d421691ce2b69fb675658_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31)
        v30[] := ((v0[] * v1[]) > (0.04 * (v2[] * v3[])))
        v31 .= false
        v31[] <<Finch.initwrite(false)>>= !(v30[])
        return v4,v5,v6,v7,v8,v9,v31,v30,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29
    end
end)

function kernel_d3b0ee4ab18d421691ce2b69fb675658(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v29, v30, v31)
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
    glam_results = kernel_d3b0ee4ab18d421691ce2b69fb675658_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, v9, v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, v16, v17, v18, glam_s_v19, v20, v21, v22, v23, glam_s_v24, v25, glam_s_v26, v27, v28, v29, glam_s_v30, glam_s_v31)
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
# arguments: ##frontier#30781_alt#30869 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#30792_stored#30800 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30897 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30927 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30988 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30781_use_dense#30874 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#30792 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30881 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30911 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#30805 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30821 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30824 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#30781 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#30792_stored#30800, ##G_T#30792_stored#30897, ##G_T#30792_stored#30927, ##G_T#30792_stored#30957, ##G_T#30792_stored#30988, ##frontier#30781_alt#30869, ##frontier#30781_use_dense#30874, #G_T#30792, #G_stored#30797, #G_stored#30881, #G_stored#30911, #G_stored#30941, #G_stored#30972, #frontier#30781, #frontier_alt#30805, #unvisited_alt#30821, #unvisited_in_dense#30824, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_0a25c797f400434b8e73356752a1c268_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28)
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

function kernel_0a25c797f400434b8e73356752a1c268(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28)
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
    glam_results = kernel_0a25c797f400434b8e73356752a1c268_scalars(v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, glam_s_v15, v16, v17, v18, v19, glam_s_v20, v21, glam_s_v22, v23, v24, v25, v26, v27, v28)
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
# arguments: #frontier_alt#30805 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#30792_stored#30800 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30897 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30927 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30988 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30781_alt#30869 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30781_use_dense#30874 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#30792 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30881 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30911 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_alt#30821 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30824 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#30781 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#30792_stored#30800, ##G_T#30792_stored#30897, ##G_T#30792_stored#30927, ##G_T#30792_stored#30957, ##G_T#30792_stored#30988, ##frontier#30781_alt#30869, ##frontier#30781_use_dense#30874, #G_T#30792, #G_stored#30797, #G_stored#30881, #G_stored#30911, #G_stored#30941, #G_stored#30972, #frontier#30781, #frontier_alt#30805, #unvisited_alt#30821, #unvisited_in_dense#30824, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_a7ff50c630194ee79de04bca0b707077_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v30)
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

function kernel_a7ff50c630194ee79de04bca0b707077(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v30)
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
    glam_results = kernel_a7ff50c630194ee79de04bca0b707077_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, v16, glam_s_v17, v18, v19, v20, glam_s_v21, v22, glam_s_v23, v24, v25, v26, v27, v28, v30)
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
# arguments: ##frontier#30781_use_dense#30874 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#30792_stored#30800 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30897 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30927 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30988 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30781_alt#30869 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30792 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30881 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30911 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30781 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30805 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30821 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30824 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30781_in_dense#30872 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30792_stored#30800, ##G_T#30792_stored#30897, ##G_T#30792_stored#30927, ##G_T#30792_stored#30957, ##G_T#30792_stored#30988, ##frontier#30781_alt#30869, ##frontier#30781_in_dense#30872, #G_T#30792, #G_stored#30797, #G_stored#30881, #G_stored#30911, #G_stored#30941, #G_stored#30972, #frontier#30781, #frontier_alt#30805, #unvisited_alt#30821, #unvisited_in_dense#30824, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_d56251daba0b479586067204ec2afbb6_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27)
        v27 .= false
        v27[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v5,v6,v27,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26
    end
end)

function kernel_d56251daba0b479586067204ec2afbb6(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27)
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
    glam_results = kernel_d56251daba0b479586067204ec2afbb6_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, v15, glam_s_v16, v17, v18, v19, v20, glam_s_v21, v22, glam_s_v23, v24, v25, v26, glam_s_v27)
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
# arguments: ##frontier_alt#30805_size#30892 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_stored#30893 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_size#30894 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_stored#30895 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#30805_size#30896 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#30792_stored#30897 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#30781_alt#30869_size#30890 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#30781_alt#30869_size#30891 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#30792_stored#30800 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30927 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30988 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30781_alt#30869 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30792 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30881 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30911 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30781 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30805 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30821 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30824 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30781_est#30898 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30781_use_dense#30889 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30792_stored#30800, ##G_T#30792_stored#30897, ##G_T#30792_stored#30927, ##G_T#30792_stored#30957, ##G_T#30792_stored#30988, ##frontier#30781_alt#30869, ##frontier#30781_use_dense#30889, #G_T#30792, #G_stored#30797, #G_stored#30881, #G_stored#30911, #G_stored#30941, #G_stored#30972, #frontier#30781, #frontier_alt#30805, #unvisited_alt#30821, #unvisited_in_dense#30824, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_f4cec799305c47ed9d6f09f4c3c00dea_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34)
        v33[] := min(((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)) * max(min(min(v4[],v5[]),(v4[] / max(max(v4[],v5[]),1))),1)),(v6[] * v7[]))
        v34[] := (v33[] > (0.04 * (v6[] * v7[])))
        return v8,v5,v9,v10,v11,v12,v34,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32
    end
end)

function kernel_f4cec799305c47ed9d6f09f4c3c00dea(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v29, v30, v31, v32, v33, v34)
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
    glam_results = kernel_f4cec799305c47ed9d6f09f4c3c00dea_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, v12, v13, glam_s_v14, glam_s_v15, glam_s_v16, glam_s_v17, glam_s_v18, v19, v20, v21, glam_s_v22, v23, v24, v25, v26, glam_s_v27, v28, glam_s_v29, v30, v31, v32, glam_s_v33, glam_s_v34)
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
# arguments: #frontier_alt#30805 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30792 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#30792_stored#30800 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30897 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30927 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30988 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30881 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30911 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30781 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30821 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30824 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30781_alt#30869 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ###frontier#30781_alt#30869_nnz_count#30873 :: FiberTensorFType(ElementLevelFType(fv=0)), #short_circuit#33176 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64)
# produces: ##G_T#30792_stored#30800, ##G_T#30792_stored#30897, ##G_T#30792_stored#30927, ##G_T#30792_stored#30957, ##G_T#30792_stored#30988, ##frontier#30781_alt#30869, #G_T#30792, #G_stored#30797, #G_stored#30881, #G_stored#30911, #G_stored#30941, #G_stored#30972, #frontier#30781, #frontier_alt#30805, #unvisited_alt#30821, #unvisited_in_dense#30824, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ###frontier#30781_alt#30869_nnz_count#30873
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
    Finch.@finch_kernel function kernel_d752e3e906b84025b0c5f78e5f6cde44_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30)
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

function kernel_d752e3e906b84025b0c5f78e5f6cde44(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v29, v30)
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
    glam_results = kernel_d752e3e906b84025b0c5f78e5f6cde44_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, glam_s_v15, v16, v17, v18, v19, glam_s_v20, v21, glam_s_v22, v23, v24, v25, glam_s_v26, v27, v28, v29, v30)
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
# arguments: ###frontier#30781_alt#30869_stored#30899 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#30781_alt#30869_stored#30900 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#30781_alt#30869_size#30901 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#30781_alt#30869_size#30902 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#30792_stored#30800 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30897 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30927 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30988 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30781_alt#30869 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30792 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30881 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30911 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30781 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30805 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30821 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30824 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30781_use_dense#30889 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#30781_to_sparse#30903 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30792_stored#30800, ##G_T#30792_stored#30897, ##G_T#30792_stored#30927, ##G_T#30792_stored#30957, ##G_T#30792_stored#30988, ##frontier#30781_alt#30869, ##frontier#30781_to_sparse#30903, ##frontier#30781_use_dense#30889, #G_T#30792, #G_stored#30797, #G_stored#30881, #G_stored#30911, #G_stored#30941, #G_stored#30972, #frontier#30781, #frontier_alt#30805, #unvisited_alt#30821, #unvisited_in_dense#30824, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_d3b0ee4ab18d421691ce2b69fb675658

# block kernel 27
# arguments: ##frontier#30781_alt#30869 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#30792_stored#30800 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30897 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30927 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30988 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30781_use_dense#30889 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#30792 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30881 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30911 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#30805 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30821 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30824 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#30781 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#30792_stored#30800, ##G_T#30792_stored#30897, ##G_T#30792_stored#30927, ##G_T#30792_stored#30957, ##G_T#30792_stored#30988, ##frontier#30781_alt#30869, ##frontier#30781_use_dense#30889, #G_T#30792, #G_stored#30797, #G_stored#30881, #G_stored#30911, #G_stored#30941, #G_stored#30972, #frontier#30781, #frontier_alt#30805, #unvisited_alt#30821, #unvisited_in_dense#30824, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_0a25c797f400434b8e73356752a1c268

# block kernel 28
# arguments: #frontier_alt#30805 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30792 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#30792_stored#30800 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30897 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30927 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30988 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30781_alt#30869 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30781_use_dense#30889 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30881 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30911 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_alt#30821 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30824 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#30781 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #short_circuit#33263 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64)
# produces: ##G_T#30792_stored#30800, ##G_T#30792_stored#30897, ##G_T#30792_stored#30927, ##G_T#30792_stored#30957, ##G_T#30792_stored#30988, ##frontier#30781_alt#30869, ##frontier#30781_use_dense#30889, #G_T#30792, #G_stored#30797, #G_stored#30881, #G_stored#30911, #G_stored#30941, #G_stored#30972, #frontier#30781, #frontier_alt#30805, #unvisited_alt#30821, #unvisited_in_dense#30824, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_493c3fd7a25d46cf9abae637571ad42d_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30)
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

function kernel_493c3fd7a25d46cf9abae637571ad42d(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v29, v30)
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
    glam_results = kernel_493c3fd7a25d46cf9abae637571ad42d_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, glam_s_v16, v17, v18, v19, v20, glam_s_v21, v22, glam_s_v23, v24, v25, v26, v27, v28, v29, v30)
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
# arguments: ##frontier#30781_use_dense#30889 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#30792_stored#30800 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30897 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30927 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30988 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30781_alt#30869 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30792 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30881 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30911 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30781 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30805 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30821 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30824 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30781_in_dense#30872 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30792_stored#30800, ##G_T#30792_stored#30897, ##G_T#30792_stored#30927, ##G_T#30792_stored#30957, ##G_T#30792_stored#30988, ##frontier#30781_alt#30869, ##frontier#30781_in_dense#30872, #G_T#30792, #G_stored#30797, #G_stored#30881, #G_stored#30911, #G_stored#30941, #G_stored#30972, #frontier#30781, #frontier_alt#30805, #unvisited_alt#30821, #unvisited_in_dense#30824, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_d56251daba0b479586067204ec2afbb6

# block kernel 30
# arguments: #frontier_stored#30793 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#30794 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_stored#30795 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_size#30796 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#30798 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_size#30799 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#30792_stored#30800 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_size#30801 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#30792_stored#30897 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30927 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30988 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30781_alt#30869 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30792 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30881 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30911 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30781 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30805 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30821 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30824 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #push_pull_cost#30802 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#30803 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#30804 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30792_stored#30800, ##G_T#30792_stored#30897, ##G_T#30792_stored#30927, ##G_T#30792_stored#30957, ##G_T#30792_stored#30988, ##frontier#30781_alt#30869, #G_T#30792, #G_stored#30797, #G_stored#30881, #G_stored#30911, #G_stored#30941, #G_stored#30972, #frontier#30781, #frontier_alt#30805, #push_pull_condition#30804, #unvisited_alt#30821, #unvisited_in_dense#30824, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_c4dee1ff82954fadb233df6cd7761938

# block kernel 31
# arguments: ##frontier_alt#30805_size#30907 :: FiberTensorFType(ElementLevelFType(fv=0)), ##unvisited_alt#30821_size#30908 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier_alt#30805_size#30909 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_size#30910 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#30911 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##unvisited_alt#30821_stored#30912 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#30781_alt#30869_size#30905 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#30781_alt#30869_size#30906 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#30792_stored#30800 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30897 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30927 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30988 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30781_alt#30869 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30792 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30881 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30781 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30805 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30821 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30824 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30781_est#30913 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30781_use_dense#30904 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30792_stored#30800, ##G_T#30792_stored#30897, ##G_T#30792_stored#30927, ##G_T#30792_stored#30957, ##G_T#30792_stored#30988, ##frontier#30781_alt#30869, ##frontier#30781_use_dense#30904, #G_T#30792, #G_stored#30797, #G_stored#30881, #G_stored#30911, #G_stored#30941, #G_stored#30972, #frontier#30781, #frontier_alt#30805, #unvisited_alt#30821, #unvisited_in_dense#30824, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_2a11d1ee1bb841ada2b5c2c0dcb9b34c_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34)
        v33[] := min(((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)) * max(min(v4[],v5[]),1)),(v6[] * v7[]))
        v34[] := (v33[] > (0.04 * (v6[] * v7[])))
        return v8,v9,v10,v11,v12,v13,v34,v14,v15,v16,v4,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32
    end
end)

function kernel_2a11d1ee1bb841ada2b5c2c0dcb9b34c(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v29, v30, v31, v32, v33, v34)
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
    glam_results = kernel_2a11d1ee1bb841ada2b5c2c0dcb9b34c_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, glam_s_v15, glam_s_v16, glam_s_v17, glam_s_v18, v19, v20, v21, glam_s_v22, v23, v24, v25, v26, glam_s_v27, v28, glam_s_v29, v30, v31, v32, glam_s_v33, glam_s_v34)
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
# arguments: #frontier_alt#30805 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#30821 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#30792_stored#30800 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30897 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30927 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30988 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#30792 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30881 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30911 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30781 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_dense#30824 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30781_alt#30869 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ###frontier#30781_alt#30869_nnz_count#30873 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#30792_stored#30800, ##G_T#30792_stored#30897, ##G_T#30792_stored#30927, ##G_T#30792_stored#30957, ##G_T#30792_stored#30988, ##frontier#30781_alt#30869, #G_T#30792, #G_stored#30797, #G_stored#30881, #G_stored#30911, #G_stored#30941, #G_stored#30972, #frontier#30781, #frontier_alt#30805, #unvisited_alt#30821, #unvisited_in_dense#30824, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ###frontier#30781_alt#30869_nnz_count#30873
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
    Finch.@finch_kernel function kernel_15ed602fcc734a56a0e476967a276921_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v30)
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

function kernel_15ed602fcc734a56a0e476967a276921(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v30)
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
    glam_results = kernel_15ed602fcc734a56a0e476967a276921_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, glam_s_v15, v16, v17, v18, glam_s_v19, v20, glam_s_v21, v22, v23, v24, v25, glam_s_v26, v27, v28, v30)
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
# arguments: ###frontier#30781_alt#30869_stored#30914 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#30781_alt#30869_stored#30915 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#30781_alt#30869_size#30916 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#30781_alt#30869_size#30917 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#30792_stored#30800 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30897 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30927 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30988 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30781_alt#30869 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30792 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30881 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30911 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30781 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30805 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30821 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30824 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30781_use_dense#30904 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#30781_to_sparse#30918 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30792_stored#30800, ##G_T#30792_stored#30897, ##G_T#30792_stored#30927, ##G_T#30792_stored#30957, ##G_T#30792_stored#30988, ##frontier#30781_alt#30869, ##frontier#30781_to_sparse#30918, ##frontier#30781_use_dense#30904, #G_T#30792, #G_stored#30797, #G_stored#30881, #G_stored#30911, #G_stored#30941, #G_stored#30972, #frontier#30781, #frontier_alt#30805, #unvisited_alt#30821, #unvisited_in_dense#30824, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_d3b0ee4ab18d421691ce2b69fb675658

# block kernel 34
# arguments: ##frontier#30781_alt#30869 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#30792_stored#30800 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30897 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30927 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30988 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30781_use_dense#30904 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#30792 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30881 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30911 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#30805 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30821 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30824 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#30781 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#30792_stored#30800, ##G_T#30792_stored#30897, ##G_T#30792_stored#30927, ##G_T#30792_stored#30957, ##G_T#30792_stored#30988, ##frontier#30781_alt#30869, ##frontier#30781_use_dense#30904, #G_T#30792, #G_stored#30797, #G_stored#30881, #G_stored#30911, #G_stored#30941, #G_stored#30972, #frontier#30781, #frontier_alt#30805, #unvisited_alt#30821, #unvisited_in_dense#30824, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_0a25c797f400434b8e73356752a1c268

# block kernel 35
# arguments: #frontier_alt#30805 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#30821 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#30792_stored#30800 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30897 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30927 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30988 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30781_alt#30869 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30781_use_dense#30904 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#30792 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30881 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30911 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_in_dense#30824 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#30781 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#30792_stored#30800, ##G_T#30792_stored#30897, ##G_T#30792_stored#30927, ##G_T#30792_stored#30957, ##G_T#30792_stored#30988, ##frontier#30781_alt#30869, ##frontier#30781_use_dense#30904, #G_T#30792, #G_stored#30797, #G_stored#30881, #G_stored#30911, #G_stored#30941, #G_stored#30972, #frontier#30781, #frontier_alt#30805, #unvisited_alt#30821, #unvisited_in_dense#30824, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_1e81d01c93f0480d86e8852f4dfcfaaf_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v30)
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

function kernel_1e81d01c93f0480d86e8852f4dfcfaaf(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v30)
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
    glam_results = kernel_1e81d01c93f0480d86e8852f4dfcfaaf_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, glam_s_v16, v17, v18, v19, glam_s_v20, v21, glam_s_v22, v23, v24, v25, v26, v27, v28, v30)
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
# arguments: ##frontier#30781_use_dense#30904 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#30792_stored#30800 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30897 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30927 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30988 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30781_alt#30869 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30792 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30881 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30911 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30781 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30805 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30821 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30824 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30781_in_dense#30872 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30792_stored#30800, ##G_T#30792_stored#30897, ##G_T#30792_stored#30927, ##G_T#30792_stored#30957, ##G_T#30792_stored#30988, ##frontier#30781_alt#30869, ##frontier#30781_in_dense#30872, #G_T#30792, #G_stored#30797, #G_stored#30881, #G_stored#30911, #G_stored#30941, #G_stored#30972, #frontier#30781, #frontier_alt#30805, #unvisited_alt#30821, #unvisited_in_dense#30824, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_d56251daba0b479586067204ec2afbb6

# block kernel 37
# arguments: ##frontier_alt#30805_size#30922 :: FiberTensorFType(ElementLevelFType(fv=0)), ##unvisited_alt#30821_size#30923 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#30792_size#30924 :: FiberTensorFType(ElementLevelFType(fv=0)), ##unvisited_alt#30821_stored#30925 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#30805_size#30926 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#30792_stored#30927 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#30781_alt#30869_size#30920 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#30781_alt#30869_size#30921 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#30792_stored#30800 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30897 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30988 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30781_alt#30869 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30792 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30881 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30911 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30781 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30805 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30821 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30824 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30781_est#30928 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30781_use_dense#30919 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30792_stored#30800, ##G_T#30792_stored#30897, ##G_T#30792_stored#30927, ##G_T#30792_stored#30957, ##G_T#30792_stored#30988, ##frontier#30781_alt#30869, ##frontier#30781_use_dense#30919, #G_T#30792, #G_stored#30797, #G_stored#30881, #G_stored#30911, #G_stored#30941, #G_stored#30972, #frontier#30781, #frontier_alt#30805, #unvisited_alt#30821, #unvisited_in_dense#30824, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_385441b317ac4a7eab5115a7b7f87bc2_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34)
        v33[] := min(((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)) * max(min(min(v4[],v5[]),(v4[] / max(max(v4[],v5[]),1))),1)),(v6[] * v7[]))
        v34[] := (v33[] > (0.04 * (v6[] * v7[])))
        return v8,v9,v5,v10,v11,v12,v34,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32
    end
end)

function kernel_385441b317ac4a7eab5115a7b7f87bc2(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v29, v30, v31, v32, v33, v34)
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
    glam_results = kernel_385441b317ac4a7eab5115a7b7f87bc2_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, v12, v13, glam_s_v14, glam_s_v15, glam_s_v16, glam_s_v17, glam_s_v18, v19, v20, v21, glam_s_v22, v23, v24, v25, v26, glam_s_v27, v28, glam_s_v29, v30, v31, v32, glam_s_v33, glam_s_v34)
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
# arguments: #frontier_alt#30805 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30792 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#30821 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#30792_stored#30800 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30897 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30927 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30988 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30881 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30911 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30781 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_dense#30824 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30781_alt#30869 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ###frontier#30781_alt#30869_nnz_count#30873 :: FiberTensorFType(ElementLevelFType(fv=0)), #short_circuit#34327 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64)
# produces: ##G_T#30792_stored#30800, ##G_T#30792_stored#30897, ##G_T#30792_stored#30927, ##G_T#30792_stored#30957, ##G_T#30792_stored#30988, ##frontier#30781_alt#30869, #G_T#30792, #G_stored#30797, #G_stored#30881, #G_stored#30911, #G_stored#30941, #G_stored#30972, #frontier#30781, #frontier_alt#30805, #unvisited_alt#30821, #unvisited_in_dense#30824, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ###frontier#30781_alt#30869_nnz_count#30873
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
    Finch.@finch_kernel function kernel_0f1bdbef6b184180b03944d30c5d5b06_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30)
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

function kernel_0f1bdbef6b184180b03944d30c5d5b06(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v29, v30)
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
    glam_results = kernel_0f1bdbef6b184180b03944d30c5d5b06_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, glam_s_v14, v15, v16, v17, v18, glam_s_v19, v20, glam_s_v21, v22, v23, v24, v25, glam_s_v26, v27, v28, v29, v30)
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
# arguments: ###frontier#30781_alt#30869_stored#30929 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#30781_alt#30869_stored#30930 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#30781_alt#30869_size#30931 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#30781_alt#30869_size#30932 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#30792_stored#30800 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30897 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30927 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30988 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30781_alt#30869 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30792 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30881 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30911 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30781 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30805 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30821 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30824 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30781_use_dense#30919 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#30781_to_sparse#30933 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30792_stored#30800, ##G_T#30792_stored#30897, ##G_T#30792_stored#30927, ##G_T#30792_stored#30957, ##G_T#30792_stored#30988, ##frontier#30781_alt#30869, ##frontier#30781_to_sparse#30933, ##frontier#30781_use_dense#30919, #G_T#30792, #G_stored#30797, #G_stored#30881, #G_stored#30911, #G_stored#30941, #G_stored#30972, #frontier#30781, #frontier_alt#30805, #unvisited_alt#30821, #unvisited_in_dense#30824, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_d3b0ee4ab18d421691ce2b69fb675658

# block kernel 40
# arguments: ##frontier#30781_alt#30869 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#30792_stored#30800 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30897 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30927 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30988 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30781_use_dense#30919 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#30792 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30881 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30911 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#30805 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30821 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30824 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#30781 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#30792_stored#30800, ##G_T#30792_stored#30897, ##G_T#30792_stored#30927, ##G_T#30792_stored#30957, ##G_T#30792_stored#30988, ##frontier#30781_alt#30869, ##frontier#30781_use_dense#30919, #G_T#30792, #G_stored#30797, #G_stored#30881, #G_stored#30911, #G_stored#30941, #G_stored#30972, #frontier#30781, #frontier_alt#30805, #unvisited_alt#30821, #unvisited_in_dense#30824, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_0a25c797f400434b8e73356752a1c268

# block kernel 41
# arguments: #frontier_alt#30805 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30792 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#30821 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#30792_stored#30800 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30897 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30927 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30988 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30781_alt#30869 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30781_use_dense#30919 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30881 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30911 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_in_dense#30824 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#30781 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #short_circuit#34414 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64)
# produces: ##G_T#30792_stored#30800, ##G_T#30792_stored#30897, ##G_T#30792_stored#30927, ##G_T#30792_stored#30957, ##G_T#30792_stored#30988, ##frontier#30781_alt#30869, ##frontier#30781_use_dense#30919, #G_T#30792, #G_stored#30797, #G_stored#30881, #G_stored#30911, #G_stored#30941, #G_stored#30972, #frontier#30781, #frontier_alt#30805, #unvisited_alt#30821, #unvisited_in_dense#30824, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_bcfee72346834efaa1aa368ffb29b843_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30)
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

function kernel_bcfee72346834efaa1aa368ffb29b843(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v29, v30)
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
    glam_results = kernel_bcfee72346834efaa1aa368ffb29b843_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, v16, v17, v18, v19, glam_s_v20, v21, glam_s_v22, v23, v24, v25, v26, v27, v28, v29, v30)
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
# arguments: ##frontier#30781_use_dense#30919 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#30792_stored#30800 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30897 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30927 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30988 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30781_alt#30869 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30792 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30881 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30911 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30781 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30805 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30821 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30824 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30781_in_dense#30872 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30792_stored#30800, ##G_T#30792_stored#30897, ##G_T#30792_stored#30927, ##G_T#30792_stored#30957, ##G_T#30792_stored#30988, ##frontier#30781_alt#30869, ##frontier#30781_in_dense#30872, #G_T#30792, #G_stored#30797, #G_stored#30881, #G_stored#30911, #G_stored#30941, #G_stored#30972, #frontier#30781, #frontier_alt#30805, #unvisited_alt#30821, #unvisited_in_dense#30824, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_d56251daba0b479586067204ec2afbb6

# block kernel 43
# arguments: paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), ##G_T#30792_stored#30800 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30897 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30927 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30988 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30781_alt#30869 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30792 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30881 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30911 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30781 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30805 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30821 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30824 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #init_arg#30788 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#30792_stored#30800, ##G_T#30792_stored#30897, ##G_T#30792_stored#30927, ##G_T#30792_stored#30957, ##G_T#30792_stored#30988, ##frontier#30781_alt#30869, #G_T#30792, #G_stored#30797, #G_stored#30881, #G_stored#30911, #G_stored#30941, #G_stored#30972, #frontier#30781, #frontier_alt#30805, #unvisited_alt#30821, #unvisited_in_dense#30824, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Scalar{0, Int64}(0)
        v3 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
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
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v23 = Finch.Scalar{0, Int64}(0)
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v26 = Finch.Scalar{0, Int64}(0)
        v27 = 1
        v28 = 1
    Finch.@finch_kernel function kernel_f951756b01af4cbdac6eaf4960a28d7e_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28)
        for v54 = 1:v27
            for v55 = 1:v28
                v0[v55,v54] += v1[v55,v54]
            end
        end
        v26[] := (v2[] - 1)
        for v56 = 1:v27
            for v57 = 1:v28
                let v58 = v1[v57,v56]
                    if !isequal((v58 > 0.0),false)
                        v3[v57,v56,identity(v26[] + 1)] <<Finch.initwrite(false)>>= (v58 > 0.0)
                    end
                end
            end
        end
        return v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v3,v21,v22,v2,v1,v23,v0,v24,v25
    end
end)

function kernel_f951756b01af4cbdac6eaf4960a28d7e(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28)
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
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
    glam_s_v23 = Finch.Scalar{0, Int64}(glam_scalar_value(v23))
    glam_s_v26 = Finch.Scalar{0, Int64}(glam_scalar_value(v26))
    glam_results = kernel_f951756b01af4cbdac6eaf4960a28d7e_scalars(v0, v1, glam_s_v2, v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, v9, v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, v16, v17, v18, glam_s_v19, v20, v21, v22, glam_s_v23, v24, v25, glam_s_v26, v27, v28)
    glam_scalar_store!(v2, glam_s_v2)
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
    glam_scalar_store!(v23, glam_s_v23)
    glam_scalar_store!(v26, glam_s_v26)
    return map(x -> x === glam_s_v26 ? v26 : x === glam_s_v23 ? v23 : x === glam_s_v19 ? v19 : x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 44
# arguments: #unvisited_stored#30850 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#30851 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#30848 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#30849 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#30792_stored#30800 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30897 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30927 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30988 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30781_alt#30869 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30792 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30881 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30911 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30781 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30805 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30821 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_est#30852 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_use_dense#30847 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30792_stored#30800, ##G_T#30792_stored#30897, ##G_T#30792_stored#30927, ##G_T#30792_stored#30957, ##G_T#30792_stored#30988, ##frontier#30781_alt#30869, #G_T#30792, #G_stored#30797, #G_stored#30881, #G_stored#30911, #G_stored#30941, #G_stored#30972, #frontier#30781, #frontier_alt#30805, #unvisited_alt#30821, #unvisited_use_dense#30847, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_4f2c166e78584087a94b49a91cb2685e

# block kernel 45
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#30792_stored#30800 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30897 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30927 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30988 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30781_alt#30869 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30792 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30881 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30911 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30781 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30805 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30821 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_nnz_count#30825 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_nnz_delta#34928 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#30792_stored#30800, ##G_T#30792_stored#30897, ##G_T#30792_stored#30927, ##G_T#30792_stored#30957, ##G_T#30792_stored#30988, ##frontier#30781_alt#30869, #G_T#30792, #G_stored#30797, #G_stored#30881, #G_stored#30911, #G_stored#30941, #G_stored#30972, #frontier#30781, #frontier_alt#30805, #unvisited_alt#30821, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, #unvisited_nnz_count#30825
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v21 = Finch.Scalar{0, Int64}(0)
        v22 = Finch.Scalar{0, Int64}(0)
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v25 = Finch.Scalar{0, Int64}(0)
        v26 = Finch.Scalar{0, Int64}(0)
        v27 = 1
        v28 = 1
    Finch.@finch_kernel function kernel_46042e75af3642df9cce431e562ff3c4_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28)
        v26 .= 0
        for v54 = 1:v27
            for v55 = 1:v28
                v26[] += Finch.and(v0[v55,v54],!(isequal(v1[v55,v54],0.0)))
            end
        end
        v25[] += -(v26[])
        for v56 = 1:v27
            for v57 = 1:v28
                v0[v57,v56] &= isequal(v1[v57,v56],0.0)
            end
        end
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v1,v22,v23,v0,v24,v25
    end
end)

function kernel_46042e75af3642df9cce431e562ff3c4(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28)
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v21 = Finch.Scalar{0, Int64}(glam_scalar_value(v21))
    glam_s_v22 = Finch.Scalar{0, Int64}(glam_scalar_value(v22))
    glam_s_v25 = Finch.Scalar{0, Int64}(glam_scalar_value(v25))
    glam_s_v26 = Finch.Scalar{0, Int64}(glam_scalar_value(v26))
    glam_results = kernel_46042e75af3642df9cce431e562ff3c4_scalars(v0, v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, v15, v16, v17, v18, v19, v20, glam_s_v21, glam_s_v22, v23, v24, glam_s_v25, glam_s_v26, v27, v28)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v21, glam_s_v21)
    glam_scalar_store!(v22, glam_s_v22)
    glam_scalar_store!(v25, glam_s_v25)
    glam_scalar_store!(v26, glam_s_v26)
    return map(x -> x === glam_s_v26 ? v26 : x === glam_s_v25 ? v25 : x === glam_s_v22 ? v22 : x === glam_s_v21 ? v21 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 46
# arguments: #unvisited_stored#30853 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#30854 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#30855 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#30856 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#30792_stored#30800 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30897 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30927 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30988 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30781_alt#30869 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30792 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30881 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30911 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30781 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30805 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30821 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#30847 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_to_sparse#30857 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30792_stored#30800, ##G_T#30792_stored#30897, ##G_T#30792_stored#30927, ##G_T#30792_stored#30957, ##G_T#30792_stored#30988, ##frontier#30781_alt#30869, #G_T#30792, #G_stored#30797, #G_stored#30881, #G_stored#30911, #G_stored#30941, #G_stored#30972, #frontier#30781, #frontier_alt#30805, #unvisited_alt#30821, #unvisited_to_sparse#30857, #unvisited_use_dense#30847, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_3663cc69f0c94f47aa80a5ef5f4eb394

# block kernel 47
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#30792_stored#30800 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30897 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30927 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30988 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30781_alt#30869 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30792 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30881 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30911 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30781 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30805 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#30847 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30821 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#30792_stored#30800, ##G_T#30792_stored#30897, ##G_T#30792_stored#30927, ##G_T#30792_stored#30957, ##G_T#30792_stored#30988, ##frontier#30781_alt#30869, #G_T#30792, #G_stored#30797, #G_stored#30881, #G_stored#30911, #G_stored#30941, #G_stored#30972, #frontier#30781, #frontier_alt#30805, #unvisited_alt#30821, #unvisited_use_dense#30847, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_f5e6fa46804f4cc3999caa3a00a17730

# block kernel 48
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#30792_stored#30800 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30897 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30927 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30988 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30781_alt#30869 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30792 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30881 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30911 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30781 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30805 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#30847 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30821 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#30792_stored#30800, ##G_T#30792_stored#30897, ##G_T#30792_stored#30927, ##G_T#30792_stored#30957, ##G_T#30792_stored#30988, ##frontier#30781_alt#30869, #G_T#30792, #G_stored#30797, #G_stored#30881, #G_stored#30911, #G_stored#30941, #G_stored#30972, #frontier#30781, #frontier_alt#30805, #unvisited_alt#30821, #unvisited_use_dense#30847, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v16 = Finch.Scalar{false, Bool}(false)
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v21 = Finch.Scalar{0, Int64}(0)
        v22 = Finch.Scalar{0, Int64}(0)
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v26 = 1
        v27 = 1
    Finch.@finch_kernel function kernel_4b815eaac8c541b4ae349a7121ea7d25_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27)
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

function kernel_4b815eaac8c541b4ae349a7121ea7d25(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27)
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v16 = Finch.Scalar{false, Bool}(glam_scalar_value(v16))
    glam_s_v21 = Finch.Scalar{0, Int64}(glam_scalar_value(v21))
    glam_s_v22 = Finch.Scalar{0, Int64}(glam_scalar_value(v22))
    glam_results = kernel_4b815eaac8c541b4ae349a7121ea7d25_scalars(v0, v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, v15, glam_s_v16, v17, v18, v19, v20, glam_s_v21, glam_s_v22, v23, v24, v25, v26, v27)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v16, glam_s_v16)
    glam_scalar_store!(v21, glam_s_v21)
    glam_scalar_store!(v22, glam_s_v22)
    return map(x -> x === glam_s_v22 ? v22 : x === glam_s_v21 ? v21 : x === glam_s_v16 ? v16 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 49
# arguments: ##unvisited_alt#30821_stored#30860 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##unvisited_alt#30821_stored#30861 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#30858 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#30859 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#30792_stored#30800 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30897 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30927 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30988 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30781_alt#30869 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30792 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30881 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30911 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30781 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30805 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30821 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_est#30862 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_use_dense#30847 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30792_stored#30800, ##G_T#30792_stored#30897, ##G_T#30792_stored#30927, ##G_T#30792_stored#30957, ##G_T#30792_stored#30988, ##frontier#30781_alt#30869, #G_T#30792, #G_stored#30797, #G_stored#30881, #G_stored#30911, #G_stored#30941, #G_stored#30972, #frontier#30781, #frontier_alt#30805, #unvisited_alt#30821, #unvisited_use_dense#30847, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_4f2c166e78584087a94b49a91cb2685e

# block kernel 50
# arguments: #unvisited_alt#30821 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#30792_stored#30800 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30897 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30927 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30988 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30781_alt#30869 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30792 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30881 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30911 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30781 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30805 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #unvisited_nnz_count#30825 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#30792_stored#30800, ##G_T#30792_stored#30897, ##G_T#30792_stored#30927, ##G_T#30792_stored#30957, ##G_T#30792_stored#30988, ##frontier#30781_alt#30869, #G_T#30792, #G_stored#30797, #G_stored#30881, #G_stored#30911, #G_stored#30941, #G_stored#30972, #frontier#30781, #frontier_alt#30805, #unvisited_alt#30821, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, #unvisited_nnz_count#30825
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v20 = Finch.Scalar{0, Int64}(0)
        v21 = Finch.Scalar{0, Int64}(0)
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v25 = Finch.Scalar{0, Int64}(0)
        v26 = 1
        v27 = 1
    Finch.@finch_kernel function kernel_401816e6849a4eb8b22af10984d4f62f_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27)
        v24 .= false
        v25 .= 0
        for v53 = 1:v26
            for v54 = 1:v27
                let v55 = v1[v54,v53]
                    let v56 = v0[v54,v53]
                        v24[v54,v53] <<Finch.initwrite(false)>>= Finch.and(v56,isequal(v55,0.0))
                        v25[] += !isequal(Finch.and(v56,isequal(v55,0.0)),false)
                    end
                end
            end
        end
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v0,v16,v17,v18,v19,v20,v1,v21,v22,v24,v23,v25
    end
end)

function kernel_401816e6849a4eb8b22af10984d4f62f(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27)
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v20 = Finch.Scalar{0, Int64}(glam_scalar_value(v20))
    glam_s_v21 = Finch.Scalar{0, Int64}(glam_scalar_value(v21))
    glam_s_v25 = Finch.Scalar{0, Int64}(glam_scalar_value(v25))
    glam_results = kernel_401816e6849a4eb8b22af10984d4f62f_scalars(v0, v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, v15, v16, v17, v18, v19, glam_s_v20, glam_s_v21, v22, v23, v24, glam_s_v25, v26, v27)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v20, glam_s_v20)
    glam_scalar_store!(v21, glam_s_v21)
    glam_scalar_store!(v25, glam_s_v25)
    return map(x -> x === glam_s_v25 ? v25 : x === glam_s_v21 ? v21 : x === glam_s_v20 ? v20 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 51
# arguments: #unvisited_stored#30863 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#30864 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#30865 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#30866 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#30792_stored#30800 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30897 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30927 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30988 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30781_alt#30869 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30792 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30881 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30911 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30781 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30805 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30821 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#30847 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_to_sparse#30867 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30792_stored#30800, ##G_T#30792_stored#30897, ##G_T#30792_stored#30927, ##G_T#30792_stored#30957, ##G_T#30792_stored#30988, ##frontier#30781_alt#30869, #G_T#30792, #G_stored#30797, #G_stored#30881, #G_stored#30911, #G_stored#30941, #G_stored#30972, #frontier#30781, #frontier_alt#30805, #unvisited_alt#30821, #unvisited_to_sparse#30867, #unvisited_use_dense#30847, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_3663cc69f0c94f47aa80a5ef5f4eb394

# block kernel 52
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#30792_stored#30800 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30897 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30927 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30988 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30781_alt#30869 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30792 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30881 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30911 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30781 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30805 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#30847 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30821 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#30792_stored#30800, ##G_T#30792_stored#30897, ##G_T#30792_stored#30927, ##G_T#30792_stored#30957, ##G_T#30792_stored#30988, ##frontier#30781_alt#30869, #G_T#30792, #G_stored#30797, #G_stored#30881, #G_stored#30911, #G_stored#30941, #G_stored#30972, #frontier#30781, #frontier_alt#30805, #unvisited_alt#30821, #unvisited_use_dense#30847, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_f5e6fa46804f4cc3999caa3a00a17730

# block kernel 53
# arguments: #unvisited_alt#30821 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#30792_stored#30800 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30897 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30927 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30988 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30781_alt#30869 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30792 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30881 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30911 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30781 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30805 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#30847 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#30792_stored#30800, ##G_T#30792_stored#30897, ##G_T#30792_stored#30927, ##G_T#30792_stored#30957, ##G_T#30792_stored#30988, ##frontier#30781_alt#30869, #G_T#30792, #G_stored#30797, #G_stored#30881, #G_stored#30911, #G_stored#30941, #G_stored#30972, #frontier#30781, #frontier_alt#30805, #unvisited_alt#30821, #unvisited_use_dense#30847, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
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
        v26 = 1
        v27 = 1
    Finch.@finch_kernel function kernel_ae40befe8d524653a2c23d2543e1465c_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27)
        for v53 = 1:v26
            for v54 = 1:v27
                v0[v54,v53] &= isequal(v1[v54,v53],0.0)
            end
        end
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v0,v16,v17,v18,v19,v20,v21,v1,v22,v23,v24,v25
    end
end)

function kernel_ae40befe8d524653a2c23d2543e1465c(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27)
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v16 = Finch.Scalar{false, Bool}(glam_scalar_value(v16))
    glam_s_v21 = Finch.Scalar{0, Int64}(glam_scalar_value(v21))
    glam_s_v22 = Finch.Scalar{0, Int64}(glam_scalar_value(v22))
    glam_results = kernel_ae40befe8d524653a2c23d2543e1465c_scalars(v0, v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, v15, glam_s_v16, v17, v18, v19, v20, glam_s_v21, glam_s_v22, v23, v24, v25, v26, v27)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v16, glam_s_v16)
    glam_scalar_store!(v21, glam_s_v21)
    glam_scalar_store!(v22, glam_s_v22)
    return map(x -> x === glam_s_v22 ? v22 : x === glam_s_v21 ? v21 : x === glam_s_v16 ? v16 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 54
# arguments: #unvisited_use_dense#30847 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#30792_stored#30800 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30897 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30927 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30988 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30781_alt#30869 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30792 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30881 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30911 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30781 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30805 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30821 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_dense#30824 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30792_stored#30800, ##G_T#30792_stored#30897, ##G_T#30792_stored#30927, ##G_T#30792_stored#30957, ##G_T#30792_stored#30988, ##frontier#30781_alt#30869, #G_T#30792, #G_stored#30797, #G_stored#30881, #G_stored#30911, #G_stored#30941, #G_stored#30972, #frontier#30781, #frontier_alt#30805, #unvisited_alt#30821, #unvisited_in_dense#30824, #unvisited_use_dense#30847, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_eb0297d4ad0947389b777acff92e3dc6

# block kernel 55
# arguments: #frontier_stored#30793 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#30794 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_stored#30795 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_size#30796 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#30798 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_size#30799 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#30792_stored#30800 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_size#30801 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#30792_stored#30897 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30927 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30988 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30781_alt#30869 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30792 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30881 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30911 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30781 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30805 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30821 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30824 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #push_pull_cost#30802 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#30803 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#30804 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30792_stored#30800, ##G_T#30792_stored#30897, ##G_T#30792_stored#30927, ##G_T#30792_stored#30957, ##G_T#30792_stored#30988, ##frontier#30781_alt#30869, #G_T#30792, #G_stored#30797, #G_stored#30881, #G_stored#30911, #G_stored#30941, #G_stored#30972, #frontier#30781, #frontier_alt#30805, #push_pull_condition#30804, #unvisited_alt#30821, #unvisited_in_dense#30824, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_c4dee1ff82954fadb233df6cd7761938

# block kernel 56
# arguments: #frontier_stored#30937 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#30938 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_stored#30939 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_size#30940 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#30941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#30942 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#30781_alt#30869_size#30935 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#30781_alt#30869_size#30936 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#30792_stored#30800 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30897 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30927 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30988 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30781_alt#30869 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30792 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30881 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30911 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30781 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30805 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30821 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30824 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30781_est#30943 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30781_use_dense#30934 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30792_stored#30800, ##G_T#30792_stored#30897, ##G_T#30792_stored#30927, ##G_T#30792_stored#30957, ##G_T#30792_stored#30988, ##frontier#30781_alt#30869, ##frontier#30781_use_dense#30934, #G_T#30792, #G_stored#30797, #G_stored#30881, #G_stored#30911, #G_stored#30941, #G_stored#30972, #frontier#30781, #frontier_alt#30805, #unvisited_alt#30821, #unvisited_in_dense#30824, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_08e560cf2aaa49f5b879700be14036f2_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34)
        v33[] := min(((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)) * max(min(v4[],v5[]),1)),(v6[] * v7[]))
        v34[] := (v33[] > (0.04 * (v6[] * v7[])))
        return v8,v9,v10,v11,v12,v13,v34,v14,v15,v16,v17,v4,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32
    end
end)

function kernel_08e560cf2aaa49f5b879700be14036f2(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v29, v30, v31, v32, v33, v34)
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
    glam_results = kernel_08e560cf2aaa49f5b879700be14036f2_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, glam_s_v15, glam_s_v16, glam_s_v17, glam_s_v18, v19, v20, v21, glam_s_v22, v23, v24, v25, v26, glam_s_v27, v28, glam_s_v29, v30, v31, v32, glam_s_v33, glam_s_v34)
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
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#30792_stored#30800 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30897 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30927 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30988 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#30792 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30881 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30911 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30781 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30805 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30821 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30824 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30781_alt#30869 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ###frontier#30781_alt#30869_nnz_count#30873 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#30792_stored#30800, ##G_T#30792_stored#30897, ##G_T#30792_stored#30927, ##G_T#30792_stored#30957, ##G_T#30792_stored#30988, ##frontier#30781_alt#30869, #G_T#30792, #G_stored#30797, #G_stored#30881, #G_stored#30911, #G_stored#30941, #G_stored#30972, #frontier#30781, #frontier_alt#30805, #unvisited_alt#30821, #unvisited_in_dense#30824, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ###frontier#30781_alt#30869_nnz_count#30873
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
    Finch.@finch_kernel function kernel_1043cd53096d49bd8c6499f7c9ee0367_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v30)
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

function kernel_1043cd53096d49bd8c6499f7c9ee0367(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v30)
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
    glam_results = kernel_1043cd53096d49bd8c6499f7c9ee0367_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, v15, v16, glam_s_v17, v18, v19, v20, glam_s_v21, glam_s_v22, v23, v24, v25, glam_s_v26, v27, v28, v30)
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
# arguments: ###frontier#30781_alt#30869_stored#30944 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#30781_alt#30869_stored#30945 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#30781_alt#30869_size#30946 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#30781_alt#30869_size#30947 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#30792_stored#30800 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30897 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30927 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30988 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30781_alt#30869 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30792 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30881 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30911 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30781 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30805 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30821 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30824 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30781_use_dense#30934 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#30781_to_sparse#30948 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30792_stored#30800, ##G_T#30792_stored#30897, ##G_T#30792_stored#30927, ##G_T#30792_stored#30957, ##G_T#30792_stored#30988, ##frontier#30781_alt#30869, ##frontier#30781_to_sparse#30948, ##frontier#30781_use_dense#30934, #G_T#30792, #G_stored#30797, #G_stored#30881, #G_stored#30911, #G_stored#30941, #G_stored#30972, #frontier#30781, #frontier_alt#30805, #unvisited_alt#30821, #unvisited_in_dense#30824, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_d3b0ee4ab18d421691ce2b69fb675658

# block kernel 59
# arguments: ##frontier#30781_alt#30869 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#30792_stored#30800 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30897 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30927 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30988 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30781_use_dense#30934 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#30792 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30881 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30911 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#30805 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30821 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30824 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#30781 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#30792_stored#30800, ##G_T#30792_stored#30897, ##G_T#30792_stored#30927, ##G_T#30792_stored#30957, ##G_T#30792_stored#30988, ##frontier#30781_alt#30869, ##frontier#30781_use_dense#30934, #G_T#30792, #G_stored#30797, #G_stored#30881, #G_stored#30911, #G_stored#30941, #G_stored#30972, #frontier#30781, #frontier_alt#30805, #unvisited_alt#30821, #unvisited_in_dense#30824, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_0a25c797f400434b8e73356752a1c268

# block kernel 60
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#30792_stored#30800 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30897 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30927 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30988 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30781_alt#30869 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30781_use_dense#30934 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#30792 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30881 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30911 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#30805 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30821 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30824 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#30781 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#30792_stored#30800, ##G_T#30792_stored#30897, ##G_T#30792_stored#30927, ##G_T#30792_stored#30957, ##G_T#30792_stored#30988, ##frontier#30781_alt#30869, ##frontier#30781_use_dense#30934, #G_T#30792, #G_stored#30797, #G_stored#30881, #G_stored#30911, #G_stored#30941, #G_stored#30972, #frontier#30781, #frontier_alt#30805, #unvisited_alt#30821, #unvisited_in_dense#30824, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_cd9005ec6ab04d90bd65e1a81d48a4af_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v30)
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

function kernel_cd9005ec6ab04d90bd65e1a81d48a4af(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v30)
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
    glam_results = kernel_cd9005ec6ab04d90bd65e1a81d48a4af_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, v16, v17, glam_s_v18, v19, v20, v21, glam_s_v22, glam_s_v23, v24, v25, v26, v27, v28, v30)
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
# arguments: ##frontier#30781_use_dense#30934 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#30792_stored#30800 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30897 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30927 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30988 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30781_alt#30869 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30792 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30881 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30911 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30781 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30805 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30821 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30824 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30781_in_dense#30872 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30792_stored#30800, ##G_T#30792_stored#30897, ##G_T#30792_stored#30927, ##G_T#30792_stored#30957, ##G_T#30792_stored#30988, ##frontier#30781_alt#30869, ##frontier#30781_in_dense#30872, #G_T#30792, #G_stored#30797, #G_stored#30881, #G_stored#30911, #G_stored#30941, #G_stored#30972, #frontier#30781, #frontier_alt#30805, #unvisited_alt#30821, #unvisited_in_dense#30824, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_d56251daba0b479586067204ec2afbb6

# block kernel 62
# arguments: #frontier_stored#30952 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#30953 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_size#30954 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_stored#30955 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_stored#30956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_size#30958 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#30781_alt#30869_size#30950 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#30781_alt#30869_size#30951 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#30792_stored#30800 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30897 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30927 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30988 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30781_alt#30869 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30792 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30881 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30911 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30781 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30805 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30821 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30824 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30781_est#30959 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30781_use_dense#30949 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30792_stored#30800, ##G_T#30792_stored#30897, ##G_T#30792_stored#30927, ##G_T#30792_stored#30957, ##G_T#30792_stored#30988, ##frontier#30781_alt#30869, ##frontier#30781_use_dense#30949, #G_T#30792, #G_stored#30797, #G_stored#30881, #G_stored#30911, #G_stored#30941, #G_stored#30972, #frontier#30781, #frontier_alt#30805, #unvisited_alt#30821, #unvisited_in_dense#30824, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_4a47ab0beb27445c9c79fbf464c7ed96_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35)
        v34[] := min(((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)) * max(min(min(v4[],v5[]),(v6[] / max(max(v4[],v5[]),1))),1)),(v7[] * v8[]))
        v35[] := (v34[] > (0.04 * (v7[] * v8[])))
        return v9,v10,v11,v5,v12,v13,v35,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33
    end
end)

function kernel_4a47ab0beb27445c9c79fbf464c7ed96(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v29, v30, v31, v32, v33, v34, v35)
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
    glam_results = kernel_4a47ab0beb27445c9c79fbf464c7ed96_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, glam_s_v15, glam_s_v16, glam_s_v17, glam_s_v18, glam_s_v19, v20, v21, v22, glam_s_v23, v24, v25, v26, v27, glam_s_v28, v29, glam_s_v30, v31, v32, v33, glam_s_v34, glam_s_v35)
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
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30792 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#30792_stored#30800 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30897 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30927 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30988 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30881 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30911 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30781 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30805 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30821 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30824 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30781_alt#30869 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ###frontier#30781_alt#30869_nnz_count#30873 :: FiberTensorFType(ElementLevelFType(fv=0)), #short_circuit#36408 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64)
# produces: ##G_T#30792_stored#30800, ##G_T#30792_stored#30897, ##G_T#30792_stored#30927, ##G_T#30792_stored#30957, ##G_T#30792_stored#30988, ##frontier#30781_alt#30869, #G_T#30792, #G_stored#30797, #G_stored#30881, #G_stored#30911, #G_stored#30941, #G_stored#30972, #frontier#30781, #frontier_alt#30805, #unvisited_alt#30821, #unvisited_in_dense#30824, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ###frontier#30781_alt#30869_nnz_count#30873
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
    Finch.@finch_kernel function kernel_5ac57cb0d6854688bc0d65054cf9f6f5_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30)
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

function kernel_5ac57cb0d6854688bc0d65054cf9f6f5(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v29, v30)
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
    glam_results = kernel_5ac57cb0d6854688bc0d65054cf9f6f5_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, v15, glam_s_v16, v17, v18, v19, v20, glam_s_v21, glam_s_v22, v23, v24, v25, glam_s_v26, v27, v28, v29, v30)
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
# arguments: ###frontier#30781_alt#30869_stored#30960 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#30781_alt#30869_stored#30961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#30781_alt#30869_size#30962 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#30781_alt#30869_size#30963 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#30792_stored#30800 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30897 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30927 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30988 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30781_alt#30869 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30792 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30881 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30911 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30781 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30805 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30821 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30824 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30781_use_dense#30949 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#30781_to_sparse#30964 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30792_stored#30800, ##G_T#30792_stored#30897, ##G_T#30792_stored#30927, ##G_T#30792_stored#30957, ##G_T#30792_stored#30988, ##frontier#30781_alt#30869, ##frontier#30781_to_sparse#30964, ##frontier#30781_use_dense#30949, #G_T#30792, #G_stored#30797, #G_stored#30881, #G_stored#30911, #G_stored#30941, #G_stored#30972, #frontier#30781, #frontier_alt#30805, #unvisited_alt#30821, #unvisited_in_dense#30824, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_d3b0ee4ab18d421691ce2b69fb675658

# block kernel 65
# arguments: ##frontier#30781_alt#30869 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#30792_stored#30800 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30897 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30927 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30988 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30781_use_dense#30949 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#30792 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30881 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30911 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#30805 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30821 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30824 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#30781 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#30792_stored#30800, ##G_T#30792_stored#30897, ##G_T#30792_stored#30927, ##G_T#30792_stored#30957, ##G_T#30792_stored#30988, ##frontier#30781_alt#30869, ##frontier#30781_use_dense#30949, #G_T#30792, #G_stored#30797, #G_stored#30881, #G_stored#30911, #G_stored#30941, #G_stored#30972, #frontier#30781, #frontier_alt#30805, #unvisited_alt#30821, #unvisited_in_dense#30824, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_0a25c797f400434b8e73356752a1c268

# block kernel 66
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30792 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#30792_stored#30800 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30897 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30927 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30988 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30781_alt#30869 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30781_use_dense#30949 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30881 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30911 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#30805 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30821 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30824 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#30781 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #short_circuit#36495 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64)
# produces: ##G_T#30792_stored#30800, ##G_T#30792_stored#30897, ##G_T#30792_stored#30927, ##G_T#30792_stored#30957, ##G_T#30792_stored#30988, ##frontier#30781_alt#30869, ##frontier#30781_use_dense#30949, #G_T#30792, #G_stored#30797, #G_stored#30881, #G_stored#30911, #G_stored#30941, #G_stored#30972, #frontier#30781, #frontier_alt#30805, #unvisited_alt#30821, #unvisited_in_dense#30824, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_62e024022a7f41b0a175e5e9d1e9be22_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30)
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

function kernel_62e024022a7f41b0a175e5e9d1e9be22(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v29, v30)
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
    glam_results = kernel_62e024022a7f41b0a175e5e9d1e9be22_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, v16, glam_s_v17, v18, v19, v20, v21, glam_s_v22, glam_s_v23, v24, v25, v26, v27, v28, v29, v30)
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
# arguments: ##frontier#30781_use_dense#30949 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#30792_stored#30800 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30897 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30927 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30988 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30781_alt#30869 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30792 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30881 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30911 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30781 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30805 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30821 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30824 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30781_in_dense#30872 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30792_stored#30800, ##G_T#30792_stored#30897, ##G_T#30792_stored#30927, ##G_T#30792_stored#30957, ##G_T#30792_stored#30988, ##frontier#30781_alt#30869, ##frontier#30781_in_dense#30872, #G_T#30792, #G_stored#30797, #G_stored#30881, #G_stored#30911, #G_stored#30941, #G_stored#30972, #frontier#30781, #frontier_alt#30805, #unvisited_alt#30821, #unvisited_in_dense#30824, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_d56251daba0b479586067204ec2afbb6

# block kernel 68
# arguments: #frontier_stored#30793 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#30794 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_stored#30795 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_size#30796 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#30798 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_size#30799 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#30792_stored#30800 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_size#30801 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#30792_stored#30897 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30927 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30988 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30781_alt#30869 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30792 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30881 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30911 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30781 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30805 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30821 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30824 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #push_pull_cost#30802 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#30803 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#30804 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30792_stored#30800, ##G_T#30792_stored#30897, ##G_T#30792_stored#30927, ##G_T#30792_stored#30957, ##G_T#30792_stored#30988, ##frontier#30781_alt#30869, #G_T#30792, #G_stored#30797, #G_stored#30881, #G_stored#30911, #G_stored#30941, #G_stored#30972, #frontier#30781, #frontier_alt#30805, #push_pull_condition#30804, #unvisited_alt#30821, #unvisited_in_dense#30824, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_c4dee1ff82954fadb233df6cd7761938

# block kernel 69
# arguments: #frontier_stored#30968 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##unvisited_alt#30821_size#30969 :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_stored#30970 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_size#30971 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#30972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##unvisited_alt#30821_stored#30973 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#30781_alt#30869_size#30966 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#30781_alt#30869_size#30967 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#30792_stored#30800 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30897 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30927 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30988 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30781_alt#30869 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30792 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30881 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30911 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30781 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30805 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30821 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30824 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30781_est#30974 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30781_use_dense#30965 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30792_stored#30800, ##G_T#30792_stored#30897, ##G_T#30792_stored#30927, ##G_T#30792_stored#30957, ##G_T#30792_stored#30988, ##frontier#30781_alt#30869, ##frontier#30781_use_dense#30965, #G_T#30792, #G_stored#30797, #G_stored#30881, #G_stored#30911, #G_stored#30941, #G_stored#30972, #frontier#30781, #frontier_alt#30805, #unvisited_alt#30821, #unvisited_in_dense#30824, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_c31e51ec9837421bb0217758d2c53f76_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34)
        v33[] := min(((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)) * max(min(v4[],v5[]),1)),(v6[] * v7[]))
        v34[] := (v33[] > (0.04 * (v6[] * v7[])))
        return v8,v9,v10,v11,v12,v13,v34,v14,v15,v16,v17,v18,v4,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32
    end
end)

function kernel_c31e51ec9837421bb0217758d2c53f76(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v29, v30, v31, v32, v33, v34)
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
    glam_results = kernel_c31e51ec9837421bb0217758d2c53f76_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, glam_s_v15, glam_s_v16, glam_s_v17, glam_s_v18, v19, v20, v21, glam_s_v22, v23, v24, v25, v26, glam_s_v27, v28, glam_s_v29, v30, v31, v32, glam_s_v33, glam_s_v34)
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
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#30821 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#30792_stored#30800 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30897 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30927 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30988 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#30792 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30881 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30911 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30781 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30805 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_dense#30824 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30781_alt#30869 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ###frontier#30781_alt#30869_nnz_count#30873 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#30792_stored#30800, ##G_T#30792_stored#30897, ##G_T#30792_stored#30927, ##G_T#30792_stored#30957, ##G_T#30792_stored#30988, ##frontier#30781_alt#30869, #G_T#30792, #G_stored#30797, #G_stored#30881, #G_stored#30911, #G_stored#30941, #G_stored#30972, #frontier#30781, #frontier_alt#30805, #unvisited_alt#30821, #unvisited_in_dense#30824, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ###frontier#30781_alt#30869_nnz_count#30873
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
    Finch.@finch_kernel function kernel_a7c16bf7ac4b44cc993167074c6e623d_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v30)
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

function kernel_a7c16bf7ac4b44cc993167074c6e623d(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v30)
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
    glam_results = kernel_a7c16bf7ac4b44cc993167074c6e623d_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, v15, glam_s_v16, v17, v18, v19, glam_s_v20, glam_s_v21, v22, v23, v24, v25, glam_s_v26, v27, v28, v30)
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
# arguments: ###frontier#30781_alt#30869_stored#30975 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#30781_alt#30869_stored#30976 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#30781_alt#30869_size#30977 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#30781_alt#30869_size#30978 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#30792_stored#30800 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30897 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30927 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30988 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30781_alt#30869 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30792 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30881 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30911 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30781 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30805 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30821 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30824 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30781_use_dense#30965 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#30781_to_sparse#30979 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30792_stored#30800, ##G_T#30792_stored#30897, ##G_T#30792_stored#30927, ##G_T#30792_stored#30957, ##G_T#30792_stored#30988, ##frontier#30781_alt#30869, ##frontier#30781_to_sparse#30979, ##frontier#30781_use_dense#30965, #G_T#30792, #G_stored#30797, #G_stored#30881, #G_stored#30911, #G_stored#30941, #G_stored#30972, #frontier#30781, #frontier_alt#30805, #unvisited_alt#30821, #unvisited_in_dense#30824, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_d3b0ee4ab18d421691ce2b69fb675658

# block kernel 72
# arguments: ##frontier#30781_alt#30869 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#30792_stored#30800 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30897 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30927 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30988 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30781_use_dense#30965 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#30792 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30881 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30911 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#30805 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30821 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30824 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#30781 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#30792_stored#30800, ##G_T#30792_stored#30897, ##G_T#30792_stored#30927, ##G_T#30792_stored#30957, ##G_T#30792_stored#30988, ##frontier#30781_alt#30869, ##frontier#30781_use_dense#30965, #G_T#30792, #G_stored#30797, #G_stored#30881, #G_stored#30911, #G_stored#30941, #G_stored#30972, #frontier#30781, #frontier_alt#30805, #unvisited_alt#30821, #unvisited_in_dense#30824, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_0a25c797f400434b8e73356752a1c268

# block kernel 73
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#30821 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#30792_stored#30800 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30897 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30927 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30988 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30781_alt#30869 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30781_use_dense#30965 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#30792 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30881 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30911 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#30805 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_dense#30824 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#30781 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#30792_stored#30800, ##G_T#30792_stored#30897, ##G_T#30792_stored#30927, ##G_T#30792_stored#30957, ##G_T#30792_stored#30988, ##frontier#30781_alt#30869, ##frontier#30781_use_dense#30965, #G_T#30792, #G_stored#30797, #G_stored#30881, #G_stored#30911, #G_stored#30941, #G_stored#30972, #frontier#30781, #frontier_alt#30805, #unvisited_alt#30821, #unvisited_in_dense#30824, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_89bc093d71444c28b1232ec7a48dba95_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v30)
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

function kernel_89bc093d71444c28b1232ec7a48dba95(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v30)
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
    glam_results = kernel_89bc093d71444c28b1232ec7a48dba95_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, v16, glam_s_v17, v18, v19, v20, glam_s_v21, glam_s_v22, v23, v24, v25, v26, v27, v28, v30)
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
# arguments: ##frontier#30781_use_dense#30965 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#30792_stored#30800 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30897 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30927 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30988 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30781_alt#30869 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30792 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30881 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30911 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30781 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30805 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30821 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30824 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30781_in_dense#30872 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30792_stored#30800, ##G_T#30792_stored#30897, ##G_T#30792_stored#30927, ##G_T#30792_stored#30957, ##G_T#30792_stored#30988, ##frontier#30781_alt#30869, ##frontier#30781_in_dense#30872, #G_T#30792, #G_stored#30797, #G_stored#30881, #G_stored#30911, #G_stored#30941, #G_stored#30972, #frontier#30781, #frontier_alt#30805, #unvisited_alt#30821, #unvisited_in_dense#30824, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_d56251daba0b479586067204ec2afbb6

# block kernel 75
# arguments: #frontier_stored#30983 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##unvisited_alt#30821_size#30984 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#30792_size#30985 :: FiberTensorFType(ElementLevelFType(fv=0)), ##unvisited_alt#30821_stored#30986 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_stored#30987 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30988 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_size#30989 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#30781_alt#30869_size#30981 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#30781_alt#30869_size#30982 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#30792_stored#30800 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30897 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30927 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30781_alt#30869 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30792 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30881 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30911 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30781 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30805 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30821 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30824 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30781_est#30990 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30781_use_dense#30980 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30792_stored#30800, ##G_T#30792_stored#30897, ##G_T#30792_stored#30927, ##G_T#30792_stored#30957, ##G_T#30792_stored#30988, ##frontier#30781_alt#30869, ##frontier#30781_use_dense#30980, #G_T#30792, #G_stored#30797, #G_stored#30881, #G_stored#30911, #G_stored#30941, #G_stored#30972, #frontier#30781, #frontier_alt#30805, #unvisited_alt#30821, #unvisited_in_dense#30824, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_fe008facf7e94629aecbb35a235364a5_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35)
        v34[] := min(((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)) * max(min(min(v4[],v5[]),(v6[] / max(max(v4[],v5[]),1))),1)),(v7[] * v8[]))
        v35[] := (v34[] > (0.04 * (v7[] * v8[])))
        return v9,v10,v11,v12,v5,v13,v35,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33
    end
end)

function kernel_fe008facf7e94629aecbb35a235364a5(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v29, v30, v31, v32, v33, v34, v35)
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
    glam_results = kernel_fe008facf7e94629aecbb35a235364a5_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, glam_s_v15, glam_s_v16, glam_s_v17, glam_s_v18, glam_s_v19, v20, v21, v22, glam_s_v23, v24, v25, v26, v27, glam_s_v28, v29, glam_s_v30, v31, v32, v33, glam_s_v34, glam_s_v35)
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
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30792 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#30821 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#30792_stored#30800 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30897 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30927 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30988 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30881 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30911 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30781 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30805 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_dense#30824 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30781_alt#30869 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ###frontier#30781_alt#30869_nnz_count#30873 :: FiberTensorFType(ElementLevelFType(fv=0)), #short_circuit#37561 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64)
# produces: ##G_T#30792_stored#30800, ##G_T#30792_stored#30897, ##G_T#30792_stored#30927, ##G_T#30792_stored#30957, ##G_T#30792_stored#30988, ##frontier#30781_alt#30869, #G_T#30792, #G_stored#30797, #G_stored#30881, #G_stored#30911, #G_stored#30941, #G_stored#30972, #frontier#30781, #frontier_alt#30805, #unvisited_alt#30821, #unvisited_in_dense#30824, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ###frontier#30781_alt#30869_nnz_count#30873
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
    Finch.@finch_kernel function kernel_8cc1d629b3e64ba59d365bd791ee7187_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30)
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

function kernel_8cc1d629b3e64ba59d365bd791ee7187(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v29, v30)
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
    glam_results = kernel_8cc1d629b3e64ba59d365bd791ee7187_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, glam_s_v15, v16, v17, v18, v19, glam_s_v20, glam_s_v21, v22, v23, v24, v25, glam_s_v26, v27, v28, v29, v30)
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
# arguments: ###frontier#30781_alt#30869_stored#30991 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#30781_alt#30869_stored#30992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#30781_alt#30869_size#30993 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#30781_alt#30869_size#30994 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#30792_stored#30800 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30897 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30927 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30988 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30781_alt#30869 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30792 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30881 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30911 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30781 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30805 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30821 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30824 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30781_use_dense#30980 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#30781_to_sparse#30995 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30792_stored#30800, ##G_T#30792_stored#30897, ##G_T#30792_stored#30927, ##G_T#30792_stored#30957, ##G_T#30792_stored#30988, ##frontier#30781_alt#30869, ##frontier#30781_to_sparse#30995, ##frontier#30781_use_dense#30980, #G_T#30792, #G_stored#30797, #G_stored#30881, #G_stored#30911, #G_stored#30941, #G_stored#30972, #frontier#30781, #frontier_alt#30805, #unvisited_alt#30821, #unvisited_in_dense#30824, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_d3b0ee4ab18d421691ce2b69fb675658

# block kernel 78
# arguments: ##frontier#30781_alt#30869 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#30792_stored#30800 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30897 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30927 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30988 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30781_use_dense#30980 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#30792 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30881 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30911 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#30805 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30821 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30824 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#30781 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#30792_stored#30800, ##G_T#30792_stored#30897, ##G_T#30792_stored#30927, ##G_T#30792_stored#30957, ##G_T#30792_stored#30988, ##frontier#30781_alt#30869, ##frontier#30781_use_dense#30980, #G_T#30792, #G_stored#30797, #G_stored#30881, #G_stored#30911, #G_stored#30941, #G_stored#30972, #frontier#30781, #frontier_alt#30805, #unvisited_alt#30821, #unvisited_in_dense#30824, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_0a25c797f400434b8e73356752a1c268

# block kernel 79
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30792 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#30821 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#30792_stored#30800 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30897 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30927 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30988 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30781_alt#30869 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30781_use_dense#30980 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30881 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30911 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#30805 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_dense#30824 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#30781 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #short_circuit#37648 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64)
# produces: ##G_T#30792_stored#30800, ##G_T#30792_stored#30897, ##G_T#30792_stored#30927, ##G_T#30792_stored#30957, ##G_T#30792_stored#30988, ##frontier#30781_alt#30869, ##frontier#30781_use_dense#30980, #G_T#30792, #G_stored#30797, #G_stored#30881, #G_stored#30911, #G_stored#30941, #G_stored#30972, #frontier#30781, #frontier_alt#30805, #unvisited_alt#30821, #unvisited_in_dense#30824, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_8f30d487d8714caab9b3b6b6fe77ba47_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30)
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

function kernel_8f30d487d8714caab9b3b6b6fe77ba47(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v29, v30)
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
    glam_results = kernel_8f30d487d8714caab9b3b6b6fe77ba47_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, glam_s_v16, v17, v18, v19, v20, glam_s_v21, glam_s_v22, v23, v24, v25, v26, v27, v28, v29, v30)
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
# arguments: ##frontier#30781_use_dense#30980 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#30792_stored#30800 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30897 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30927 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30988 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30781_alt#30869 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#30792 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30881 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30911 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30781 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30805 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30821 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30824 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30781_in_dense#30872 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30792_stored#30800, ##G_T#30792_stored#30897, ##G_T#30792_stored#30927, ##G_T#30792_stored#30957, ##G_T#30792_stored#30988, ##frontier#30781_alt#30869, ##frontier#30781_in_dense#30872, #G_T#30792, #G_stored#30797, #G_stored#30881, #G_stored#30911, #G_stored#30941, #G_stored#30972, #frontier#30781, #frontier_alt#30805, #unvisited_alt#30821, #unvisited_in_dense#30824, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_d56251daba0b479586067204ec2afbb6

# block kernel 81
# arguments: ##frontier#30781_stored#30813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30781_stored#30814 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#30805_size#30811 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier_alt#30805_size#30812 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#30792_stored#30800 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30897 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30927 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30988 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30781_alt#30869 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30781_in_dense#30872 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#30792 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30881 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30911 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30781 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30805 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30821 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30824 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_est#30815 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_use_dense#30810 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30792_stored#30800, ##G_T#30792_stored#30897, ##G_T#30792_stored#30927, ##G_T#30792_stored#30957, ##G_T#30792_stored#30988, ##frontier#30781_alt#30869, ##frontier#30781_in_dense#30872, #G_T#30792, #G_stored#30797, #G_stored#30881, #G_stored#30911, #G_stored#30941, #G_stored#30972, #frontier#30781, #frontier_alt#30805, #frontier_use_dense#30810, #unvisited_alt#30821, #unvisited_in_dense#30824, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_26e861ff06cf4db5acb933d0c08b0d64_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32)
        v31[] := min((max(v0[],1) * max(v1[],1)),(v2[] * v3[]))
        v32[] := (v31[] > (0.04 * (v2[] * v3[])))
        return v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v32,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30
    end
end)

function kernel_26e861ff06cf4db5acb933d0c08b0d64(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v29, v30, v31, v32)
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
    glam_results = kernel_26e861ff06cf4db5acb933d0c08b0d64_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, v9, glam_s_v10, v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, glam_s_v16, v17, v18, v19, glam_s_v20, v21, v22, v23, v24, glam_s_v25, v26, glam_s_v27, v28, v29, v30, glam_s_v31, glam_s_v32)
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
# arguments: ##frontier#30781_alt#30869 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#30792_stored#30800 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30897 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30927 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30988 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30781_in_dense#30872 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#30792 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30881 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30911 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30781 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30821 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30824 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30805 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier_alt#30805_nnz_count#30809 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#30792_stored#30800, ##G_T#30792_stored#30897, ##G_T#30792_stored#30927, ##G_T#30792_stored#30957, ##G_T#30792_stored#30988, ##frontier#30781_alt#30869, ##frontier#30781_in_dense#30872, #G_T#30792, #G_stored#30797, #G_stored#30881, #G_stored#30911, #G_stored#30941, #G_stored#30972, #frontier#30781, #frontier_alt#30805, #unvisited_alt#30821, #unvisited_in_dense#30824, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ##frontier_alt#30805_nnz_count#30809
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
    Finch.@finch_kernel function kernel_881d9abff6f842b1a90d25ee0b66f21e_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29)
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

function kernel_881d9abff6f842b1a90d25ee0b66f21e(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v29)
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
    glam_results = kernel_881d9abff6f842b1a90d25ee0b66f21e_scalars(v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, glam_s_v15, v16, v17, v18, v19, glam_s_v20, v21, glam_s_v22, v23, v24, v25, v26, glam_s_v27, v28, v29)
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
# arguments: ##frontier_alt#30805_stored#30816 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#30805_stored#30817 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#30805_size#30818 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier_alt#30805_size#30819 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#30792_stored#30800 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30897 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30927 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30988 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30781_alt#30869 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30781_in_dense#30872 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#30792 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30881 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30911 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30781 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30805 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30821 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30824 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_use_dense#30810 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_to_sparse#30820 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30792_stored#30800, ##G_T#30792_stored#30897, ##G_T#30792_stored#30927, ##G_T#30792_stored#30957, ##G_T#30792_stored#30988, ##frontier#30781_alt#30869, ##frontier#30781_in_dense#30872, #G_T#30792, #G_stored#30797, #G_stored#30881, #G_stored#30911, #G_stored#30941, #G_stored#30972, #frontier#30781, #frontier_alt#30805, #frontier_to_sparse#30820, #frontier_use_dense#30810, #unvisited_alt#30821, #unvisited_in_dense#30824, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_faf7c35c37924bd09bfc19b34fa8203b_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32)
        v31[] := ((v0[] * v1[]) > (0.04 * (v2[] * v3[])))
        v32 .= false
        v32[] <<Finch.initwrite(false)>>= !(v31[])
        return v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v32,v31,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30
    end
end)

function kernel_faf7c35c37924bd09bfc19b34fa8203b(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v29, v30, v31, v32)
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
    glam_results = kernel_faf7c35c37924bd09bfc19b34fa8203b_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, v9, glam_s_v10, v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, glam_s_v16, v17, v18, v19, glam_s_v20, v21, v22, v23, v24, glam_s_v25, v26, glam_s_v27, v28, v29, v30, glam_s_v31, glam_s_v32)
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
# arguments: ##frontier#30781_alt#30869 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#30792_stored#30800 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30897 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30927 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30988 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30781_in_dense#30872 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#30792 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30881 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30911 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30781 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30805 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_use_dense#30810 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#30821 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30824 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#30792_stored#30800, ##G_T#30792_stored#30897, ##G_T#30792_stored#30927, ##G_T#30792_stored#30957, ##G_T#30792_stored#30988, ##frontier#30781_alt#30869, ##frontier#30781_in_dense#30872, #G_T#30792, #G_stored#30797, #G_stored#30881, #G_stored#30911, #G_stored#30941, #G_stored#30972, #frontier#30781, #frontier_alt#30805, #frontier_use_dense#30810, #unvisited_alt#30821, #unvisited_in_dense#30824, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_c8d9d37718ce4d2bb5621d791682f013_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29)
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

function kernel_c8d9d37718ce4d2bb5621d791682f013(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v29)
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
    glam_results = kernel_c8d9d37718ce4d2bb5621d791682f013_scalars(v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, glam_s_v15, v16, glam_s_v17, v18, v19, v20, v21, glam_s_v22, glam_s_v23, v24, v25, v26, v27, v28, v29)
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
# arguments: ##frontier#30781_alt#30869 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#30792_stored#30800 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30897 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30927 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30988 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30781_in_dense#30872 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#30792 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30881 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30911 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30781 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30805 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_use_dense#30810 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#30821 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30824 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#30792_stored#30800, ##G_T#30792_stored#30897, ##G_T#30792_stored#30927, ##G_T#30792_stored#30957, ##G_T#30792_stored#30988, ##frontier#30781_alt#30869, ##frontier#30781_in_dense#30872, #G_T#30792, #G_stored#30797, #G_stored#30881, #G_stored#30911, #G_stored#30941, #G_stored#30972, #frontier#30781, #frontier_alt#30805, #frontier_use_dense#30810, #unvisited_alt#30821, #unvisited_in_dense#30824, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_c8d9d37718ce4d2bb5621d791682f013

# block kernel 86
# arguments: ##frontier#30781_stored#30813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30781_stored#30814 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#30805_size#30811 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier_alt#30805_size#30812 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#30792_stored#30800 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30897 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30927 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30988 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30781_alt#30869 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30781_in_dense#30872 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#30792 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30881 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30911 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30781 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30805 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30821 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30824 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_est#30815 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_use_dense#30810 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30792_stored#30800, ##G_T#30792_stored#30897, ##G_T#30792_stored#30927, ##G_T#30792_stored#30957, ##G_T#30792_stored#30988, ##frontier#30781_alt#30869, ##frontier#30781_in_dense#30872, #G_T#30792, #G_stored#30797, #G_stored#30881, #G_stored#30911, #G_stored#30941, #G_stored#30972, #frontier#30781, #frontier_alt#30805, #frontier_use_dense#30810, #unvisited_alt#30821, #unvisited_in_dense#30824, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_26e861ff06cf4db5acb933d0c08b0d64

# block kernel 87
# arguments: #frontier#30781 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#30792_stored#30800 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30897 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30927 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30988 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30781_alt#30869 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30781_in_dense#30872 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#30792 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30881 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30911 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_alt#30821 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30824 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30805 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier_alt#30805_nnz_count#30809 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#30792_stored#30800, ##G_T#30792_stored#30897, ##G_T#30792_stored#30927, ##G_T#30792_stored#30957, ##G_T#30792_stored#30988, ##frontier#30781_alt#30869, ##frontier#30781_in_dense#30872, #G_T#30792, #G_stored#30797, #G_stored#30881, #G_stored#30911, #G_stored#30941, #G_stored#30972, #frontier#30781, #frontier_alt#30805, #unvisited_alt#30821, #unvisited_in_dense#30824, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ##frontier_alt#30805_nnz_count#30809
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
    Finch.@finch_kernel function kernel_6082a43cba7b4e7d99b576f453f7827b_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29)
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

function kernel_6082a43cba7b4e7d99b576f453f7827b(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v29)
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
    glam_results = kernel_6082a43cba7b4e7d99b576f453f7827b_scalars(v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, glam_s_v15, v16, v17, v18, v19, glam_s_v20, v21, glam_s_v22, v23, v24, v25, v26, glam_s_v27, v28, v29)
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
# arguments: ##frontier_alt#30805_stored#30816 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#30805_stored#30817 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#30805_size#30818 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier_alt#30805_size#30819 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#30792_stored#30800 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30897 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30927 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30988 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30781_alt#30869 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30781_in_dense#30872 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#30792 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30881 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30911 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30781 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30805 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30821 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30824 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_use_dense#30810 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_to_sparse#30820 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30792_stored#30800, ##G_T#30792_stored#30897, ##G_T#30792_stored#30927, ##G_T#30792_stored#30957, ##G_T#30792_stored#30988, ##frontier#30781_alt#30869, ##frontier#30781_in_dense#30872, #G_T#30792, #G_stored#30797, #G_stored#30881, #G_stored#30911, #G_stored#30941, #G_stored#30972, #frontier#30781, #frontier_alt#30805, #frontier_to_sparse#30820, #frontier_use_dense#30810, #unvisited_alt#30821, #unvisited_in_dense#30824, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_faf7c35c37924bd09bfc19b34fa8203b

# block kernel 89
# arguments: #frontier_alt#30805 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#30792_stored#30800 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30897 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30927 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30988 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30781_alt#30869 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30781_in_dense#30872 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#30792 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30881 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30911 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30781 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_use_dense#30810 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#30821 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30824 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#30792_stored#30800, ##G_T#30792_stored#30897, ##G_T#30792_stored#30927, ##G_T#30792_stored#30957, ##G_T#30792_stored#30988, ##frontier#30781_alt#30869, ##frontier#30781_in_dense#30872, #G_T#30792, #G_stored#30797, #G_stored#30881, #G_stored#30911, #G_stored#30941, #G_stored#30972, #frontier#30781, #frontier_alt#30805, #frontier_use_dense#30810, #unvisited_alt#30821, #unvisited_in_dense#30824, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_13a70c563a824ff297334774cadda450_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29)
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

function kernel_13a70c563a824ff297334774cadda450(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v29)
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
    glam_results = kernel_13a70c563a824ff297334774cadda450_scalars(v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, glam_s_v15, v16, glam_s_v17, v18, v19, v20, v21, glam_s_v22, glam_s_v23, v24, v25, v26, v27, v28, v29)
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
# arguments: #frontier#30781 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#30792_stored#30800 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30897 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30927 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30988 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30781_alt#30869 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30781_in_dense#30872 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#30792 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30881 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30911 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#30805 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_use_dense#30810 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#30821 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30824 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#30792_stored#30800, ##G_T#30792_stored#30897, ##G_T#30792_stored#30927, ##G_T#30792_stored#30957, ##G_T#30792_stored#30988, ##frontier#30781_alt#30869, ##frontier#30781_in_dense#30872, #G_T#30792, #G_stored#30797, #G_stored#30881, #G_stored#30911, #G_stored#30941, #G_stored#30972, #frontier#30781, #frontier_alt#30805, #frontier_use_dense#30810, #unvisited_alt#30821, #unvisited_in_dense#30824, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_8705935e45284f04b410a2e8301af6ab_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29)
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

function kernel_8705935e45284f04b410a2e8301af6ab(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v29)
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
    glam_results = kernel_8705935e45284f04b410a2e8301af6ab_scalars(v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, glam_s_v15, v16, glam_s_v17, v18, v19, v20, v21, glam_s_v22, glam_s_v23, v24, v25, v26, v27, v28, v29)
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
# arguments: #frontier_use_dense#30810 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#30792_stored#30800 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30897 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30927 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30988 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30781_alt#30869 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30781_in_dense#30872 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#30792 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30881 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30911 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30781 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30805 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30821 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30824 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_in_dense#30808 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30792_stored#30800, ##G_T#30792_stored#30897, ##G_T#30792_stored#30927, ##G_T#30792_stored#30957, ##G_T#30792_stored#30988, ##frontier#30781_alt#30869, ##frontier#30781_in_dense#30872, #G_T#30792, #G_stored#30797, #G_stored#30881, #G_stored#30911, #G_stored#30941, #G_stored#30972, #frontier#30781, #frontier_alt#30805, #frontier_in_dense#30808, #frontier_use_dense#30810, #unvisited_alt#30821, #unvisited_in_dense#30824, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_3646da4b876b4f51ad9af913528bea10_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28)
        v28 .= false
        v28[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v28,v0,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27
    end
end)

function kernel_3646da4b876b4f51ad9af913528bea10(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28)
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
    glam_results = kernel_3646da4b876b4f51ad9af913528bea10_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, v15, v16, glam_s_v17, v18, v19, v20, v21, glam_s_v22, v23, glam_s_v24, v25, v26, v27, glam_s_v28)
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
# arguments: #frontier_alt#30805 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#30792_stored#30800 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30897 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30927 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30988 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30781_alt#30869 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30781_in_dense#30872 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#30792 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30881 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30911 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30781 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_in_dense#30808 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#30821 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30824 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nonempty :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30792_stored#30800, ##G_T#30792_stored#30897, ##G_T#30792_stored#30927, ##G_T#30792_stored#30957, ##G_T#30792_stored#30988, ##frontier#30781_alt#30869, ##frontier#30781_in_dense#30872, #G_T#30792, #G_stored#30797, #G_stored#30881, #G_stored#30911, #G_stored#30941, #G_stored#30972, #frontier#30781, #frontier_alt#30805, #frontier_in_dense#30808, #unvisited_alt#30821, #unvisited_in_dense#30824, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_09a8eb01ba204249be2e9358fd52b35c_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30)
        v28 .= false
        for v56 = 1:v29
            for v57 = 1:v30
                v28[] |= (v0[v57,v56] > 0.0)
            end
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v0,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v28,v25,v26,v27
    end
end)

function kernel_09a8eb01ba204249be2e9358fd52b35c(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v29, v30)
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
    glam_results = kernel_09a8eb01ba204249be2e9358fd52b35c_scalars(v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, glam_s_v15, v16, glam_s_v17, v18, v19, v20, v21, glam_s_v22, v23, glam_s_v24, v25, v26, v27, glam_s_v28, v29, v30)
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
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#30792_stored#30800 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30897 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30927 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30792_stored#30988 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30781_alt#30869 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30781_in_dense#30872 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#30792 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30881 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30911 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30781 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30805 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_in_dense#30808 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#30821 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30824 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nonempty :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30792_stored#30800, ##G_T#30792_stored#30897, ##G_T#30792_stored#30927, ##G_T#30792_stored#30957, ##G_T#30792_stored#30988, ##frontier#30781_alt#30869, ##frontier#30781_in_dense#30872, #G_T#30792, #G_stored#30797, #G_stored#30881, #G_stored#30911, #G_stored#30941, #G_stored#30972, #frontier#30781, #frontier_alt#30805, #frontier_in_dense#30808, #unvisited_alt#30821, #unvisited_in_dense#30824, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_51c8c86e5c3a41d5bfd249b9f11ad7c0_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30)
        v28 .= false
        for v56 = 1:v29
            for v57 = 1:v30
                v28[] |= (v0[v57,v56] > 0.0)
            end
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v0,v24,v28,v25,v26,v27
    end
end)

function kernel_51c8c86e5c3a41d5bfd249b9f11ad7c0(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v29, v30)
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
    glam_results = kernel_51c8c86e5c3a41d5bfd249b9f11ad7c0_scalars(v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, v15, glam_s_v16, v17, glam_s_v18, v19, v20, v21, v22, glam_s_v23, glam_s_v24, v25, v26, v27, glam_s_v28, v29, v30)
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
# arguments: #unvisited_in_dense#30824 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#30781_in_dense#30872 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_alt#30868 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#30781_in_dense#30872, #unvisited_in_alt#30868, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_765fab321fe64c4eac2f6e922d0384d5_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v10 .= false
        v10[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v10,v2,v3,v4,v5,v6,v7,v8,v9
    end
end)

function kernel_765fab321fe64c4eac2f6e922d0384d5(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{false, Bool}(glam_scalar_value(v1))
    glam_s_v6 = Finch.Scalar{0, Int64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0, Int64}(glam_scalar_value(v7))
    glam_s_v10 = Finch.Scalar{false, Bool}(glam_scalar_value(v10))
    glam_results = kernel_765fab321fe64c4eac2f6e922d0384d5_scalars(glam_s_v0, glam_s_v1, v2, v3, v4, v5, glam_s_v6, glam_s_v7, v8, v9, glam_s_v10)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v10, glam_s_v10)
    return map(x -> x === glam_s_v10 ? v10 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 95
# arguments: bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #condition#30789 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #condition#30789, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_834a8d76e8384e54ab4761466ce9888d_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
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

function kernel_834a8d76e8384e54ab4761466ce9888d(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10)
    glam_s_v1 = Finch.Scalar{0, Int64}(glam_scalar_value(v1))
    glam_s_v5 = Finch.Scalar{0, Int64}(glam_scalar_value(v5))
    glam_s_v8 = Finch.Scalar{false, Bool}(glam_scalar_value(v8))
    glam_results = kernel_834a8d76e8384e54ab4761466ce9888d_scalars(v0, glam_s_v1, v2, v3, v4, glam_s_v5, v6, v7, glam_s_v8, v9, v10)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v8, glam_s_v8)
    return map(x -> x === glam_s_v8 ? v8 : x === glam_s_v5 ? v5 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 96
# arguments: #W_alt#30996 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #condition#30789 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#30999 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #W_alt#30996, #W_in_dense#30999, #condition#30789, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_a50af877aa28417faccb6056ac89d871_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v10[] := false
        return v0,v10,v1,v2,v3,v4,v5,v6,v7,v8,v9
    end
end)

function kernel_a50af877aa28417faccb6056ac89d871(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10)
    glam_s_v1 = Finch.Scalar{false, Bool}(glam_scalar_value(v1))
    glam_s_v6 = Finch.Scalar{0, Int64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0, Int64}(glam_scalar_value(v7))
    glam_s_v10 = Finch.Scalar{false, Bool}(glam_scalar_value(v10))
    glam_results = kernel_a50af877aa28417faccb6056ac89d871_scalars(v0, glam_s_v1, v2, v3, v4, v5, glam_s_v6, glam_s_v7, v8, v9, glam_s_v10)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v10, glam_s_v10)
    return map(x -> x === glam_s_v10 ? v10 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 97
# arguments: #W_alt#30996 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#30999 :: FiberTensorFType(ElementLevelFType(fv=False)), #condition#30789 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#31012 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_in_dense#31015 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #W_alt#30996, #W_in_dense#30999, #condition#30789, #upd_alt#31012, #upd_in_dense#31015, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_4138bebd55554efbb4d56f466935d430_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12[] := false
        return v0,v1,v2,v3,v12,v4,v5,v6,v7,v8,v9,v10,v11
    end
end)

function kernel_4138bebd55554efbb4d56f466935d430(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12)
    glam_s_v1 = Finch.Scalar{false, Bool}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v12 = Finch.Scalar{false, Bool}(glam_scalar_value(v12))
    glam_results = kernel_4138bebd55554efbb4d56f466935d430_scalars(v0, glam_s_v1, glam_s_v2, v3, v4, v5, v6, v7, glam_s_v8, glam_s_v9, v10, v11, glam_s_v12)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v12, glam_s_v12)
    return map(x -> x === glam_s_v12 ? v12 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 98
# arguments: d :: FiberTensorFType(ElementLevelFType(fv=0)), #H_slice#30775 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), #H_size#30776 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#30777 :: FiberTensorFType(ElementLevelFType(fv=0)), #W_alt#30996 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_alt#31012 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #init_arg#30790 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #H_size#30776, #H_size#30777, #H_slice#30775, #W_alt#30996, #upd_alt#31012, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_a01ba643377e4846af327a1e1611e61c_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v17,v18)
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

function kernel_a01ba643377e4846af327a1e1611e61c(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v17, v18)
    glam_s_v0 = Finch.Scalar{0, Int64}(glam_scalar_value(v0))
    glam_s_v3 = Finch.Scalar{0, Int64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0, Int64}(glam_scalar_value(v4))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_results = kernel_a01ba643377e4846af327a1e1611e61c_scalars(glam_s_v0, v1, v2, glam_s_v3, glam_s_v4, v5, v6, v7, v8, v9, glam_s_v10, v11, v12, glam_s_v13, v17, v18)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v13, glam_s_v13)
    return map(x -> x === glam_s_v13 ? v13 : x === glam_s_v10 ? v10 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 99
# arguments: ##H_slice#30775_stored#31004 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##H_slice#30775_stored#31005 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##W_alt#30996_size#31002 :: FiberTensorFType(ElementLevelFType(fv=0)), ##W_alt#30996_size#31003 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#30776 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#30777 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_slice#30775 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #W_alt#30996 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_alt#31012 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #W_est#31006 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #W_use_dense#31001 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #H_size#30776, #H_size#30777, #H_slice#30775, #W_alt#30996, #W_use_dense#31001, #upd_alt#31012, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_2c0ce475cda4454bbf2792d109cbe941_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v17[] := min((v0[] * v1[]),(v2[] * v3[]))
        v18[] := (v17[] > (0.04 * (v2[] * v3[])))
        return v4,v5,v6,v7,v18,v8,v9,v10,v11,v12,v13,v14,v15,v16
    end
end)

function kernel_2c0ce475cda4454bbf2792d109cbe941(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18)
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
    glam_results = kernel_2c0ce475cda4454bbf2792d109cbe941_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, v7, v8, v9, v10, v11, v12, glam_s_v13, glam_s_v14, v15, v16, glam_s_v17, glam_s_v18)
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
# arguments: #H_slice#30775 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #H_size#30776 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#30777 :: FiberTensorFType(ElementLevelFType(fv=0)), #upd_alt#31012 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #W_alt#30996 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##W_alt#30996_nnz_count#31000 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #H_size#30776, #H_size#30777, #W_alt#30996, #upd_alt#31012, G, H, W, bc_update, d, nS0, paths, upd, ##W_alt#30996_nnz_count#31000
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
    Finch.@finch_kernel function kernel_0b7d17c0ed634b43b9868bef85716904_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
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

function kernel_0b7d17c0ed634b43b9868bef85716904(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15)
    glam_s_v3 = Finch.Scalar{0, Int64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0, Int64}(glam_scalar_value(v4))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_results = kernel_0b7d17c0ed634b43b9868bef85716904_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, v5, v6, v7, v8, glam_s_v9, glam_s_v10, v11, v12, glam_s_v13, v14, v15)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v13, glam_s_v13)
    return map(x -> x === glam_s_v13 ? v13 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 101
# arguments: ##W_alt#30996_stored#31007 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##W_alt#30996_stored#31008 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##W_alt#30996_size#31009 :: FiberTensorFType(ElementLevelFType(fv=0)), ##W_alt#30996_size#31010 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#30776 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#30777 :: FiberTensorFType(ElementLevelFType(fv=0)), #W_alt#30996 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_alt#31012 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #W_use_dense#31001 :: FiberTensorFType(ElementLevelFType(fv=False)), #W_to_sparse#31011 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #H_size#30776, #H_size#30777, #W_alt#30996, #W_to_sparse#31011, #W_use_dense#31001, #upd_alt#31012, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_b082b77a24d24678b8540818bade2926_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v16[] := ((v0[] * v1[]) > (0.04 * (v2[] * v3[])))
        v17 .= false
        v17[] <<Finch.initwrite(false)>>= !(v16[])
        return v4,v5,v6,v17,v16,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

function kernel_b082b77a24d24678b8540818bade2926(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17)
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
    glam_results = kernel_b082b77a24d24678b8540818bade2926_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, v7, v8, v9, v10, v11, glam_s_v12, glam_s_v13, v14, v15, glam_s_v16, glam_s_v17)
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
# arguments: #W_alt#30996 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #H_size#30776 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#30777 :: FiberTensorFType(ElementLevelFType(fv=0)), #W_use_dense#31001 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#31012 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: #H_size#30776, #H_size#30777, #W_alt#30996, #W_use_dense#31001, #upd_alt#31012, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_f06f5a1d67514162938c4bd13aa33435_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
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

function kernel_f06f5a1d67514162938c4bd13aa33435(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14)
    glam_s_v1 = Finch.Scalar{0, Int64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_results = kernel_f06f5a1d67514162938c4bd13aa33435_scalars(v0, glam_s_v1, glam_s_v2, glam_s_v3, v4, v5, v6, v7, glam_s_v8, glam_s_v9, v10, v11, v12, v13, v14)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    return map(x -> x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 103
# arguments: #H_slice#30775 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #H_size#30776 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#30777 :: FiberTensorFType(ElementLevelFType(fv=0)), #W_alt#30996 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_use_dense#31001 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#31012 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: #H_size#30776, #H_size#30777, #W_alt#30996, #W_use_dense#31001, #upd_alt#31012, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_35f7e026056444cc92ac096a085681d4_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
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

function kernel_35f7e026056444cc92ac096a085681d4(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15)
    glam_s_v3 = Finch.Scalar{0, Int64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0, Int64}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_results = kernel_35f7e026056444cc92ac096a085681d4_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, v5, glam_s_v6, v7, v8, v9, glam_s_v10, glam_s_v11, v12, v13, v14, v15)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    return map(x -> x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v6 ? v6 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 104
# arguments: #W_use_dense#31001 :: FiberTensorFType(ElementLevelFType(fv=False)), #H_size#30776 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#30777 :: FiberTensorFType(ElementLevelFType(fv=0)), #W_alt#30996 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_alt#31012 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#30999 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #H_size#30776, #H_size#30777, #W_alt#30996, #W_in_dense#30999, #W_use_dense#31001, #upd_alt#31012, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_7576221f74d048a195cb62a92685fd6f_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v13,v0,v4,v5,v6,v7,v8,v9,v10,v11,v12
    end
end)

function kernel_7576221f74d048a195cb62a92685fd6f(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0, Int64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v13 = Finch.Scalar{false, Bool}(glam_scalar_value(v13))
    glam_results = kernel_7576221f74d048a195cb62a92685fd6f_scalars(glam_s_v0, glam_s_v1, glam_s_v2, v3, v4, v5, v6, v7, v8, glam_s_v9, glam_s_v10, v11, v12, glam_s_v13)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v13, glam_s_v13)
    return map(x -> x === glam_s_v13 ? v13 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 105
# arguments: d :: FiberTensorFType(ElementLevelFType(fv=0)), #H_slice#30778 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), #W_alt#30996 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#30999 :: FiberTensorFType(ElementLevelFType(fv=False)), #W_use_dense#31001 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#31012 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #init_arg#30791 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #H_slice#30778, #W_alt#30996, #W_in_dense#30999, #W_use_dense#31001, #upd_alt#31012, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_96d13584ffcd4afcb1d8a9e4e5089c0d_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v17,v18)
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

function kernel_96d13584ffcd4afcb1d8a9e4e5089c0d(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v17, v18)
    glam_s_v0 = Finch.Scalar{0, Int64}(glam_scalar_value(v0))
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_results = kernel_96d13584ffcd4afcb1d8a9e4e5089c0d_scalars(glam_s_v0, v1, v2, v3, glam_s_v4, glam_s_v5, v6, v7, v8, v9, glam_s_v10, v11, v12, glam_s_v13, v17, v18)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v13, glam_s_v13)
    return map(x -> x === glam_s_v13 ? v13 : x === glam_s_v10 ? v10 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 106
# arguments: ##H_slice#30778_stored#31020 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##H_slice#30778_stored#31021 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##upd_alt#31012_size#31018 :: FiberTensorFType(ElementLevelFType(fv=0)), ##upd_alt#31012_size#31019 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_slice#30778 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #W_alt#30996 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#30999 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#31012 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_est#31022 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #upd_use_dense#31017 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #H_slice#30778, #W_alt#30996, #W_in_dense#30999, #upd_alt#31012, #upd_use_dense#31017, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_796e1cffdf85431596e596f21b5d9127_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v16[] := min((v0[] * v1[]),(v2[] * v3[]))
        v17[] := (v16[] > (0.04 * (v2[] * v3[])))
        return v4,v5,v6,v7,v17,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

function kernel_796e1cffdf85431596e596f21b5d9127(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0, Int64}(glam_scalar_value(v3))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_s_v16 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v16))
    glam_s_v17 = Finch.Scalar{false, Bool}(glam_scalar_value(v17))
    glam_results = kernel_796e1cffdf85431596e596f21b5d9127_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, v4, v5, glam_s_v6, v7, v8, v9, v10, v11, glam_s_v12, glam_s_v13, v14, v15, glam_s_v16, glam_s_v17)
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
# arguments: #H_slice#30778 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #W_alt#30996 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#30999 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_alt#31012 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##upd_alt#31012_nnz_count#31016 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #W_alt#30996, #W_in_dense#30999, #upd_alt#31012, G, H, W, bc_update, d, nS0, paths, upd, ##upd_alt#31012_nnz_count#31016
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
    Finch.@finch_kernel function kernel_b2360295770a475b8657356086da7b56_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v16)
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

function kernel_b2360295770a475b8657356086da7b56(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v16)
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v7 = Finch.Scalar{0, Int64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_results = kernel_b2360295770a475b8657356086da7b56_scalars(v0, v1, v2, glam_s_v3, v4, v5, v6, glam_s_v7, glam_s_v8, v9, v10, v11, glam_s_v12, v13, v14, v16)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v12, glam_s_v12)
    return map(x -> x === glam_s_v12 ? v12 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 108
# arguments: ##upd_alt#31012_stored#31023 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##upd_alt#31012_stored#31024 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##upd_alt#31012_size#31025 :: FiberTensorFType(ElementLevelFType(fv=0)), ##upd_alt#31012_size#31026 :: FiberTensorFType(ElementLevelFType(fv=0)), #W_alt#30996 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#30999 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#31012 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_use_dense#31017 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_to_sparse#31027 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #W_alt#30996, #W_in_dense#30999, #upd_alt#31012, #upd_to_sparse#31027, #upd_use_dense#31017, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_db87d65aa00a4848b9ae9e76eb03cf97_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v15[] := ((v0[] * v1[]) > (0.04 * (v2[] * v3[])))
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= !(v15[])
        return v4,v5,v6,v16,v15,v7,v8,v9,v10,v11,v12,v13,v14
    end
end)

function kernel_db87d65aa00a4848b9ae9e76eb03cf97(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0, Int64}(glam_scalar_value(v3))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_s_v15 = Finch.Scalar{false, Bool}(glam_scalar_value(v15))
    glam_s_v16 = Finch.Scalar{false, Bool}(glam_scalar_value(v16))
    glam_results = kernel_db87d65aa00a4848b9ae9e76eb03cf97_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, v4, glam_s_v5, v6, v7, v8, v9, v10, glam_s_v11, glam_s_v12, v13, v14, glam_s_v15, glam_s_v16)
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
# arguments: #upd_alt#31012 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_alt#30996 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#30999 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_use_dense#31017 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: #W_alt#30996, #W_in_dense#30999, #upd_alt#31012, #upd_use_dense#31017, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_12ad4bdd117e472fb469aa8487ed72fb_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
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

function kernel_12ad4bdd117e472fb469aa8487ed72fb(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_results = kernel_12ad4bdd117e472fb469aa8487ed72fb_scalars(v0, v1, glam_s_v2, glam_s_v3, v4, v5, v6, v7, glam_s_v8, glam_s_v9, v10, v11, v12, v13)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    return map(x -> x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 110
# arguments: #H_slice#30778 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #W_alt#30996 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#30999 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#31012 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_use_dense#31017 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: #W_alt#30996, #W_in_dense#30999, #upd_alt#31012, #upd_use_dense#31017, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_fa9550783f8345939667c5660ff1f7e9_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v16)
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

function kernel_fa9550783f8345939667c5660ff1f7e9(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v16)
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_results = kernel_fa9550783f8345939667c5660ff1f7e9_scalars(v0, v1, v2, glam_s_v3, v4, glam_s_v5, v6, v7, v8, glam_s_v9, glam_s_v10, v11, v12, v13, v14, v16)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    return map(x -> x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v5 ? v5 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 111
# arguments: #upd_use_dense#31017 :: FiberTensorFType(ElementLevelFType(fv=False)), #W_alt#30996 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#30999 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#31012 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_in_dense#31015 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #W_alt#30996, #W_in_dense#30999, #upd_alt#31012, #upd_in_dense#31015, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_3941044887a949a58d3979ca07d2ba1e_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v12,v4,v5,v6,v7,v8,v9,v10,v11
    end
end)

function kernel_3941044887a949a58d3979ca07d2ba1e(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v12 = Finch.Scalar{false, Bool}(glam_scalar_value(v12))
    glam_results = kernel_3941044887a949a58d3979ca07d2ba1e_scalars(glam_s_v0, v1, glam_s_v2, v3, v4, v5, v6, v7, glam_s_v8, glam_s_v9, v10, v11, glam_s_v12)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v12, glam_s_v12)
    return map(x -> x === glam_s_v12 ? v12 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v2 ? v2 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 112
# arguments: ##H_slice#30778_stored#31031 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##H_slice#30778_stored#31032 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##upd_alt#31012_size#31029 :: FiberTensorFType(ElementLevelFType(fv=0)), ##upd_alt#31012_size#31030 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_slice#30778 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #W_alt#30996 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#30999 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#31012 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_est#31033 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #upd_use_dense#31028 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #H_slice#30778, #W_alt#30996, #W_in_dense#30999, #upd_alt#31012, #upd_use_dense#31028, G, H, W, bc_update, d, nS0, paths, upd
# reuses kernel_796e1cffdf85431596e596f21b5d9127

# block kernel 113
# arguments: #H_slice#30778 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #W_alt#30996 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#30999 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_alt#31012 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##upd_alt#31012_nnz_count#31016 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #W_alt#30996, #W_in_dense#30999, #upd_alt#31012, G, H, W, bc_update, d, nS0, paths, upd, ##upd_alt#31012_nnz_count#31016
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
    Finch.@finch_kernel function kernel_c28b2046e7de4186b8d71ad29f15b31f_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v16)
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

function kernel_c28b2046e7de4186b8d71ad29f15b31f(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v16)
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v7 = Finch.Scalar{0, Int64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_results = kernel_c28b2046e7de4186b8d71ad29f15b31f_scalars(v0, v1, v2, v3, glam_s_v4, v5, v6, glam_s_v7, glam_s_v8, v9, v10, v11, glam_s_v12, v13, v14, v16)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v12, glam_s_v12)
    return map(x -> x === glam_s_v12 ? v12 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 114
# arguments: ##upd_alt#31012_stored#31034 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##upd_alt#31012_stored#31035 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##upd_alt#31012_size#31036 :: FiberTensorFType(ElementLevelFType(fv=0)), ##upd_alt#31012_size#31037 :: FiberTensorFType(ElementLevelFType(fv=0)), #W_alt#30996 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#30999 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#31012 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_use_dense#31028 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_to_sparse#31038 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #W_alt#30996, #W_in_dense#30999, #upd_alt#31012, #upd_to_sparse#31038, #upd_use_dense#31028, G, H, W, bc_update, d, nS0, paths, upd
# reuses kernel_db87d65aa00a4848b9ae9e76eb03cf97

# block kernel 115
# arguments: #upd_alt#31012 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_alt#30996 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#30999 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_use_dense#31028 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: #W_alt#30996, #W_in_dense#30999, #upd_alt#31012, #upd_use_dense#31028, G, H, W, bc_update, d, nS0, paths, upd
# reuses kernel_12ad4bdd117e472fb469aa8487ed72fb

# block kernel 116
# arguments: #H_slice#30778 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #W_alt#30996 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#30999 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#31012 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_use_dense#31028 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: #W_alt#30996, #W_in_dense#30999, #upd_alt#31012, #upd_use_dense#31028, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_42f471049b22426ebc93d862dcc9f486_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v16)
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

function kernel_42f471049b22426ebc93d862dcc9f486(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v16)
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_results = kernel_42f471049b22426ebc93d862dcc9f486_scalars(v0, v1, v2, v3, glam_s_v4, v5, glam_s_v6, v7, v8, glam_s_v9, glam_s_v10, v11, v12, v13, v14, v16)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    return map(x -> x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v6 ? v6 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 117
# arguments: #upd_use_dense#31028 :: FiberTensorFType(ElementLevelFType(fv=False)), #W_alt#30996 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#30999 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#31012 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_in_dense#31015 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #W_alt#30996, #W_in_dense#30999, #upd_alt#31012, #upd_in_dense#31015, G, H, W, bc_update, d, nS0, paths, upd
# reuses kernel_3941044887a949a58d3979ca07d2ba1e

# block kernel 118
# arguments: bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_alt#31012 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_alt#30996 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#30999 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_in_dense#31015 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: #W_alt#30996, #W_in_dense#30999, #upd_alt#31012, #upd_in_dense#31015, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_2ea9bac6746e4db586b74b964316eec2_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        for v29 = 1:v12
            for v30 = 1:v13
                v0[v30,v29] += (v1[v30,v29] * v2[v30,v29])
            end
        end
        return v3,v4,v1,v5,v6,v7,v8,v0,v9,v10,v2,v11
    end
end)

function kernel_2ea9bac6746e4db586b74b964316eec2(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13)
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_results = kernel_2ea9bac6746e4db586b74b964316eec2_scalars(v0, v1, v2, v3, glam_s_v4, glam_s_v5, v6, v7, v8, glam_s_v9, glam_s_v10, v11, v12, v13)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    return map(x -> x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 119
# arguments: bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_alt#30996 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#30999 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#31012 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_in_dense#31015 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #W_alt#30996, #W_in_dense#30999, #upd_alt#31012, #upd_in_dense#31015, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_e0d089c2519f43e3bb0588892ea0af80_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        for v29 = 1:v12
            for v30 = 1:v13
                v0[v30,v29] += (v1[v30,v29] * v2[v30,v29])
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v0,v10,v11,v2,v1
    end
end)

function kernel_e0d089c2519f43e3bb0588892ea0af80(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13)
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_results = kernel_e0d089c2519f43e3bb0588892ea0af80_scalars(v0, v1, v2, v3, glam_s_v4, v5, glam_s_v6, v7, v8, v9, glam_s_v10, glam_s_v11, v12, v13)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    return map(x -> x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v6 ? v6 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 120
# arguments: d :: FiberTensorFType(ElementLevelFType(fv=0)), #W_alt#30996 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#30999 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#31012 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_in_dense#31015 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #d#30786 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#30789 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #W_alt#30996, #W_in_dense#30999, #condition#30789, #upd_alt#31012, #upd_in_dense#31015, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_33fd7230c375464e8efd22318692965b_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v12[] := (v0[] - 1)
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= (v12[] > 2)
        return v1,v2,v13,v3,v4,v5,v6,v7,v8,v12,v9,v10,v11
    end
end)

function kernel_33fd7230c375464e8efd22318692965b(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13)
    glam_s_v0 = Finch.Scalar{0, Int64}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{false, Bool}(glam_scalar_value(v13))
    glam_results = kernel_33fd7230c375464e8efd22318692965b_scalars(glam_s_v0, v1, glam_s_v2, v3, glam_s_v4, v5, v6, v7, v8, glam_s_v9, v10, v11, glam_s_v12, glam_s_v13)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    return map(x -> x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v9 ? v9 : x === glam_s_v4 ? v4 : x === glam_s_v2 ? v2 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 121
# arguments: bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), centrality :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #centrality#30784 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0)))
# produces: centrality
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v1 = Finch.Scalar{0, Int64}(0)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v4 = 1
        v5 = 1
    Finch.@finch_kernel function kernel_e7efeb350a0c4100b627d6fddd9f90da_scalars(v0,v1,v2,v3,v4,v5)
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

function kernel_e7efeb350a0c4100b627d6fddd9f90da(v0, v1, v2, v3, v4, v5)
    glam_s_v1 = Finch.Scalar{0, Int64}(glam_scalar_value(v1))
    glam_results = kernel_e7efeb350a0c4100b627d6fddd9f90da_scalars(v0, glam_s_v1, v2, v3, v4, v5)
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
    local nS0, nG0, paths, H, unvisited, _unvisited_nnz_count_30825, bc_update, W, upd, frontier, d, nonempty, _init_arg_30782, _init_arg_30783, _frontier_30781, _G_T_30792, _G_stored_30797, __G_T_30792_stored_30800, _init_arg_30806, _init_arg_30807, _frontier_alt_30805, __frontier_alt_30805_nnz_count_30809, _frontier_in_dense_30808, _init_arg_30822, _init_arg_30823, _unvisited_alt_30821, _unvisited_in_dense_30824, _init_arg_30870, _init_arg_30871, __frontier_30781_alt_30869, ___frontier_30781_alt_30869_nnz_count_30873, __frontier_30781_in_dense_30872, _G_stored_30881, __G_T_30792_stored_30897, _G_stored_30911, __G_T_30792_stored_30927, _G_stored_30941, __G_T_30792_stored_30957, _G_stored_30972, __G_T_30792_stored_30988, _init_arg_30788, _unvisited_size_30827, _unvisited_size_30828, _unvisited_stored_30829, _unvisited_stored_30830, _unvisited_est_30831, _unvisited_use_dense_30826, _unvisited_nnz_delta_31698, _unvisited_stored_30832, _unvisited_stored_30833, _unvisited_size_30834, _unvisited_size_30835, _unvisited_to_sparse_30836, _unvisited_size_30837, _unvisited_size_30838, __unvisited_alt_30821_stored_30839, __unvisited_alt_30821_stored_30840, _unvisited_est_30841, _unvisited_stored_30842, _unvisited_stored_30843, _unvisited_size_30844, _unvisited_size_30845, _unvisited_to_sparse_30846, _frontier_stored_30793, _unvisited_stored_30794, _frontier_stored_30795, _G_size_30796, _unvisited_stored_30798, __G_T_30792_size_30799, _frontier_size_30801, _push_pull_cost_30802, _push_pull_cost_30803, _push_pull_condition_30804, ___frontier_30781_alt_30869_size_30875, ___frontier_30781_alt_30869_size_30876, __frontier_alt_30805_size_30877, _unvisited_stored_30878, __frontier_alt_30805_size_30879, _G_size_30880, _unvisited_stored_30882, __frontier_30781_est_30883, __frontier_30781_use_dense_30874, ___frontier_30781_alt_30869_stored_30884, ___frontier_30781_alt_30869_stored_30885, ___frontier_30781_alt_30869_size_30886, ___frontier_30781_alt_30869_size_30887, __frontier_30781_to_sparse_30888, ___frontier_30781_alt_30869_size_30890, ___frontier_30781_alt_30869_size_30891, __frontier_alt_30805_size_30892, _unvisited_stored_30893, __G_T_30792_size_30894, _unvisited_stored_30895, __frontier_alt_30805_size_30896, __frontier_30781_est_30898, __frontier_30781_use_dense_30889, _short_circuit_33176, ___frontier_30781_alt_30869_stored_30899, ___frontier_30781_alt_30869_stored_30900, ___frontier_30781_alt_30869_size_30901, ___frontier_30781_alt_30869_size_30902, __frontier_30781_to_sparse_30903, _short_circuit_33263, ___frontier_30781_alt_30869_size_30905, ___frontier_30781_alt_30869_size_30906, __frontier_alt_30805_size_30907, __unvisited_alt_30821_size_30908, __frontier_alt_30805_size_30909, _G_size_30910, __unvisited_alt_30821_stored_30912, __frontier_30781_est_30913, __frontier_30781_use_dense_30904, ___frontier_30781_alt_30869_stored_30914, ___frontier_30781_alt_30869_stored_30915, ___frontier_30781_alt_30869_size_30916, ___frontier_30781_alt_30869_size_30917, __frontier_30781_to_sparse_30918, ___frontier_30781_alt_30869_size_30920, ___frontier_30781_alt_30869_size_30921, __frontier_alt_30805_size_30922, __unvisited_alt_30821_size_30923, __G_T_30792_size_30924, __unvisited_alt_30821_stored_30925, __frontier_alt_30805_size_30926, __frontier_30781_est_30928, __frontier_30781_use_dense_30919, _short_circuit_34327, ___frontier_30781_alt_30869_stored_30929, ___frontier_30781_alt_30869_stored_30930, ___frontier_30781_alt_30869_size_30931, ___frontier_30781_alt_30869_size_30932, __frontier_30781_to_sparse_30933, _short_circuit_34414, _unvisited_size_30848, _unvisited_size_30849, _unvisited_stored_30850, _unvisited_stored_30851, _unvisited_est_30852, _unvisited_use_dense_30847, _unvisited_nnz_delta_34928, _unvisited_stored_30853, _unvisited_stored_30854, _unvisited_size_30855, _unvisited_size_30856, _unvisited_to_sparse_30857, _unvisited_size_30858, _unvisited_size_30859, __unvisited_alt_30821_stored_30860, __unvisited_alt_30821_stored_30861, _unvisited_est_30862, _unvisited_stored_30863, _unvisited_stored_30864, _unvisited_size_30865, _unvisited_size_30866, _unvisited_to_sparse_30867, ___frontier_30781_alt_30869_size_30935, ___frontier_30781_alt_30869_size_30936, _frontier_stored_30937, _unvisited_stored_30938, _frontier_stored_30939, _G_size_30940, _unvisited_stored_30942, __frontier_30781_est_30943, __frontier_30781_use_dense_30934, ___frontier_30781_alt_30869_stored_30944, ___frontier_30781_alt_30869_stored_30945, ___frontier_30781_alt_30869_size_30946, ___frontier_30781_alt_30869_size_30947, __frontier_30781_to_sparse_30948, ___frontier_30781_alt_30869_size_30950, ___frontier_30781_alt_30869_size_30951, _frontier_stored_30952, _unvisited_stored_30953, __G_T_30792_size_30954, _unvisited_stored_30955, _frontier_stored_30956, _frontier_size_30958, __frontier_30781_est_30959, __frontier_30781_use_dense_30949, _short_circuit_36408, ___frontier_30781_alt_30869_stored_30960, ___frontier_30781_alt_30869_stored_30961, ___frontier_30781_alt_30869_size_30962, ___frontier_30781_alt_30869_size_30963, __frontier_30781_to_sparse_30964, _short_circuit_36495, ___frontier_30781_alt_30869_size_30966, ___frontier_30781_alt_30869_size_30967, _frontier_stored_30968, __unvisited_alt_30821_size_30969, _frontier_stored_30970, _G_size_30971, __unvisited_alt_30821_stored_30973, __frontier_30781_est_30974, __frontier_30781_use_dense_30965, ___frontier_30781_alt_30869_stored_30975, ___frontier_30781_alt_30869_stored_30976, ___frontier_30781_alt_30869_size_30977, ___frontier_30781_alt_30869_size_30978, __frontier_30781_to_sparse_30979, ___frontier_30781_alt_30869_size_30981, ___frontier_30781_alt_30869_size_30982, _frontier_stored_30983, __unvisited_alt_30821_size_30984, __G_T_30792_size_30985, __unvisited_alt_30821_stored_30986, _frontier_stored_30987, _frontier_size_30989, __frontier_30781_est_30990, __frontier_30781_use_dense_30980, _short_circuit_37561, ___frontier_30781_alt_30869_stored_30991, ___frontier_30781_alt_30869_stored_30992, ___frontier_30781_alt_30869_size_30993, ___frontier_30781_alt_30869_size_30994, __frontier_30781_to_sparse_30995, _short_circuit_37648, __frontier_alt_30805_size_30811, __frontier_alt_30805_size_30812, __frontier_30781_stored_30813, __frontier_30781_stored_30814, _frontier_est_30815, _frontier_use_dense_30810, __frontier_alt_30805_stored_30816, __frontier_alt_30805_stored_30817, __frontier_alt_30805_size_30818, __frontier_alt_30805_size_30819, _frontier_to_sparse_30820, _unvisited_in_alt_30868, _condition_30789, _init_arg_30997, _init_arg_30998, _W_alt_30996, __W_alt_30996_nnz_count_31000, _W_in_dense_30999, _init_arg_31013, _init_arg_31014, _upd_alt_31012, __upd_alt_31012_nnz_count_31016, _upd_in_dense_31015, _H_size_30776, _H_size_30777, _H_slice_30775, _init_arg_30790, __W_alt_30996_size_31002, __W_alt_30996_size_31003, __H_slice_30775_stored_31004, __H_slice_30775_stored_31005, _W_est_31006, _W_use_dense_31001, __W_alt_30996_stored_31007, __W_alt_30996_stored_31008, __W_alt_30996_size_31009, __W_alt_30996_size_31010, _W_to_sparse_31011, _H_slice_30778, _init_arg_30791, __upd_alt_31012_size_31018, __upd_alt_31012_size_31019, __H_slice_30778_stored_31020, __H_slice_30778_stored_31021, _upd_est_31022, _upd_use_dense_31017, __upd_alt_31012_stored_31023, __upd_alt_31012_stored_31024, __upd_alt_31012_size_31025, __upd_alt_31012_size_31026, _upd_to_sparse_31027, __upd_alt_31012_size_31029, __upd_alt_31012_size_31030, __H_slice_30778_stored_31031, __H_slice_30778_stored_31032, _upd_est_31033, _upd_use_dense_31028, __upd_alt_31012_stored_31034, __upd_alt_31012_stored_31035, __upd_alt_31012_size_31036, __upd_alt_31012_size_31037, _upd_to_sparse_31038, _d_30786, centrality, _centrality_30784
    glam_args = (G, S, )
    nS0 = glam_size(S, 0)
    nG0 = glam_size(G, 0)
    paths = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(nS0[]) * Int(nG0[]))), Int(nG0[])), Int(nS0[])))
    H = Finch.Tensor(Finch.SparseHashLevel{Int64}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, fill(Bool(false), 0)), Int(nG0[]), Finch.PlusOneVector(zeros(Int64, 0 * Int(nS0[]) + 1)), Finch.PlusOneVector(Int64[])), Int(nS0[])), Int(nG0[]), 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(zeros(Int64, 2)), UInt8[], Int64[], Tuple{Int64,Int64,UInt8}[], Int64[], zeros(Int, 1)))
    unvisited = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(nS0[]) * Int(nG0[]))), Int(nG0[])), Int(nS0[])))
    _unvisited_nnz_count_30825 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
    _unvisited_nnz_count_30825 = glam_release!(_unvisited_nnz_count_30825, glam_args)
    bc_update = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(nS0[]) * Int(nG0[]))), Int(nG0[])), Int(nS0[])))
    W = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(nS0[]) * Int(nG0[]))), Int(nG0[]), Finch.PlusOneVector(zeros(Int64, Int(nS0[]) + 1)), zeros(Bool, Int(nS0[]) * Int(nG0[])), Finch.PlusOneVector(Int64[])), Int(nS0[])))
    upd = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(nS0[]) * Int(nG0[]))), Int(nG0[]), Finch.PlusOneVector(zeros(Int64, Int(nS0[]) + 1)), zeros(Bool, Int(nS0[]) * Int(nG0[])), Finch.PlusOneVector(Int64[])), Int(nS0[])))
    nG0 = glam_release!(nG0, glam_args)
    frontier = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(S, 0), finch_size(S, 1), ))
    d = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    nonempty = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    _unvisited_nnz_count_30825 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    (G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, _unvisited_nnz_count_30825, ) = kernel_7c2261c31c8d4ef4bc6b8656fe6ab49f(S, paths, unvisited, G, H, W, bc_update, nS0, upd, frontier, d, nonempty, _unvisited_nnz_count_30825, finch_size(S, 0), finch_size(S, 1), finch_size(unvisited, 0), finch_size(unvisited, 1))
    _init_arg_30782 = glam_size(frontier, 0)
    _init_arg_30783 = glam_size(frontier, 1)
    _frontier_30781 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(_init_arg_30782[]) * Int(_init_arg_30783[]))), Int(_init_arg_30783[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_30782[]) + 1)), zeros(Bool, Int(_init_arg_30782[]) * Int(_init_arg_30783[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_30782[])))
    _init_arg_30782 = glam_release!(_init_arg_30782, glam_args)
    _init_arg_30783 = glam_release!(_init_arg_30783, glam_args)
    _G_T_30792 = glam_transpose(G, (1, 0,))
    _G_stored_30797 = glam_dimension_size(G, 1)
    __G_T_30792_stored_30800 = glam_dimension_size(_G_T_30792, 1)
    _init_arg_30806 = glam_size(frontier, 0)
    _init_arg_30807 = glam_size(frontier, 1)
    _frontier_alt_30805 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(_init_arg_30806[]) * Int(_init_arg_30807[]))), Int(_init_arg_30807[])), Int(_init_arg_30806[])))
    _init_arg_30806 = glam_release!(_init_arg_30806, glam_args)
    _init_arg_30807 = glam_release!(_init_arg_30807, glam_args)
    __frontier_alt_30805_nnz_count_30809 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
    _frontier_in_dense_30808 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (__G_T_30792_stored_30800, _G_T_30792, _G_stored_30797, _frontier_30781, _frontier_alt_30805, _frontier_in_dense_30808, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, ) = kernel_e7ec6906baee4010a455af6393c3d6f3(__G_T_30792_stored_30800, _G_T_30792, _G_stored_30797, _frontier_30781, _frontier_alt_30805, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, _frontier_in_dense_30808)
    _init_arg_30822 = glam_size(unvisited, 0)
    _init_arg_30823 = glam_size(unvisited, 1)
    _unvisited_alt_30821 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_30822[]) * Int(_init_arg_30823[]))), Int(_init_arg_30823[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_30822[]) + 1)), zeros(Bool, Int(_init_arg_30822[]) * Int(_init_arg_30823[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_30822[])))
    _init_arg_30822 = glam_release!(_init_arg_30822, glam_args)
    _init_arg_30823 = glam_release!(_init_arg_30823, glam_args)
    _unvisited_in_dense_30824 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (__G_T_30792_stored_30800, _G_T_30792, _G_stored_30797, _frontier_30781, _frontier_alt_30805, _frontier_in_dense_30808, _unvisited_alt_30821, _unvisited_in_dense_30824, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, ) = kernel_11d682b36ba348c5a44b26c2c37c8d85(__G_T_30792_stored_30800, _G_T_30792, _G_stored_30797, _frontier_30781, _frontier_alt_30805, _frontier_in_dense_30808, _unvisited_alt_30821, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, _unvisited_in_dense_30824)
    _init_arg_30870 = glam_size(_frontier_30781, 0)
    _init_arg_30871 = glam_size(_frontier_30781, 1)
    __frontier_30781_alt_30869 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(_init_arg_30870[]) * Int(_init_arg_30871[]))), Int(_init_arg_30871[])), Int(_init_arg_30870[])))
    _init_arg_30870 = glam_release!(_init_arg_30870, glam_args)
    _init_arg_30871 = glam_release!(_init_arg_30871, glam_args)
    ___frontier_30781_alt_30869_nnz_count_30873 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
    __frontier_30781_in_dense_30872 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (__G_T_30792_stored_30800, __frontier_30781_alt_30869, __frontier_30781_in_dense_30872, _G_T_30792, _G_stored_30797, _frontier_30781, _frontier_alt_30805, _frontier_in_dense_30808, _unvisited_alt_30821, _unvisited_in_dense_30824, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, ) = kernel_4856368d33a94ce0ab9d358c281a8f11(__G_T_30792_stored_30800, __frontier_30781_alt_30869, _G_T_30792, _G_stored_30797, _frontier_30781, _frontier_alt_30805, _frontier_in_dense_30808, _unvisited_alt_30821, _unvisited_in_dense_30824, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, __frontier_30781_in_dense_30872)
    _G_stored_30881 = glam_dimension_size(G, 1)
    __G_T_30792_stored_30897 = glam_dimension_size(_G_T_30792, 1)
    _G_stored_30911 = glam_dimension_size(G, 1)
    __G_T_30792_stored_30927 = glam_dimension_size(_G_T_30792, 1)
    _G_stored_30941 = glam_dimension_size(G, 1)
    __G_T_30792_stored_30957 = glam_dimension_size(_G_T_30792, 1)
    _G_stored_30972 = glam_dimension_size(G, 1)
    __G_T_30792_stored_30988 = glam_dimension_size(_G_T_30792, 1)
    while nonempty[]
        nonempty = glam_release!(nonempty, glam_args)
        (__G_T_30792_stored_30800, __G_T_30792_stored_30897, __G_T_30792_stored_30927, __G_T_30792_stored_30957, __G_T_30792_stored_30988, __frontier_30781_alt_30869, _G_T_30792, _G_stored_30797, _G_stored_30881, _G_stored_30911, _G_stored_30941, _G_stored_30972, _frontier_30781, _frontier_alt_30805, _frontier_in_dense_30808, _unvisited_alt_30821, _unvisited_in_dense_30824, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_30ca5c23ed3d4f48ba3a08d5d63bf05a(d, __G_T_30792_stored_30800, __G_T_30792_stored_30897, __G_T_30792_stored_30927, __G_T_30792_stored_30957, __G_T_30792_stored_30988, __frontier_30781_alt_30869, _G_T_30792, _G_stored_30797, _G_stored_30881, _G_stored_30911, _G_stored_30941, _G_stored_30972, _frontier_30781, _frontier_alt_30805, _frontier_in_dense_30808, _unvisited_alt_30821, _unvisited_in_dense_30824, G, H, W, bc_update, frontier, nS0, paths, unvisited, upd)
        __frontier_30781_in_dense_30872 = glam_release!(__frontier_30781_in_dense_30872, glam_args)
        if _frontier_in_dense_30808[]
            _frontier_in_dense_30808 = glam_release!(_frontier_in_dense_30808, glam_args)
            _init_arg_30788 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (__G_T_30792_stored_30800, __G_T_30792_stored_30897, __G_T_30792_stored_30927, __G_T_30792_stored_30957, __G_T_30792_stored_30988, __frontier_30781_alt_30869, _G_T_30792, _G_stored_30797, _G_stored_30881, _G_stored_30911, _G_stored_30941, _G_stored_30972, _frontier_30781, _frontier_alt_30805, _unvisited_alt_30821, _unvisited_in_dense_30824, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_a3859e794e5d4b9c9d782fd626773dbf(paths, _frontier_alt_30805, d, H, __G_T_30792_stored_30800, __G_T_30792_stored_30897, __G_T_30792_stored_30927, __G_T_30792_stored_30957, __G_T_30792_stored_30988, __frontier_30781_alt_30869, _G_T_30792, _G_stored_30797, _G_stored_30881, _G_stored_30911, _G_stored_30941, _G_stored_30972, _frontier_30781, _unvisited_alt_30821, _unvisited_in_dense_30824, G, W, bc_update, frontier, nS0, unvisited, upd, _init_arg_30788, finch_size(paths, 0), finch_size(paths, 1))
            _init_arg_30788 = glam_release!(_init_arg_30788, glam_args)
            if _unvisited_in_dense_30824[]
                _unvisited_in_dense_30824 = glam_release!(_unvisited_in_dense_30824, glam_args)
                _unvisited_size_30827 = glam_size(unvisited, 0)
                _unvisited_size_30828 = glam_size(unvisited, 1)
                _unvisited_stored_30829 = glam_nnz(unvisited, _unvisited_nnz_count_30825, 0)
                _unvisited_stored_30830 = glam_nnz(unvisited, _unvisited_nnz_count_30825, 1)
                _unvisited_est_30831 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _unvisited_use_dense_30826 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_30792_stored_30800, __G_T_30792_stored_30897, __G_T_30792_stored_30927, __G_T_30792_stored_30957, __G_T_30792_stored_30988, __frontier_30781_alt_30869, _G_T_30792, _G_stored_30797, _G_stored_30881, _G_stored_30911, _G_stored_30941, _G_stored_30972, _frontier_30781, _frontier_alt_30805, _unvisited_alt_30821, _unvisited_use_dense_30826, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_4f2c166e78584087a94b49a91cb2685e(_unvisited_stored_30829, _unvisited_stored_30830, _unvisited_size_30827, _unvisited_size_30828, __G_T_30792_stored_30800, __G_T_30792_stored_30897, __G_T_30792_stored_30927, __G_T_30792_stored_30957, __G_T_30792_stored_30988, __frontier_30781_alt_30869, _G_T_30792, _G_stored_30797, _G_stored_30881, _G_stored_30911, _G_stored_30941, _G_stored_30972, _frontier_30781, _frontier_alt_30805, _unvisited_alt_30821, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_est_30831, _unvisited_use_dense_30826)
                _unvisited_est_30831 = glam_release!(_unvisited_est_30831, glam_args)
                _unvisited_size_30827 = glam_release!(_unvisited_size_30827, glam_args)
                _unvisited_size_30828 = glam_release!(_unvisited_size_30828, glam_args)
                _unvisited_stored_30829 = glam_release!(_unvisited_stored_30829, glam_args)
                _unvisited_stored_30830 = glam_release!(_unvisited_stored_30830, glam_args)
                if _unvisited_use_dense_30826[]
                    _unvisited_nnz_delta_31698 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_30792_stored_30800, __G_T_30792_stored_30897, __G_T_30792_stored_30927, __G_T_30792_stored_30957, __G_T_30792_stored_30988, __frontier_30781_alt_30869, _G_T_30792, _G_stored_30797, _G_stored_30881, _G_stored_30911, _G_stored_30941, _G_stored_30972, _frontier_30781, _frontier_alt_30805, _unvisited_alt_30821, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_nnz_count_30825, ) = kernel_bd991f4c19414684a763cd6a7db2fa04(unvisited, _frontier_alt_30805, __G_T_30792_stored_30800, __G_T_30792_stored_30897, __G_T_30792_stored_30927, __G_T_30792_stored_30957, __G_T_30792_stored_30988, __frontier_30781_alt_30869, _G_T_30792, _G_stored_30797, _G_stored_30881, _G_stored_30911, _G_stored_30941, _G_stored_30972, _frontier_30781, _unvisited_alt_30821, G, H, W, bc_update, d, frontier, nS0, paths, upd, _unvisited_nnz_count_30825, _unvisited_nnz_delta_31698, finch_size(unvisited, 0), finch_size(unvisited, 1))
                    _unvisited_nnz_delta_31698 = glam_release!(_unvisited_nnz_delta_31698, glam_args)
                    _unvisited_use_dense_30826 = glam_release!(_unvisited_use_dense_30826, glam_args)
                    _unvisited_stored_30832 = glam_nnz(unvisited, _unvisited_nnz_count_30825, 0)
                    _unvisited_stored_30833 = glam_nnz(unvisited, _unvisited_nnz_count_30825, 1)
                    _unvisited_size_30834 = glam_size(unvisited, 0)
                    _unvisited_size_30835 = glam_size(unvisited, 1)
                    _unvisited_use_dense_30826 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _unvisited_to_sparse_30836 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_30792_stored_30800, __G_T_30792_stored_30897, __G_T_30792_stored_30927, __G_T_30792_stored_30957, __G_T_30792_stored_30988, __frontier_30781_alt_30869, _G_T_30792, _G_stored_30797, _G_stored_30881, _G_stored_30911, _G_stored_30941, _G_stored_30972, _frontier_30781, _frontier_alt_30805, _unvisited_alt_30821, _unvisited_to_sparse_30836, _unvisited_use_dense_30826, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_3663cc69f0c94f47aa80a5ef5f4eb394(_unvisited_stored_30832, _unvisited_stored_30833, _unvisited_size_30834, _unvisited_size_30835, __G_T_30792_stored_30800, __G_T_30792_stored_30897, __G_T_30792_stored_30927, __G_T_30792_stored_30957, __G_T_30792_stored_30988, __frontier_30781_alt_30869, _G_T_30792, _G_stored_30797, _G_stored_30881, _G_stored_30911, _G_stored_30941, _G_stored_30972, _frontier_30781, _frontier_alt_30805, _unvisited_alt_30821, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_use_dense_30826, _unvisited_to_sparse_30836)
                    _unvisited_size_30834 = glam_release!(_unvisited_size_30834, glam_args)
                    _unvisited_size_30835 = glam_release!(_unvisited_size_30835, glam_args)
                    _unvisited_stored_30832 = glam_release!(_unvisited_stored_30832, glam_args)
                    _unvisited_stored_30833 = glam_release!(_unvisited_stored_30833, glam_args)
                    if _unvisited_to_sparse_30836[]
                        _unvisited_to_sparse_30836 = glam_release!(_unvisited_to_sparse_30836, glam_args)
                        _unvisited_alt_30821 = glam_release!(_unvisited_alt_30821, glam_args)
                        _unvisited_alt_30821 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(unvisited, 0), finch_size(unvisited, 1), ))
                        (__G_T_30792_stored_30800, __G_T_30792_stored_30897, __G_T_30792_stored_30927, __G_T_30792_stored_30957, __G_T_30792_stored_30988, __frontier_30781_alt_30869, _G_T_30792, _G_stored_30797, _G_stored_30881, _G_stored_30911, _G_stored_30941, _G_stored_30972, _frontier_30781, _frontier_alt_30805, _unvisited_alt_30821, _unvisited_use_dense_30826, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_f5e6fa46804f4cc3999caa3a00a17730(unvisited, __G_T_30792_stored_30800, __G_T_30792_stored_30897, __G_T_30792_stored_30927, __G_T_30792_stored_30957, __G_T_30792_stored_30988, __frontier_30781_alt_30869, _G_T_30792, _G_stored_30797, _G_stored_30881, _G_stored_30911, _G_stored_30941, _G_stored_30972, _frontier_30781, _frontier_alt_30805, _unvisited_use_dense_30826, G, H, W, bc_update, d, frontier, nS0, paths, upd, _unvisited_alt_30821, finch_size(unvisited, 0), finch_size(unvisited, 1))
                    else
                        _unvisited_to_sparse_30836 = glam_release!(_unvisited_to_sparse_30836, glam_args)
                    end
                else
                    _unvisited_alt_30821 = glam_release!(_unvisited_alt_30821, glam_args)
                    _unvisited_alt_30821 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(unvisited, 0), finch_size(unvisited, 1), ))
                    (__G_T_30792_stored_30800, __G_T_30792_stored_30897, __G_T_30792_stored_30927, __G_T_30792_stored_30957, __G_T_30792_stored_30988, __frontier_30781_alt_30869, _G_T_30792, _G_stored_30797, _G_stored_30881, _G_stored_30911, _G_stored_30941, _G_stored_30972, _frontier_30781, _frontier_alt_30805, _unvisited_alt_30821, _unvisited_use_dense_30826, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_87aed56188ae4299b248746e09bd2f29(unvisited, _frontier_alt_30805, __G_T_30792_stored_30800, __G_T_30792_stored_30897, __G_T_30792_stored_30927, __G_T_30792_stored_30957, __G_T_30792_stored_30988, __frontier_30781_alt_30869, _G_T_30792, _G_stored_30797, _G_stored_30881, _G_stored_30911, _G_stored_30941, _G_stored_30972, _frontier_30781, _unvisited_use_dense_30826, G, H, W, bc_update, d, frontier, nS0, paths, upd, _unvisited_alt_30821, finch_size(unvisited, 0), finch_size(unvisited, 1))
                end
            else
                _unvisited_in_dense_30824 = glam_release!(_unvisited_in_dense_30824, glam_args)
                _unvisited_size_30837 = glam_size(unvisited, 0)
                _unvisited_size_30838 = glam_size(unvisited, 1)
                __unvisited_alt_30821_stored_30839 = glam_dimension_size(_unvisited_alt_30821, 0)
                __unvisited_alt_30821_stored_30840 = glam_dimension_size(_unvisited_alt_30821, 1)
                _unvisited_est_30841 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _unvisited_use_dense_30826 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_30792_stored_30800, __G_T_30792_stored_30897, __G_T_30792_stored_30927, __G_T_30792_stored_30957, __G_T_30792_stored_30988, __frontier_30781_alt_30869, _G_T_30792, _G_stored_30797, _G_stored_30881, _G_stored_30911, _G_stored_30941, _G_stored_30972, _frontier_30781, _frontier_alt_30805, _unvisited_alt_30821, _unvisited_use_dense_30826, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_4f2c166e78584087a94b49a91cb2685e(__unvisited_alt_30821_stored_30839, __unvisited_alt_30821_stored_30840, _unvisited_size_30837, _unvisited_size_30838, __G_T_30792_stored_30800, __G_T_30792_stored_30897, __G_T_30792_stored_30927, __G_T_30792_stored_30957, __G_T_30792_stored_30988, __frontier_30781_alt_30869, _G_T_30792, _G_stored_30797, _G_stored_30881, _G_stored_30911, _G_stored_30941, _G_stored_30972, _frontier_30781, _frontier_alt_30805, _unvisited_alt_30821, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_est_30841, _unvisited_use_dense_30826)
                __unvisited_alt_30821_stored_30839 = glam_release!(__unvisited_alt_30821_stored_30839, glam_args)
                __unvisited_alt_30821_stored_30840 = glam_release!(__unvisited_alt_30821_stored_30840, glam_args)
                _unvisited_est_30841 = glam_release!(_unvisited_est_30841, glam_args)
                _unvisited_size_30837 = glam_release!(_unvisited_size_30837, glam_args)
                _unvisited_size_30838 = glam_release!(_unvisited_size_30838, glam_args)
                if _unvisited_use_dense_30826[]
                    _unvisited_nnz_count_30825 = glam_release!(_unvisited_nnz_count_30825, glam_args)
                    unvisited = glam_release!(unvisited, glam_args)
                    unvisited = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_unvisited_alt_30821, 0), finch_size(_unvisited_alt_30821, 1), ))
                    _unvisited_nnz_count_30825 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_30792_stored_30800, __G_T_30792_stored_30897, __G_T_30792_stored_30927, __G_T_30792_stored_30957, __G_T_30792_stored_30988, __frontier_30781_alt_30869, _G_T_30792, _G_stored_30797, _G_stored_30881, _G_stored_30911, _G_stored_30941, _G_stored_30972, _frontier_30781, _frontier_alt_30805, _unvisited_alt_30821, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_nnz_count_30825, ) = kernel_e2bb9c7909a14a2b9bc568062eb2778a(_unvisited_alt_30821, _frontier_alt_30805, __G_T_30792_stored_30800, __G_T_30792_stored_30897, __G_T_30792_stored_30927, __G_T_30792_stored_30957, __G_T_30792_stored_30988, __frontier_30781_alt_30869, _G_T_30792, _G_stored_30797, _G_stored_30881, _G_stored_30911, _G_stored_30941, _G_stored_30972, _frontier_30781, G, H, W, bc_update, d, frontier, nS0, paths, upd, unvisited, _unvisited_nnz_count_30825, finch_size(_unvisited_alt_30821, 0), finch_size(_unvisited_alt_30821, 1))
                    _unvisited_use_dense_30826 = glam_release!(_unvisited_use_dense_30826, glam_args)
                    _unvisited_stored_30842 = glam_nnz(unvisited, _unvisited_nnz_count_30825, 0)
                    _unvisited_stored_30843 = glam_nnz(unvisited, _unvisited_nnz_count_30825, 1)
                    _unvisited_size_30844 = glam_size(unvisited, 0)
                    _unvisited_size_30845 = glam_size(unvisited, 1)
                    _unvisited_use_dense_30826 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _unvisited_to_sparse_30846 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_30792_stored_30800, __G_T_30792_stored_30897, __G_T_30792_stored_30927, __G_T_30792_stored_30957, __G_T_30792_stored_30988, __frontier_30781_alt_30869, _G_T_30792, _G_stored_30797, _G_stored_30881, _G_stored_30911, _G_stored_30941, _G_stored_30972, _frontier_30781, _frontier_alt_30805, _unvisited_alt_30821, _unvisited_to_sparse_30846, _unvisited_use_dense_30826, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_3663cc69f0c94f47aa80a5ef5f4eb394(_unvisited_stored_30842, _unvisited_stored_30843, _unvisited_size_30844, _unvisited_size_30845, __G_T_30792_stored_30800, __G_T_30792_stored_30897, __G_T_30792_stored_30927, __G_T_30792_stored_30957, __G_T_30792_stored_30988, __frontier_30781_alt_30869, _G_T_30792, _G_stored_30797, _G_stored_30881, _G_stored_30911, _G_stored_30941, _G_stored_30972, _frontier_30781, _frontier_alt_30805, _unvisited_alt_30821, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_use_dense_30826, _unvisited_to_sparse_30846)
                    _unvisited_size_30844 = glam_release!(_unvisited_size_30844, glam_args)
                    _unvisited_size_30845 = glam_release!(_unvisited_size_30845, glam_args)
                    _unvisited_stored_30842 = glam_release!(_unvisited_stored_30842, glam_args)
                    _unvisited_stored_30843 = glam_release!(_unvisited_stored_30843, glam_args)
                    if _unvisited_to_sparse_30846[]
                        _unvisited_to_sparse_30846 = glam_release!(_unvisited_to_sparse_30846, glam_args)
                        _unvisited_alt_30821 = glam_release!(_unvisited_alt_30821, glam_args)
                        _unvisited_alt_30821 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(unvisited, 0), finch_size(unvisited, 1), ))
                        (__G_T_30792_stored_30800, __G_T_30792_stored_30897, __G_T_30792_stored_30927, __G_T_30792_stored_30957, __G_T_30792_stored_30988, __frontier_30781_alt_30869, _G_T_30792, _G_stored_30797, _G_stored_30881, _G_stored_30911, _G_stored_30941, _G_stored_30972, _frontier_30781, _frontier_alt_30805, _unvisited_alt_30821, _unvisited_use_dense_30826, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_f5e6fa46804f4cc3999caa3a00a17730(unvisited, __G_T_30792_stored_30800, __G_T_30792_stored_30897, __G_T_30792_stored_30927, __G_T_30792_stored_30957, __G_T_30792_stored_30988, __frontier_30781_alt_30869, _G_T_30792, _G_stored_30797, _G_stored_30881, _G_stored_30911, _G_stored_30941, _G_stored_30972, _frontier_30781, _frontier_alt_30805, _unvisited_use_dense_30826, G, H, W, bc_update, d, frontier, nS0, paths, upd, _unvisited_alt_30821, finch_size(unvisited, 0), finch_size(unvisited, 1))
                    else
                        _unvisited_to_sparse_30846 = glam_release!(_unvisited_to_sparse_30846, glam_args)
                    end
                else
                    (__G_T_30792_stored_30800, __G_T_30792_stored_30897, __G_T_30792_stored_30927, __G_T_30792_stored_30957, __G_T_30792_stored_30988, __frontier_30781_alt_30869, _G_T_30792, _G_stored_30797, _G_stored_30881, _G_stored_30911, _G_stored_30941, _G_stored_30972, _frontier_30781, _frontier_alt_30805, _unvisited_alt_30821, _unvisited_use_dense_30826, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_97b1d503c3174e068e1716ac9b882520(_unvisited_alt_30821, _frontier_alt_30805, __G_T_30792_stored_30800, __G_T_30792_stored_30897, __G_T_30792_stored_30927, __G_T_30792_stored_30957, __G_T_30792_stored_30988, __frontier_30781_alt_30869, _G_T_30792, _G_stored_30797, _G_stored_30881, _G_stored_30911, _G_stored_30941, _G_stored_30972, _frontier_30781, _unvisited_use_dense_30826, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, finch_size(_unvisited_alt_30821, 0), finch_size(_unvisited_alt_30821, 1))
                end
            end
            _unvisited_in_dense_30824 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__G_T_30792_stored_30800, __G_T_30792_stored_30897, __G_T_30792_stored_30927, __G_T_30792_stored_30957, __G_T_30792_stored_30988, __frontier_30781_alt_30869, _G_T_30792, _G_stored_30797, _G_stored_30881, _G_stored_30911, _G_stored_30941, _G_stored_30972, _frontier_30781, _frontier_alt_30805, _unvisited_alt_30821, _unvisited_in_dense_30824, _unvisited_use_dense_30826, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_eb0297d4ad0947389b777acff92e3dc6(_unvisited_use_dense_30826, __G_T_30792_stored_30800, __G_T_30792_stored_30897, __G_T_30792_stored_30927, __G_T_30792_stored_30957, __G_T_30792_stored_30988, __frontier_30781_alt_30869, _G_T_30792, _G_stored_30797, _G_stored_30881, _G_stored_30911, _G_stored_30941, _G_stored_30972, _frontier_30781, _frontier_alt_30805, _unvisited_alt_30821, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_in_dense_30824)
            _frontier_stored_30793 = glam_nnz(_frontier_alt_30805, __frontier_alt_30805_nnz_count_30809, 0)
            if _unvisited_use_dense_30826[]
                _unvisited_use_dense_30826 = glam_release!(_unvisited_use_dense_30826, glam_args)
                _unvisited_stored_30794 = glam_nnz(unvisited, _unvisited_nnz_count_30825, 0)
                _frontier_stored_30795 = glam_nnz(_frontier_alt_30805, __frontier_alt_30805_nnz_count_30809, 1)
                _G_size_30796 = glam_size(G, 0)
                _unvisited_stored_30798 = glam_nnz(unvisited, _unvisited_nnz_count_30825, 1)
                __G_T_30792_size_30799 = glam_size(_G_T_30792, 0)
                _frontier_size_30801 = glam_size(_frontier_alt_30805, 1)
                _push_pull_cost_30802 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _push_pull_cost_30803 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _push_pull_condition_30804 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_30792_stored_30800, __G_T_30792_stored_30897, __G_T_30792_stored_30927, __G_T_30792_stored_30957, __G_T_30792_stored_30988, __frontier_30781_alt_30869, _G_T_30792, _G_stored_30797, _G_stored_30881, _G_stored_30911, _G_stored_30941, _G_stored_30972, _frontier_30781, _frontier_alt_30805, _push_pull_condition_30804, _unvisited_alt_30821, _unvisited_in_dense_30824, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_c4dee1ff82954fadb233df6cd7761938(_frontier_stored_30793, _unvisited_stored_30794, _frontier_stored_30795, _G_size_30796, _G_stored_30797, _unvisited_stored_30798, __G_T_30792_size_30799, __G_T_30792_stored_30800, _frontier_size_30801, __G_T_30792_stored_30897, __G_T_30792_stored_30927, __G_T_30792_stored_30957, __G_T_30792_stored_30988, __frontier_30781_alt_30869, _G_T_30792, _G_stored_30881, _G_stored_30911, _G_stored_30941, _G_stored_30972, _frontier_30781, _frontier_alt_30805, _unvisited_alt_30821, _unvisited_in_dense_30824, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _push_pull_cost_30802, _push_pull_cost_30803, _push_pull_condition_30804)
                __G_T_30792_size_30799 = glam_release!(__G_T_30792_size_30799, glam_args)
                _G_size_30796 = glam_release!(_G_size_30796, glam_args)
                _frontier_size_30801 = glam_release!(_frontier_size_30801, glam_args)
                _frontier_stored_30793 = glam_release!(_frontier_stored_30793, glam_args)
                _frontier_stored_30795 = glam_release!(_frontier_stored_30795, glam_args)
                _push_pull_cost_30802 = glam_release!(_push_pull_cost_30802, glam_args)
                _push_pull_cost_30803 = glam_release!(_push_pull_cost_30803, glam_args)
                _unvisited_stored_30794 = glam_release!(_unvisited_stored_30794, glam_args)
                _unvisited_stored_30798 = glam_release!(_unvisited_stored_30798, glam_args)
                if _push_pull_condition_30804[]
                    _push_pull_condition_30804 = glam_release!(_push_pull_condition_30804, glam_args)
                    ___frontier_30781_alt_30869_size_30875 = glam_size(__frontier_30781_alt_30869, 0)
                    ___frontier_30781_alt_30869_size_30876 = glam_size(__frontier_30781_alt_30869, 1)
                    __frontier_alt_30805_size_30877 = glam_size(_frontier_alt_30805, 0)
                    _unvisited_stored_30878 = glam_nnz(unvisited, _unvisited_nnz_count_30825, 0)
                    __frontier_alt_30805_size_30879 = glam_size(_frontier_alt_30805, 1)
                    _G_size_30880 = glam_size(G, 0)
                    _unvisited_stored_30882 = glam_nnz(unvisited, _unvisited_nnz_count_30825, 1)
                    __frontier_30781_est_30883 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    __frontier_30781_use_dense_30874 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_30792_stored_30800, __G_T_30792_stored_30897, __G_T_30792_stored_30927, __G_T_30792_stored_30957, __G_T_30792_stored_30988, __frontier_30781_alt_30869, __frontier_30781_use_dense_30874, _G_T_30792, _G_stored_30797, _G_stored_30881, _G_stored_30911, _G_stored_30941, _G_stored_30972, _frontier_30781, _frontier_alt_30805, _unvisited_alt_30821, _unvisited_in_dense_30824, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_d2fa2a80594048b6baeeb81fc08a000d(__frontier_alt_30805_size_30877, _unvisited_stored_30878, __frontier_alt_30805_size_30879, _G_size_30880, _G_stored_30881, _unvisited_stored_30882, ___frontier_30781_alt_30869_size_30875, ___frontier_30781_alt_30869_size_30876, __G_T_30792_stored_30800, __G_T_30792_stored_30897, __G_T_30792_stored_30927, __G_T_30792_stored_30957, __G_T_30792_stored_30988, __frontier_30781_alt_30869, _G_T_30792, _G_stored_30797, _G_stored_30911, _G_stored_30941, _G_stored_30972, _frontier_30781, _frontier_alt_30805, _unvisited_alt_30821, _unvisited_in_dense_30824, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_30781_est_30883, __frontier_30781_use_dense_30874)
                    ___frontier_30781_alt_30869_size_30875 = glam_release!(___frontier_30781_alt_30869_size_30875, glam_args)
                    ___frontier_30781_alt_30869_size_30876 = glam_release!(___frontier_30781_alt_30869_size_30876, glam_args)
                    __frontier_30781_est_30883 = glam_release!(__frontier_30781_est_30883, glam_args)
                    __frontier_alt_30805_size_30877 = glam_release!(__frontier_alt_30805_size_30877, glam_args)
                    __frontier_alt_30805_size_30879 = glam_release!(__frontier_alt_30805_size_30879, glam_args)
                    _G_size_30880 = glam_release!(_G_size_30880, glam_args)
                    _unvisited_stored_30878 = glam_release!(_unvisited_stored_30878, glam_args)
                    _unvisited_stored_30882 = glam_release!(_unvisited_stored_30882, glam_args)
                    if __frontier_30781_use_dense_30874[]
                        ___frontier_30781_alt_30869_nnz_count_30873 = glam_release!(___frontier_30781_alt_30869_nnz_count_30873, glam_args)
                        __frontier_30781_alt_30869 = glam_release!(__frontier_30781_alt_30869, glam_args)
                        __frontier_30781_alt_30869 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_frontier_alt_30805, 0), finch_size(G, 1), ))
                        ___frontier_30781_alt_30869_nnz_count_30873 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (__G_T_30792_stored_30800, __G_T_30792_stored_30897, __G_T_30792_stored_30927, __G_T_30792_stored_30957, __G_T_30792_stored_30988, __frontier_30781_alt_30869, _G_T_30792, _G_stored_30797, _G_stored_30881, _G_stored_30911, _G_stored_30941, _G_stored_30972, _frontier_30781, _frontier_alt_30805, _unvisited_alt_30821, _unvisited_in_dense_30824, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ___frontier_30781_alt_30869_nnz_count_30873, ) = kernel_8df2214d62264b69aba594b2308f46ad(_frontier_alt_30805, G, unvisited, __G_T_30792_stored_30800, __G_T_30792_stored_30897, __G_T_30792_stored_30927, __G_T_30792_stored_30957, __G_T_30792_stored_30988, _G_T_30792, _G_stored_30797, _G_stored_30881, _G_stored_30911, _G_stored_30941, _G_stored_30972, _frontier_30781, _unvisited_alt_30821, _unvisited_in_dense_30824, H, W, bc_update, d, frontier, nS0, paths, upd, __frontier_30781_alt_30869, ___frontier_30781_alt_30869_nnz_count_30873, finch_size(_frontier_alt_30805, 0), finch_size(_frontier_alt_30805, 1), finch_size(G, 1))
                        __frontier_30781_use_dense_30874 = glam_release!(__frontier_30781_use_dense_30874, glam_args)
                        ___frontier_30781_alt_30869_stored_30884 = glam_nnz(__frontier_30781_alt_30869, ___frontier_30781_alt_30869_nnz_count_30873, 0)
                        ___frontier_30781_alt_30869_stored_30885 = glam_nnz(__frontier_30781_alt_30869, ___frontier_30781_alt_30869_nnz_count_30873, 1)
                        ___frontier_30781_alt_30869_size_30886 = glam_size(__frontier_30781_alt_30869, 0)
                        ___frontier_30781_alt_30869_size_30887 = glam_size(__frontier_30781_alt_30869, 1)
                        __frontier_30781_use_dense_30874 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __frontier_30781_to_sparse_30888 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__G_T_30792_stored_30800, __G_T_30792_stored_30897, __G_T_30792_stored_30927, __G_T_30792_stored_30957, __G_T_30792_stored_30988, __frontier_30781_alt_30869, __frontier_30781_to_sparse_30888, __frontier_30781_use_dense_30874, _G_T_30792, _G_stored_30797, _G_stored_30881, _G_stored_30911, _G_stored_30941, _G_stored_30972, _frontier_30781, _frontier_alt_30805, _unvisited_alt_30821, _unvisited_in_dense_30824, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_d3b0ee4ab18d421691ce2b69fb675658(___frontier_30781_alt_30869_stored_30884, ___frontier_30781_alt_30869_stored_30885, ___frontier_30781_alt_30869_size_30886, ___frontier_30781_alt_30869_size_30887, __G_T_30792_stored_30800, __G_T_30792_stored_30897, __G_T_30792_stored_30927, __G_T_30792_stored_30957, __G_T_30792_stored_30988, __frontier_30781_alt_30869, _G_T_30792, _G_stored_30797, _G_stored_30881, _G_stored_30911, _G_stored_30941, _G_stored_30972, _frontier_30781, _frontier_alt_30805, _unvisited_alt_30821, _unvisited_in_dense_30824, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_30781_use_dense_30874, __frontier_30781_to_sparse_30888)
                        ___frontier_30781_alt_30869_size_30886 = glam_release!(___frontier_30781_alt_30869_size_30886, glam_args)
                        ___frontier_30781_alt_30869_size_30887 = glam_release!(___frontier_30781_alt_30869_size_30887, glam_args)
                        ___frontier_30781_alt_30869_stored_30884 = glam_release!(___frontier_30781_alt_30869_stored_30884, glam_args)
                        ___frontier_30781_alt_30869_stored_30885 = glam_release!(___frontier_30781_alt_30869_stored_30885, glam_args)
                        if __frontier_30781_to_sparse_30888[]
                            __frontier_30781_to_sparse_30888 = glam_release!(__frontier_30781_to_sparse_30888, glam_args)
                            _frontier_30781 = glam_release!(_frontier_30781, glam_args)
                            _frontier_30781 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_30781_alt_30869, 0), finch_size(__frontier_30781_alt_30869, 1), ))
                            (__G_T_30792_stored_30800, __G_T_30792_stored_30897, __G_T_30792_stored_30927, __G_T_30792_stored_30957, __G_T_30792_stored_30988, __frontier_30781_alt_30869, __frontier_30781_use_dense_30874, _G_T_30792, _G_stored_30797, _G_stored_30881, _G_stored_30911, _G_stored_30941, _G_stored_30972, _frontier_30781, _frontier_alt_30805, _unvisited_alt_30821, _unvisited_in_dense_30824, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_0a25c797f400434b8e73356752a1c268(__frontier_30781_alt_30869, __G_T_30792_stored_30800, __G_T_30792_stored_30897, __G_T_30792_stored_30927, __G_T_30792_stored_30957, __G_T_30792_stored_30988, __frontier_30781_use_dense_30874, _G_T_30792, _G_stored_30797, _G_stored_30881, _G_stored_30911, _G_stored_30941, _G_stored_30972, _frontier_alt_30805, _unvisited_alt_30821, _unvisited_in_dense_30824, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_30781, finch_size(__frontier_30781_alt_30869, 0), finch_size(__frontier_30781_alt_30869, 1))
                        else
                            __frontier_30781_to_sparse_30888 = glam_release!(__frontier_30781_to_sparse_30888, glam_args)
                        end
                    else
                        _frontier_30781 = glam_release!(_frontier_30781, glam_args)
                        _frontier_30781 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_frontier_alt_30805, 0), finch_size(G, 1), ))
                        (__G_T_30792_stored_30800, __G_T_30792_stored_30897, __G_T_30792_stored_30927, __G_T_30792_stored_30957, __G_T_30792_stored_30988, __frontier_30781_alt_30869, __frontier_30781_use_dense_30874, _G_T_30792, _G_stored_30797, _G_stored_30881, _G_stored_30911, _G_stored_30941, _G_stored_30972, _frontier_30781, _frontier_alt_30805, _unvisited_alt_30821, _unvisited_in_dense_30824, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_a7ff50c630194ee79de04bca0b707077(_frontier_alt_30805, G, unvisited, __G_T_30792_stored_30800, __G_T_30792_stored_30897, __G_T_30792_stored_30927, __G_T_30792_stored_30957, __G_T_30792_stored_30988, __frontier_30781_alt_30869, __frontier_30781_use_dense_30874, _G_T_30792, _G_stored_30797, _G_stored_30881, _G_stored_30911, _G_stored_30941, _G_stored_30972, _unvisited_alt_30821, _unvisited_in_dense_30824, H, W, bc_update, d, frontier, nS0, paths, upd, _frontier_30781, finch_size(_frontier_alt_30805, 0), finch_size(_frontier_alt_30805, 1), finch_size(G, 1))
                    end
                    __frontier_30781_in_dense_30872 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_30792_stored_30800, __G_T_30792_stored_30897, __G_T_30792_stored_30927, __G_T_30792_stored_30957, __G_T_30792_stored_30988, __frontier_30781_alt_30869, __frontier_30781_in_dense_30872, _G_T_30792, _G_stored_30797, _G_stored_30881, _G_stored_30911, _G_stored_30941, _G_stored_30972, _frontier_30781, _frontier_alt_30805, _unvisited_alt_30821, _unvisited_in_dense_30824, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_d56251daba0b479586067204ec2afbb6(__frontier_30781_use_dense_30874, __G_T_30792_stored_30800, __G_T_30792_stored_30897, __G_T_30792_stored_30927, __G_T_30792_stored_30957, __G_T_30792_stored_30988, __frontier_30781_alt_30869, _G_T_30792, _G_stored_30797, _G_stored_30881, _G_stored_30911, _G_stored_30941, _G_stored_30972, _frontier_30781, _frontier_alt_30805, _unvisited_alt_30821, _unvisited_in_dense_30824, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_30781_in_dense_30872)
                    __frontier_30781_use_dense_30874 = glam_release!(__frontier_30781_use_dense_30874, glam_args)
                else
                    _push_pull_condition_30804 = glam_release!(_push_pull_condition_30804, glam_args)
                    ___frontier_30781_alt_30869_size_30890 = glam_size(__frontier_30781_alt_30869, 0)
                    ___frontier_30781_alt_30869_size_30891 = glam_size(__frontier_30781_alt_30869, 1)
                    __frontier_alt_30805_size_30892 = glam_size(_frontier_alt_30805, 0)
                    _unvisited_stored_30893 = glam_nnz(unvisited, _unvisited_nnz_count_30825, 0)
                    __G_T_30792_size_30894 = glam_size(_G_T_30792, 0)
                    _unvisited_stored_30895 = glam_nnz(unvisited, _unvisited_nnz_count_30825, 1)
                    __frontier_alt_30805_size_30896 = glam_size(_frontier_alt_30805, 1)
                    __frontier_30781_est_30898 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    __frontier_30781_use_dense_30889 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_30792_stored_30800, __G_T_30792_stored_30897, __G_T_30792_stored_30927, __G_T_30792_stored_30957, __G_T_30792_stored_30988, __frontier_30781_alt_30869, __frontier_30781_use_dense_30889, _G_T_30792, _G_stored_30797, _G_stored_30881, _G_stored_30911, _G_stored_30941, _G_stored_30972, _frontier_30781, _frontier_alt_30805, _unvisited_alt_30821, _unvisited_in_dense_30824, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_f4cec799305c47ed9d6f09f4c3c00dea(__frontier_alt_30805_size_30892, _unvisited_stored_30893, __G_T_30792_size_30894, _unvisited_stored_30895, __frontier_alt_30805_size_30896, __G_T_30792_stored_30897, ___frontier_30781_alt_30869_size_30890, ___frontier_30781_alt_30869_size_30891, __G_T_30792_stored_30800, __G_T_30792_stored_30927, __G_T_30792_stored_30957, __G_T_30792_stored_30988, __frontier_30781_alt_30869, _G_T_30792, _G_stored_30797, _G_stored_30881, _G_stored_30911, _G_stored_30941, _G_stored_30972, _frontier_30781, _frontier_alt_30805, _unvisited_alt_30821, _unvisited_in_dense_30824, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_30781_est_30898, __frontier_30781_use_dense_30889)
                    ___frontier_30781_alt_30869_size_30890 = glam_release!(___frontier_30781_alt_30869_size_30890, glam_args)
                    ___frontier_30781_alt_30869_size_30891 = glam_release!(___frontier_30781_alt_30869_size_30891, glam_args)
                    __G_T_30792_size_30894 = glam_release!(__G_T_30792_size_30894, glam_args)
                    __frontier_30781_est_30898 = glam_release!(__frontier_30781_est_30898, glam_args)
                    __frontier_alt_30805_size_30892 = glam_release!(__frontier_alt_30805_size_30892, glam_args)
                    __frontier_alt_30805_size_30896 = glam_release!(__frontier_alt_30805_size_30896, glam_args)
                    _unvisited_stored_30893 = glam_release!(_unvisited_stored_30893, glam_args)
                    _unvisited_stored_30895 = glam_release!(_unvisited_stored_30895, glam_args)
                    if __frontier_30781_use_dense_30889[]
                        ___frontier_30781_alt_30869_nnz_count_30873 = glam_release!(___frontier_30781_alt_30869_nnz_count_30873, glam_args)
                        __frontier_30781_alt_30869 = glam_release!(__frontier_30781_alt_30869, glam_args)
                        __frontier_30781_alt_30869 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_frontier_alt_30805, 0), finch_size(_G_T_30792, 0), ))
                        ___frontier_30781_alt_30869_nnz_count_30873 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        _short_circuit_33176 = Finch.ShortCircuitScalar{0.0, Float64}()
                        (__G_T_30792_stored_30800, __G_T_30792_stored_30897, __G_T_30792_stored_30927, __G_T_30792_stored_30957, __G_T_30792_stored_30988, __frontier_30781_alt_30869, _G_T_30792, _G_stored_30797, _G_stored_30881, _G_stored_30911, _G_stored_30941, _G_stored_30972, _frontier_30781, _frontier_alt_30805, _unvisited_alt_30821, _unvisited_in_dense_30824, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ___frontier_30781_alt_30869_nnz_count_30873, ) = kernel_d752e3e906b84025b0c5f78e5f6cde44(_frontier_alt_30805, _G_T_30792, unvisited, __G_T_30792_stored_30800, __G_T_30792_stored_30897, __G_T_30792_stored_30927, __G_T_30792_stored_30957, __G_T_30792_stored_30988, _G_stored_30797, _G_stored_30881, _G_stored_30911, _G_stored_30941, _G_stored_30972, _frontier_30781, _unvisited_alt_30821, _unvisited_in_dense_30824, G, H, W, bc_update, d, frontier, nS0, paths, upd, __frontier_30781_alt_30869, ___frontier_30781_alt_30869_nnz_count_30873, _short_circuit_33176, finch_size(_frontier_alt_30805, 0), finch_size(_frontier_alt_30805, 1), finch_size(_G_T_30792, 0))
                        __frontier_30781_use_dense_30889 = glam_release!(__frontier_30781_use_dense_30889, glam_args)
                        _short_circuit_33176 = glam_release!(_short_circuit_33176, glam_args)
                        ___frontier_30781_alt_30869_stored_30899 = glam_nnz(__frontier_30781_alt_30869, ___frontier_30781_alt_30869_nnz_count_30873, 0)
                        ___frontier_30781_alt_30869_stored_30900 = glam_nnz(__frontier_30781_alt_30869, ___frontier_30781_alt_30869_nnz_count_30873, 1)
                        ___frontier_30781_alt_30869_size_30901 = glam_size(__frontier_30781_alt_30869, 0)
                        ___frontier_30781_alt_30869_size_30902 = glam_size(__frontier_30781_alt_30869, 1)
                        __frontier_30781_use_dense_30889 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __frontier_30781_to_sparse_30903 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__G_T_30792_stored_30800, __G_T_30792_stored_30897, __G_T_30792_stored_30927, __G_T_30792_stored_30957, __G_T_30792_stored_30988, __frontier_30781_alt_30869, __frontier_30781_to_sparse_30903, __frontier_30781_use_dense_30889, _G_T_30792, _G_stored_30797, _G_stored_30881, _G_stored_30911, _G_stored_30941, _G_stored_30972, _frontier_30781, _frontier_alt_30805, _unvisited_alt_30821, _unvisited_in_dense_30824, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_d3b0ee4ab18d421691ce2b69fb675658(___frontier_30781_alt_30869_stored_30899, ___frontier_30781_alt_30869_stored_30900, ___frontier_30781_alt_30869_size_30901, ___frontier_30781_alt_30869_size_30902, __G_T_30792_stored_30800, __G_T_30792_stored_30897, __G_T_30792_stored_30927, __G_T_30792_stored_30957, __G_T_30792_stored_30988, __frontier_30781_alt_30869, _G_T_30792, _G_stored_30797, _G_stored_30881, _G_stored_30911, _G_stored_30941, _G_stored_30972, _frontier_30781, _frontier_alt_30805, _unvisited_alt_30821, _unvisited_in_dense_30824, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_30781_use_dense_30889, __frontier_30781_to_sparse_30903)
                        ___frontier_30781_alt_30869_size_30901 = glam_release!(___frontier_30781_alt_30869_size_30901, glam_args)
                        ___frontier_30781_alt_30869_size_30902 = glam_release!(___frontier_30781_alt_30869_size_30902, glam_args)
                        ___frontier_30781_alt_30869_stored_30899 = glam_release!(___frontier_30781_alt_30869_stored_30899, glam_args)
                        ___frontier_30781_alt_30869_stored_30900 = glam_release!(___frontier_30781_alt_30869_stored_30900, glam_args)
                        if __frontier_30781_to_sparse_30903[]
                            __frontier_30781_to_sparse_30903 = glam_release!(__frontier_30781_to_sparse_30903, glam_args)
                            _frontier_30781 = glam_release!(_frontier_30781, glam_args)
                            _frontier_30781 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_30781_alt_30869, 0), finch_size(__frontier_30781_alt_30869, 1), ))
                            (__G_T_30792_stored_30800, __G_T_30792_stored_30897, __G_T_30792_stored_30927, __G_T_30792_stored_30957, __G_T_30792_stored_30988, __frontier_30781_alt_30869, __frontier_30781_use_dense_30889, _G_T_30792, _G_stored_30797, _G_stored_30881, _G_stored_30911, _G_stored_30941, _G_stored_30972, _frontier_30781, _frontier_alt_30805, _unvisited_alt_30821, _unvisited_in_dense_30824, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_0a25c797f400434b8e73356752a1c268(__frontier_30781_alt_30869, __G_T_30792_stored_30800, __G_T_30792_stored_30897, __G_T_30792_stored_30927, __G_T_30792_stored_30957, __G_T_30792_stored_30988, __frontier_30781_use_dense_30889, _G_T_30792, _G_stored_30797, _G_stored_30881, _G_stored_30911, _G_stored_30941, _G_stored_30972, _frontier_alt_30805, _unvisited_alt_30821, _unvisited_in_dense_30824, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_30781, finch_size(__frontier_30781_alt_30869, 0), finch_size(__frontier_30781_alt_30869, 1))
                        else
                            __frontier_30781_to_sparse_30903 = glam_release!(__frontier_30781_to_sparse_30903, glam_args)
                        end
                    else
                        _frontier_30781 = glam_release!(_frontier_30781, glam_args)
                        _frontier_30781 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_frontier_alt_30805, 0), finch_size(_G_T_30792, 0), ))
                        _short_circuit_33263 = Finch.ShortCircuitScalar{0.0, Float64}()
                        (__G_T_30792_stored_30800, __G_T_30792_stored_30897, __G_T_30792_stored_30927, __G_T_30792_stored_30957, __G_T_30792_stored_30988, __frontier_30781_alt_30869, __frontier_30781_use_dense_30889, _G_T_30792, _G_stored_30797, _G_stored_30881, _G_stored_30911, _G_stored_30941, _G_stored_30972, _frontier_30781, _frontier_alt_30805, _unvisited_alt_30821, _unvisited_in_dense_30824, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_493c3fd7a25d46cf9abae637571ad42d(_frontier_alt_30805, _G_T_30792, unvisited, __G_T_30792_stored_30800, __G_T_30792_stored_30897, __G_T_30792_stored_30927, __G_T_30792_stored_30957, __G_T_30792_stored_30988, __frontier_30781_alt_30869, __frontier_30781_use_dense_30889, _G_stored_30797, _G_stored_30881, _G_stored_30911, _G_stored_30941, _G_stored_30972, _unvisited_alt_30821, _unvisited_in_dense_30824, G, H, W, bc_update, d, frontier, nS0, paths, upd, _frontier_30781, _short_circuit_33263, finch_size(_frontier_alt_30805, 0), finch_size(_frontier_alt_30805, 1), finch_size(_G_T_30792, 0))
                        _short_circuit_33263 = glam_release!(_short_circuit_33263, glam_args)
                    end
                    __frontier_30781_in_dense_30872 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_30792_stored_30800, __G_T_30792_stored_30897, __G_T_30792_stored_30927, __G_T_30792_stored_30957, __G_T_30792_stored_30988, __frontier_30781_alt_30869, __frontier_30781_in_dense_30872, _G_T_30792, _G_stored_30797, _G_stored_30881, _G_stored_30911, _G_stored_30941, _G_stored_30972, _frontier_30781, _frontier_alt_30805, _unvisited_alt_30821, _unvisited_in_dense_30824, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_d56251daba0b479586067204ec2afbb6(__frontier_30781_use_dense_30889, __G_T_30792_stored_30800, __G_T_30792_stored_30897, __G_T_30792_stored_30927, __G_T_30792_stored_30957, __G_T_30792_stored_30988, __frontier_30781_alt_30869, _G_T_30792, _G_stored_30797, _G_stored_30881, _G_stored_30911, _G_stored_30941, _G_stored_30972, _frontier_30781, _frontier_alt_30805, _unvisited_alt_30821, _unvisited_in_dense_30824, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_30781_in_dense_30872)
                    __frontier_30781_use_dense_30889 = glam_release!(__frontier_30781_use_dense_30889, glam_args)
                end
            else
                _unvisited_use_dense_30826 = glam_release!(_unvisited_use_dense_30826, glam_args)
                _unvisited_stored_30794 = glam_dimension_size(_unvisited_alt_30821, 0)
                _frontier_stored_30795 = glam_nnz(_frontier_alt_30805, __frontier_alt_30805_nnz_count_30809, 1)
                _G_size_30796 = glam_size(G, 0)
                _unvisited_stored_30798 = glam_dimension_size(_unvisited_alt_30821, 1)
                __G_T_30792_size_30799 = glam_size(_G_T_30792, 0)
                _frontier_size_30801 = glam_size(_frontier_alt_30805, 1)
                _push_pull_cost_30802 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _push_pull_cost_30803 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _push_pull_condition_30804 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_30792_stored_30800, __G_T_30792_stored_30897, __G_T_30792_stored_30927, __G_T_30792_stored_30957, __G_T_30792_stored_30988, __frontier_30781_alt_30869, _G_T_30792, _G_stored_30797, _G_stored_30881, _G_stored_30911, _G_stored_30941, _G_stored_30972, _frontier_30781, _frontier_alt_30805, _push_pull_condition_30804, _unvisited_alt_30821, _unvisited_in_dense_30824, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_c4dee1ff82954fadb233df6cd7761938(_frontier_stored_30793, _unvisited_stored_30794, _frontier_stored_30795, _G_size_30796, _G_stored_30797, _unvisited_stored_30798, __G_T_30792_size_30799, __G_T_30792_stored_30800, _frontier_size_30801, __G_T_30792_stored_30897, __G_T_30792_stored_30927, __G_T_30792_stored_30957, __G_T_30792_stored_30988, __frontier_30781_alt_30869, _G_T_30792, _G_stored_30881, _G_stored_30911, _G_stored_30941, _G_stored_30972, _frontier_30781, _frontier_alt_30805, _unvisited_alt_30821, _unvisited_in_dense_30824, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _push_pull_cost_30802, _push_pull_cost_30803, _push_pull_condition_30804)
                __G_T_30792_size_30799 = glam_release!(__G_T_30792_size_30799, glam_args)
                _G_size_30796 = glam_release!(_G_size_30796, glam_args)
                _frontier_size_30801 = glam_release!(_frontier_size_30801, glam_args)
                _frontier_stored_30793 = glam_release!(_frontier_stored_30793, glam_args)
                _frontier_stored_30795 = glam_release!(_frontier_stored_30795, glam_args)
                _push_pull_cost_30802 = glam_release!(_push_pull_cost_30802, glam_args)
                _push_pull_cost_30803 = glam_release!(_push_pull_cost_30803, glam_args)
                _unvisited_stored_30794 = glam_release!(_unvisited_stored_30794, glam_args)
                _unvisited_stored_30798 = glam_release!(_unvisited_stored_30798, glam_args)
                if _push_pull_condition_30804[]
                    _push_pull_condition_30804 = glam_release!(_push_pull_condition_30804, glam_args)
                    ___frontier_30781_alt_30869_size_30905 = glam_size(__frontier_30781_alt_30869, 0)
                    ___frontier_30781_alt_30869_size_30906 = glam_size(__frontier_30781_alt_30869, 1)
                    __frontier_alt_30805_size_30907 = glam_size(_frontier_alt_30805, 0)
                    __unvisited_alt_30821_size_30908 = glam_size(_unvisited_alt_30821, 0)
                    __frontier_alt_30805_size_30909 = glam_size(_frontier_alt_30805, 1)
                    _G_size_30910 = glam_size(G, 0)
                    __unvisited_alt_30821_stored_30912 = glam_dimension_size(_unvisited_alt_30821, 1)
                    __frontier_30781_est_30913 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    __frontier_30781_use_dense_30904 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_30792_stored_30800, __G_T_30792_stored_30897, __G_T_30792_stored_30927, __G_T_30792_stored_30957, __G_T_30792_stored_30988, __frontier_30781_alt_30869, __frontier_30781_use_dense_30904, _G_T_30792, _G_stored_30797, _G_stored_30881, _G_stored_30911, _G_stored_30941, _G_stored_30972, _frontier_30781, _frontier_alt_30805, _unvisited_alt_30821, _unvisited_in_dense_30824, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_2a11d1ee1bb841ada2b5c2c0dcb9b34c(__frontier_alt_30805_size_30907, __unvisited_alt_30821_size_30908, __frontier_alt_30805_size_30909, _G_size_30910, _G_stored_30911, __unvisited_alt_30821_stored_30912, ___frontier_30781_alt_30869_size_30905, ___frontier_30781_alt_30869_size_30906, __G_T_30792_stored_30800, __G_T_30792_stored_30897, __G_T_30792_stored_30927, __G_T_30792_stored_30957, __G_T_30792_stored_30988, __frontier_30781_alt_30869, _G_T_30792, _G_stored_30797, _G_stored_30881, _G_stored_30941, _G_stored_30972, _frontier_30781, _frontier_alt_30805, _unvisited_alt_30821, _unvisited_in_dense_30824, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_30781_est_30913, __frontier_30781_use_dense_30904)
                    ___frontier_30781_alt_30869_size_30905 = glam_release!(___frontier_30781_alt_30869_size_30905, glam_args)
                    ___frontier_30781_alt_30869_size_30906 = glam_release!(___frontier_30781_alt_30869_size_30906, glam_args)
                    __frontier_30781_est_30913 = glam_release!(__frontier_30781_est_30913, glam_args)
                    __frontier_alt_30805_size_30907 = glam_release!(__frontier_alt_30805_size_30907, glam_args)
                    __frontier_alt_30805_size_30909 = glam_release!(__frontier_alt_30805_size_30909, glam_args)
                    __unvisited_alt_30821_size_30908 = glam_release!(__unvisited_alt_30821_size_30908, glam_args)
                    __unvisited_alt_30821_stored_30912 = glam_release!(__unvisited_alt_30821_stored_30912, glam_args)
                    _G_size_30910 = glam_release!(_G_size_30910, glam_args)
                    if __frontier_30781_use_dense_30904[]
                        ___frontier_30781_alt_30869_nnz_count_30873 = glam_release!(___frontier_30781_alt_30869_nnz_count_30873, glam_args)
                        __frontier_30781_alt_30869 = glam_release!(__frontier_30781_alt_30869, glam_args)
                        __frontier_30781_alt_30869 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_frontier_alt_30805, 0), finch_size(G, 1), ))
                        ___frontier_30781_alt_30869_nnz_count_30873 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (__G_T_30792_stored_30800, __G_T_30792_stored_30897, __G_T_30792_stored_30927, __G_T_30792_stored_30957, __G_T_30792_stored_30988, __frontier_30781_alt_30869, _G_T_30792, _G_stored_30797, _G_stored_30881, _G_stored_30911, _G_stored_30941, _G_stored_30972, _frontier_30781, _frontier_alt_30805, _unvisited_alt_30821, _unvisited_in_dense_30824, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ___frontier_30781_alt_30869_nnz_count_30873, ) = kernel_15ed602fcc734a56a0e476967a276921(_frontier_alt_30805, G, _unvisited_alt_30821, __G_T_30792_stored_30800, __G_T_30792_stored_30897, __G_T_30792_stored_30927, __G_T_30792_stored_30957, __G_T_30792_stored_30988, _G_T_30792, _G_stored_30797, _G_stored_30881, _G_stored_30911, _G_stored_30941, _G_stored_30972, _frontier_30781, _unvisited_in_dense_30824, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_30781_alt_30869, ___frontier_30781_alt_30869_nnz_count_30873, finch_size(_frontier_alt_30805, 0), finch_size(_frontier_alt_30805, 1), finch_size(G, 1))
                        __frontier_30781_use_dense_30904 = glam_release!(__frontier_30781_use_dense_30904, glam_args)
                        ___frontier_30781_alt_30869_stored_30914 = glam_nnz(__frontier_30781_alt_30869, ___frontier_30781_alt_30869_nnz_count_30873, 0)
                        ___frontier_30781_alt_30869_stored_30915 = glam_nnz(__frontier_30781_alt_30869, ___frontier_30781_alt_30869_nnz_count_30873, 1)
                        ___frontier_30781_alt_30869_size_30916 = glam_size(__frontier_30781_alt_30869, 0)
                        ___frontier_30781_alt_30869_size_30917 = glam_size(__frontier_30781_alt_30869, 1)
                        __frontier_30781_use_dense_30904 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __frontier_30781_to_sparse_30918 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__G_T_30792_stored_30800, __G_T_30792_stored_30897, __G_T_30792_stored_30927, __G_T_30792_stored_30957, __G_T_30792_stored_30988, __frontier_30781_alt_30869, __frontier_30781_to_sparse_30918, __frontier_30781_use_dense_30904, _G_T_30792, _G_stored_30797, _G_stored_30881, _G_stored_30911, _G_stored_30941, _G_stored_30972, _frontier_30781, _frontier_alt_30805, _unvisited_alt_30821, _unvisited_in_dense_30824, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_d3b0ee4ab18d421691ce2b69fb675658(___frontier_30781_alt_30869_stored_30914, ___frontier_30781_alt_30869_stored_30915, ___frontier_30781_alt_30869_size_30916, ___frontier_30781_alt_30869_size_30917, __G_T_30792_stored_30800, __G_T_30792_stored_30897, __G_T_30792_stored_30927, __G_T_30792_stored_30957, __G_T_30792_stored_30988, __frontier_30781_alt_30869, _G_T_30792, _G_stored_30797, _G_stored_30881, _G_stored_30911, _G_stored_30941, _G_stored_30972, _frontier_30781, _frontier_alt_30805, _unvisited_alt_30821, _unvisited_in_dense_30824, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_30781_use_dense_30904, __frontier_30781_to_sparse_30918)
                        ___frontier_30781_alt_30869_size_30916 = glam_release!(___frontier_30781_alt_30869_size_30916, glam_args)
                        ___frontier_30781_alt_30869_size_30917 = glam_release!(___frontier_30781_alt_30869_size_30917, glam_args)
                        ___frontier_30781_alt_30869_stored_30914 = glam_release!(___frontier_30781_alt_30869_stored_30914, glam_args)
                        ___frontier_30781_alt_30869_stored_30915 = glam_release!(___frontier_30781_alt_30869_stored_30915, glam_args)
                        if __frontier_30781_to_sparse_30918[]
                            __frontier_30781_to_sparse_30918 = glam_release!(__frontier_30781_to_sparse_30918, glam_args)
                            _frontier_30781 = glam_release!(_frontier_30781, glam_args)
                            _frontier_30781 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_30781_alt_30869, 0), finch_size(__frontier_30781_alt_30869, 1), ))
                            (__G_T_30792_stored_30800, __G_T_30792_stored_30897, __G_T_30792_stored_30927, __G_T_30792_stored_30957, __G_T_30792_stored_30988, __frontier_30781_alt_30869, __frontier_30781_use_dense_30904, _G_T_30792, _G_stored_30797, _G_stored_30881, _G_stored_30911, _G_stored_30941, _G_stored_30972, _frontier_30781, _frontier_alt_30805, _unvisited_alt_30821, _unvisited_in_dense_30824, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_0a25c797f400434b8e73356752a1c268(__frontier_30781_alt_30869, __G_T_30792_stored_30800, __G_T_30792_stored_30897, __G_T_30792_stored_30927, __G_T_30792_stored_30957, __G_T_30792_stored_30988, __frontier_30781_use_dense_30904, _G_T_30792, _G_stored_30797, _G_stored_30881, _G_stored_30911, _G_stored_30941, _G_stored_30972, _frontier_alt_30805, _unvisited_alt_30821, _unvisited_in_dense_30824, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_30781, finch_size(__frontier_30781_alt_30869, 0), finch_size(__frontier_30781_alt_30869, 1))
                        else
                            __frontier_30781_to_sparse_30918 = glam_release!(__frontier_30781_to_sparse_30918, glam_args)
                        end
                    else
                        _frontier_30781 = glam_release!(_frontier_30781, glam_args)
                        _frontier_30781 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_frontier_alt_30805, 0), finch_size(G, 1), ))
                        (__G_T_30792_stored_30800, __G_T_30792_stored_30897, __G_T_30792_stored_30927, __G_T_30792_stored_30957, __G_T_30792_stored_30988, __frontier_30781_alt_30869, __frontier_30781_use_dense_30904, _G_T_30792, _G_stored_30797, _G_stored_30881, _G_stored_30911, _G_stored_30941, _G_stored_30972, _frontier_30781, _frontier_alt_30805, _unvisited_alt_30821, _unvisited_in_dense_30824, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_1e81d01c93f0480d86e8852f4dfcfaaf(_frontier_alt_30805, G, _unvisited_alt_30821, __G_T_30792_stored_30800, __G_T_30792_stored_30897, __G_T_30792_stored_30927, __G_T_30792_stored_30957, __G_T_30792_stored_30988, __frontier_30781_alt_30869, __frontier_30781_use_dense_30904, _G_T_30792, _G_stored_30797, _G_stored_30881, _G_stored_30911, _G_stored_30941, _G_stored_30972, _unvisited_in_dense_30824, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_30781, finch_size(_frontier_alt_30805, 0), finch_size(_frontier_alt_30805, 1), finch_size(G, 1))
                    end
                    __frontier_30781_in_dense_30872 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_30792_stored_30800, __G_T_30792_stored_30897, __G_T_30792_stored_30927, __G_T_30792_stored_30957, __G_T_30792_stored_30988, __frontier_30781_alt_30869, __frontier_30781_in_dense_30872, _G_T_30792, _G_stored_30797, _G_stored_30881, _G_stored_30911, _G_stored_30941, _G_stored_30972, _frontier_30781, _frontier_alt_30805, _unvisited_alt_30821, _unvisited_in_dense_30824, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_d56251daba0b479586067204ec2afbb6(__frontier_30781_use_dense_30904, __G_T_30792_stored_30800, __G_T_30792_stored_30897, __G_T_30792_stored_30927, __G_T_30792_stored_30957, __G_T_30792_stored_30988, __frontier_30781_alt_30869, _G_T_30792, _G_stored_30797, _G_stored_30881, _G_stored_30911, _G_stored_30941, _G_stored_30972, _frontier_30781, _frontier_alt_30805, _unvisited_alt_30821, _unvisited_in_dense_30824, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_30781_in_dense_30872)
                    __frontier_30781_use_dense_30904 = glam_release!(__frontier_30781_use_dense_30904, glam_args)
                else
                    _push_pull_condition_30804 = glam_release!(_push_pull_condition_30804, glam_args)
                    ___frontier_30781_alt_30869_size_30920 = glam_size(__frontier_30781_alt_30869, 0)
                    ___frontier_30781_alt_30869_size_30921 = glam_size(__frontier_30781_alt_30869, 1)
                    __frontier_alt_30805_size_30922 = glam_size(_frontier_alt_30805, 0)
                    __unvisited_alt_30821_size_30923 = glam_size(_unvisited_alt_30821, 0)
                    __G_T_30792_size_30924 = glam_size(_G_T_30792, 0)
                    __unvisited_alt_30821_stored_30925 = glam_dimension_size(_unvisited_alt_30821, 1)
                    __frontier_alt_30805_size_30926 = glam_size(_frontier_alt_30805, 1)
                    __frontier_30781_est_30928 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    __frontier_30781_use_dense_30919 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_30792_stored_30800, __G_T_30792_stored_30897, __G_T_30792_stored_30927, __G_T_30792_stored_30957, __G_T_30792_stored_30988, __frontier_30781_alt_30869, __frontier_30781_use_dense_30919, _G_T_30792, _G_stored_30797, _G_stored_30881, _G_stored_30911, _G_stored_30941, _G_stored_30972, _frontier_30781, _frontier_alt_30805, _unvisited_alt_30821, _unvisited_in_dense_30824, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_385441b317ac4a7eab5115a7b7f87bc2(__frontier_alt_30805_size_30922, __unvisited_alt_30821_size_30923, __G_T_30792_size_30924, __unvisited_alt_30821_stored_30925, __frontier_alt_30805_size_30926, __G_T_30792_stored_30927, ___frontier_30781_alt_30869_size_30920, ___frontier_30781_alt_30869_size_30921, __G_T_30792_stored_30800, __G_T_30792_stored_30897, __G_T_30792_stored_30957, __G_T_30792_stored_30988, __frontier_30781_alt_30869, _G_T_30792, _G_stored_30797, _G_stored_30881, _G_stored_30911, _G_stored_30941, _G_stored_30972, _frontier_30781, _frontier_alt_30805, _unvisited_alt_30821, _unvisited_in_dense_30824, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_30781_est_30928, __frontier_30781_use_dense_30919)
                    ___frontier_30781_alt_30869_size_30920 = glam_release!(___frontier_30781_alt_30869_size_30920, glam_args)
                    ___frontier_30781_alt_30869_size_30921 = glam_release!(___frontier_30781_alt_30869_size_30921, glam_args)
                    __G_T_30792_size_30924 = glam_release!(__G_T_30792_size_30924, glam_args)
                    __frontier_30781_est_30928 = glam_release!(__frontier_30781_est_30928, glam_args)
                    __frontier_alt_30805_size_30922 = glam_release!(__frontier_alt_30805_size_30922, glam_args)
                    __frontier_alt_30805_size_30926 = glam_release!(__frontier_alt_30805_size_30926, glam_args)
                    __unvisited_alt_30821_size_30923 = glam_release!(__unvisited_alt_30821_size_30923, glam_args)
                    __unvisited_alt_30821_stored_30925 = glam_release!(__unvisited_alt_30821_stored_30925, glam_args)
                    if __frontier_30781_use_dense_30919[]
                        ___frontier_30781_alt_30869_nnz_count_30873 = glam_release!(___frontier_30781_alt_30869_nnz_count_30873, glam_args)
                        __frontier_30781_alt_30869 = glam_release!(__frontier_30781_alt_30869, glam_args)
                        __frontier_30781_alt_30869 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_frontier_alt_30805, 0), finch_size(_G_T_30792, 0), ))
                        ___frontier_30781_alt_30869_nnz_count_30873 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        _short_circuit_34327 = Finch.ShortCircuitScalar{0.0, Float64}()
                        (__G_T_30792_stored_30800, __G_T_30792_stored_30897, __G_T_30792_stored_30927, __G_T_30792_stored_30957, __G_T_30792_stored_30988, __frontier_30781_alt_30869, _G_T_30792, _G_stored_30797, _G_stored_30881, _G_stored_30911, _G_stored_30941, _G_stored_30972, _frontier_30781, _frontier_alt_30805, _unvisited_alt_30821, _unvisited_in_dense_30824, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ___frontier_30781_alt_30869_nnz_count_30873, ) = kernel_0f1bdbef6b184180b03944d30c5d5b06(_frontier_alt_30805, _G_T_30792, _unvisited_alt_30821, __G_T_30792_stored_30800, __G_T_30792_stored_30897, __G_T_30792_stored_30927, __G_T_30792_stored_30957, __G_T_30792_stored_30988, _G_stored_30797, _G_stored_30881, _G_stored_30911, _G_stored_30941, _G_stored_30972, _frontier_30781, _unvisited_in_dense_30824, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_30781_alt_30869, ___frontier_30781_alt_30869_nnz_count_30873, _short_circuit_34327, finch_size(_frontier_alt_30805, 0), finch_size(_frontier_alt_30805, 1), finch_size(_G_T_30792, 0))
                        __frontier_30781_use_dense_30919 = glam_release!(__frontier_30781_use_dense_30919, glam_args)
                        _short_circuit_34327 = glam_release!(_short_circuit_34327, glam_args)
                        ___frontier_30781_alt_30869_stored_30929 = glam_nnz(__frontier_30781_alt_30869, ___frontier_30781_alt_30869_nnz_count_30873, 0)
                        ___frontier_30781_alt_30869_stored_30930 = glam_nnz(__frontier_30781_alt_30869, ___frontier_30781_alt_30869_nnz_count_30873, 1)
                        ___frontier_30781_alt_30869_size_30931 = glam_size(__frontier_30781_alt_30869, 0)
                        ___frontier_30781_alt_30869_size_30932 = glam_size(__frontier_30781_alt_30869, 1)
                        __frontier_30781_use_dense_30919 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __frontier_30781_to_sparse_30933 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__G_T_30792_stored_30800, __G_T_30792_stored_30897, __G_T_30792_stored_30927, __G_T_30792_stored_30957, __G_T_30792_stored_30988, __frontier_30781_alt_30869, __frontier_30781_to_sparse_30933, __frontier_30781_use_dense_30919, _G_T_30792, _G_stored_30797, _G_stored_30881, _G_stored_30911, _G_stored_30941, _G_stored_30972, _frontier_30781, _frontier_alt_30805, _unvisited_alt_30821, _unvisited_in_dense_30824, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_d3b0ee4ab18d421691ce2b69fb675658(___frontier_30781_alt_30869_stored_30929, ___frontier_30781_alt_30869_stored_30930, ___frontier_30781_alt_30869_size_30931, ___frontier_30781_alt_30869_size_30932, __G_T_30792_stored_30800, __G_T_30792_stored_30897, __G_T_30792_stored_30927, __G_T_30792_stored_30957, __G_T_30792_stored_30988, __frontier_30781_alt_30869, _G_T_30792, _G_stored_30797, _G_stored_30881, _G_stored_30911, _G_stored_30941, _G_stored_30972, _frontier_30781, _frontier_alt_30805, _unvisited_alt_30821, _unvisited_in_dense_30824, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_30781_use_dense_30919, __frontier_30781_to_sparse_30933)
                        ___frontier_30781_alt_30869_size_30931 = glam_release!(___frontier_30781_alt_30869_size_30931, glam_args)
                        ___frontier_30781_alt_30869_size_30932 = glam_release!(___frontier_30781_alt_30869_size_30932, glam_args)
                        ___frontier_30781_alt_30869_stored_30929 = glam_release!(___frontier_30781_alt_30869_stored_30929, glam_args)
                        ___frontier_30781_alt_30869_stored_30930 = glam_release!(___frontier_30781_alt_30869_stored_30930, glam_args)
                        if __frontier_30781_to_sparse_30933[]
                            __frontier_30781_to_sparse_30933 = glam_release!(__frontier_30781_to_sparse_30933, glam_args)
                            _frontier_30781 = glam_release!(_frontier_30781, glam_args)
                            _frontier_30781 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_30781_alt_30869, 0), finch_size(__frontier_30781_alt_30869, 1), ))
                            (__G_T_30792_stored_30800, __G_T_30792_stored_30897, __G_T_30792_stored_30927, __G_T_30792_stored_30957, __G_T_30792_stored_30988, __frontier_30781_alt_30869, __frontier_30781_use_dense_30919, _G_T_30792, _G_stored_30797, _G_stored_30881, _G_stored_30911, _G_stored_30941, _G_stored_30972, _frontier_30781, _frontier_alt_30805, _unvisited_alt_30821, _unvisited_in_dense_30824, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_0a25c797f400434b8e73356752a1c268(__frontier_30781_alt_30869, __G_T_30792_stored_30800, __G_T_30792_stored_30897, __G_T_30792_stored_30927, __G_T_30792_stored_30957, __G_T_30792_stored_30988, __frontier_30781_use_dense_30919, _G_T_30792, _G_stored_30797, _G_stored_30881, _G_stored_30911, _G_stored_30941, _G_stored_30972, _frontier_alt_30805, _unvisited_alt_30821, _unvisited_in_dense_30824, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_30781, finch_size(__frontier_30781_alt_30869, 0), finch_size(__frontier_30781_alt_30869, 1))
                        else
                            __frontier_30781_to_sparse_30933 = glam_release!(__frontier_30781_to_sparse_30933, glam_args)
                        end
                    else
                        _frontier_30781 = glam_release!(_frontier_30781, glam_args)
                        _frontier_30781 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_frontier_alt_30805, 0), finch_size(_G_T_30792, 0), ))
                        _short_circuit_34414 = Finch.ShortCircuitScalar{0.0, Float64}()
                        (__G_T_30792_stored_30800, __G_T_30792_stored_30897, __G_T_30792_stored_30927, __G_T_30792_stored_30957, __G_T_30792_stored_30988, __frontier_30781_alt_30869, __frontier_30781_use_dense_30919, _G_T_30792, _G_stored_30797, _G_stored_30881, _G_stored_30911, _G_stored_30941, _G_stored_30972, _frontier_30781, _frontier_alt_30805, _unvisited_alt_30821, _unvisited_in_dense_30824, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_bcfee72346834efaa1aa368ffb29b843(_frontier_alt_30805, _G_T_30792, _unvisited_alt_30821, __G_T_30792_stored_30800, __G_T_30792_stored_30897, __G_T_30792_stored_30927, __G_T_30792_stored_30957, __G_T_30792_stored_30988, __frontier_30781_alt_30869, __frontier_30781_use_dense_30919, _G_stored_30797, _G_stored_30881, _G_stored_30911, _G_stored_30941, _G_stored_30972, _unvisited_in_dense_30824, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_30781, _short_circuit_34414, finch_size(_frontier_alt_30805, 0), finch_size(_frontier_alt_30805, 1), finch_size(_G_T_30792, 0))
                        _short_circuit_34414 = glam_release!(_short_circuit_34414, glam_args)
                    end
                    __frontier_30781_in_dense_30872 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_30792_stored_30800, __G_T_30792_stored_30897, __G_T_30792_stored_30927, __G_T_30792_stored_30957, __G_T_30792_stored_30988, __frontier_30781_alt_30869, __frontier_30781_in_dense_30872, _G_T_30792, _G_stored_30797, _G_stored_30881, _G_stored_30911, _G_stored_30941, _G_stored_30972, _frontier_30781, _frontier_alt_30805, _unvisited_alt_30821, _unvisited_in_dense_30824, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_d56251daba0b479586067204ec2afbb6(__frontier_30781_use_dense_30919, __G_T_30792_stored_30800, __G_T_30792_stored_30897, __G_T_30792_stored_30927, __G_T_30792_stored_30957, __G_T_30792_stored_30988, __frontier_30781_alt_30869, _G_T_30792, _G_stored_30797, _G_stored_30881, _G_stored_30911, _G_stored_30941, _G_stored_30972, _frontier_30781, _frontier_alt_30805, _unvisited_alt_30821, _unvisited_in_dense_30824, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_30781_in_dense_30872)
                    __frontier_30781_use_dense_30919 = glam_release!(__frontier_30781_use_dense_30919, glam_args)
                end
            end
        else
            _frontier_in_dense_30808 = glam_release!(_frontier_in_dense_30808, glam_args)
            _init_arg_30788 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (__G_T_30792_stored_30800, __G_T_30792_stored_30897, __G_T_30792_stored_30927, __G_T_30792_stored_30957, __G_T_30792_stored_30988, __frontier_30781_alt_30869, _G_T_30792, _G_stored_30797, _G_stored_30881, _G_stored_30911, _G_stored_30941, _G_stored_30972, _frontier_30781, _frontier_alt_30805, _unvisited_alt_30821, _unvisited_in_dense_30824, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_f951756b01af4cbdac6eaf4960a28d7e(paths, frontier, d, H, __G_T_30792_stored_30800, __G_T_30792_stored_30897, __G_T_30792_stored_30927, __G_T_30792_stored_30957, __G_T_30792_stored_30988, __frontier_30781_alt_30869, _G_T_30792, _G_stored_30797, _G_stored_30881, _G_stored_30911, _G_stored_30941, _G_stored_30972, _frontier_30781, _frontier_alt_30805, _unvisited_alt_30821, _unvisited_in_dense_30824, G, W, bc_update, nS0, unvisited, upd, _init_arg_30788, finch_size(paths, 0), finch_size(paths, 1))
            _init_arg_30788 = glam_release!(_init_arg_30788, glam_args)
            if _unvisited_in_dense_30824[]
                _unvisited_in_dense_30824 = glam_release!(_unvisited_in_dense_30824, glam_args)
                _unvisited_size_30848 = glam_size(unvisited, 0)
                _unvisited_size_30849 = glam_size(unvisited, 1)
                _unvisited_stored_30850 = glam_nnz(unvisited, _unvisited_nnz_count_30825, 0)
                _unvisited_stored_30851 = glam_nnz(unvisited, _unvisited_nnz_count_30825, 1)
                _unvisited_est_30852 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _unvisited_use_dense_30847 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_30792_stored_30800, __G_T_30792_stored_30897, __G_T_30792_stored_30927, __G_T_30792_stored_30957, __G_T_30792_stored_30988, __frontier_30781_alt_30869, _G_T_30792, _G_stored_30797, _G_stored_30881, _G_stored_30911, _G_stored_30941, _G_stored_30972, _frontier_30781, _frontier_alt_30805, _unvisited_alt_30821, _unvisited_use_dense_30847, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_4f2c166e78584087a94b49a91cb2685e(_unvisited_stored_30850, _unvisited_stored_30851, _unvisited_size_30848, _unvisited_size_30849, __G_T_30792_stored_30800, __G_T_30792_stored_30897, __G_T_30792_stored_30927, __G_T_30792_stored_30957, __G_T_30792_stored_30988, __frontier_30781_alt_30869, _G_T_30792, _G_stored_30797, _G_stored_30881, _G_stored_30911, _G_stored_30941, _G_stored_30972, _frontier_30781, _frontier_alt_30805, _unvisited_alt_30821, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_est_30852, _unvisited_use_dense_30847)
                _unvisited_est_30852 = glam_release!(_unvisited_est_30852, glam_args)
                _unvisited_size_30848 = glam_release!(_unvisited_size_30848, glam_args)
                _unvisited_size_30849 = glam_release!(_unvisited_size_30849, glam_args)
                _unvisited_stored_30850 = glam_release!(_unvisited_stored_30850, glam_args)
                _unvisited_stored_30851 = glam_release!(_unvisited_stored_30851, glam_args)
                if _unvisited_use_dense_30847[]
                    _unvisited_nnz_delta_34928 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_30792_stored_30800, __G_T_30792_stored_30897, __G_T_30792_stored_30927, __G_T_30792_stored_30957, __G_T_30792_stored_30988, __frontier_30781_alt_30869, _G_T_30792, _G_stored_30797, _G_stored_30881, _G_stored_30911, _G_stored_30941, _G_stored_30972, _frontier_30781, _frontier_alt_30805, _unvisited_alt_30821, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_nnz_count_30825, ) = kernel_46042e75af3642df9cce431e562ff3c4(unvisited, frontier, __G_T_30792_stored_30800, __G_T_30792_stored_30897, __G_T_30792_stored_30927, __G_T_30792_stored_30957, __G_T_30792_stored_30988, __frontier_30781_alt_30869, _G_T_30792, _G_stored_30797, _G_stored_30881, _G_stored_30911, _G_stored_30941, _G_stored_30972, _frontier_30781, _frontier_alt_30805, _unvisited_alt_30821, G, H, W, bc_update, d, nS0, paths, upd, _unvisited_nnz_count_30825, _unvisited_nnz_delta_34928, finch_size(unvisited, 0), finch_size(unvisited, 1))
                    _unvisited_nnz_delta_34928 = glam_release!(_unvisited_nnz_delta_34928, glam_args)
                    _unvisited_use_dense_30847 = glam_release!(_unvisited_use_dense_30847, glam_args)
                    _unvisited_stored_30853 = glam_nnz(unvisited, _unvisited_nnz_count_30825, 0)
                    _unvisited_stored_30854 = glam_nnz(unvisited, _unvisited_nnz_count_30825, 1)
                    _unvisited_size_30855 = glam_size(unvisited, 0)
                    _unvisited_size_30856 = glam_size(unvisited, 1)
                    _unvisited_use_dense_30847 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _unvisited_to_sparse_30857 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_30792_stored_30800, __G_T_30792_stored_30897, __G_T_30792_stored_30927, __G_T_30792_stored_30957, __G_T_30792_stored_30988, __frontier_30781_alt_30869, _G_T_30792, _G_stored_30797, _G_stored_30881, _G_stored_30911, _G_stored_30941, _G_stored_30972, _frontier_30781, _frontier_alt_30805, _unvisited_alt_30821, _unvisited_to_sparse_30857, _unvisited_use_dense_30847, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_3663cc69f0c94f47aa80a5ef5f4eb394(_unvisited_stored_30853, _unvisited_stored_30854, _unvisited_size_30855, _unvisited_size_30856, __G_T_30792_stored_30800, __G_T_30792_stored_30897, __G_T_30792_stored_30927, __G_T_30792_stored_30957, __G_T_30792_stored_30988, __frontier_30781_alt_30869, _G_T_30792, _G_stored_30797, _G_stored_30881, _G_stored_30911, _G_stored_30941, _G_stored_30972, _frontier_30781, _frontier_alt_30805, _unvisited_alt_30821, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_use_dense_30847, _unvisited_to_sparse_30857)
                    _unvisited_size_30855 = glam_release!(_unvisited_size_30855, glam_args)
                    _unvisited_size_30856 = glam_release!(_unvisited_size_30856, glam_args)
                    _unvisited_stored_30853 = glam_release!(_unvisited_stored_30853, glam_args)
                    _unvisited_stored_30854 = glam_release!(_unvisited_stored_30854, glam_args)
                    if _unvisited_to_sparse_30857[]
                        _unvisited_to_sparse_30857 = glam_release!(_unvisited_to_sparse_30857, glam_args)
                        _unvisited_alt_30821 = glam_release!(_unvisited_alt_30821, glam_args)
                        _unvisited_alt_30821 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(unvisited, 0), finch_size(unvisited, 1), ))
                        (__G_T_30792_stored_30800, __G_T_30792_stored_30897, __G_T_30792_stored_30927, __G_T_30792_stored_30957, __G_T_30792_stored_30988, __frontier_30781_alt_30869, _G_T_30792, _G_stored_30797, _G_stored_30881, _G_stored_30911, _G_stored_30941, _G_stored_30972, _frontier_30781, _frontier_alt_30805, _unvisited_alt_30821, _unvisited_use_dense_30847, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_f5e6fa46804f4cc3999caa3a00a17730(unvisited, __G_T_30792_stored_30800, __G_T_30792_stored_30897, __G_T_30792_stored_30927, __G_T_30792_stored_30957, __G_T_30792_stored_30988, __frontier_30781_alt_30869, _G_T_30792, _G_stored_30797, _G_stored_30881, _G_stored_30911, _G_stored_30941, _G_stored_30972, _frontier_30781, _frontier_alt_30805, _unvisited_use_dense_30847, G, H, W, bc_update, d, frontier, nS0, paths, upd, _unvisited_alt_30821, finch_size(unvisited, 0), finch_size(unvisited, 1))
                    else
                        _unvisited_to_sparse_30857 = glam_release!(_unvisited_to_sparse_30857, glam_args)
                    end
                else
                    _unvisited_alt_30821 = glam_release!(_unvisited_alt_30821, glam_args)
                    _unvisited_alt_30821 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(unvisited, 0), finch_size(unvisited, 1), ))
                    (__G_T_30792_stored_30800, __G_T_30792_stored_30897, __G_T_30792_stored_30927, __G_T_30792_stored_30957, __G_T_30792_stored_30988, __frontier_30781_alt_30869, _G_T_30792, _G_stored_30797, _G_stored_30881, _G_stored_30911, _G_stored_30941, _G_stored_30972, _frontier_30781, _frontier_alt_30805, _unvisited_alt_30821, _unvisited_use_dense_30847, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_4b815eaac8c541b4ae349a7121ea7d25(unvisited, frontier, __G_T_30792_stored_30800, __G_T_30792_stored_30897, __G_T_30792_stored_30927, __G_T_30792_stored_30957, __G_T_30792_stored_30988, __frontier_30781_alt_30869, _G_T_30792, _G_stored_30797, _G_stored_30881, _G_stored_30911, _G_stored_30941, _G_stored_30972, _frontier_30781, _frontier_alt_30805, _unvisited_use_dense_30847, G, H, W, bc_update, d, nS0, paths, upd, _unvisited_alt_30821, finch_size(unvisited, 0), finch_size(unvisited, 1))
                end
            else
                _unvisited_in_dense_30824 = glam_release!(_unvisited_in_dense_30824, glam_args)
                _unvisited_size_30858 = glam_size(unvisited, 0)
                _unvisited_size_30859 = glam_size(unvisited, 1)
                __unvisited_alt_30821_stored_30860 = glam_dimension_size(_unvisited_alt_30821, 0)
                __unvisited_alt_30821_stored_30861 = glam_dimension_size(_unvisited_alt_30821, 1)
                _unvisited_est_30862 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _unvisited_use_dense_30847 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_30792_stored_30800, __G_T_30792_stored_30897, __G_T_30792_stored_30927, __G_T_30792_stored_30957, __G_T_30792_stored_30988, __frontier_30781_alt_30869, _G_T_30792, _G_stored_30797, _G_stored_30881, _G_stored_30911, _G_stored_30941, _G_stored_30972, _frontier_30781, _frontier_alt_30805, _unvisited_alt_30821, _unvisited_use_dense_30847, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_4f2c166e78584087a94b49a91cb2685e(__unvisited_alt_30821_stored_30860, __unvisited_alt_30821_stored_30861, _unvisited_size_30858, _unvisited_size_30859, __G_T_30792_stored_30800, __G_T_30792_stored_30897, __G_T_30792_stored_30927, __G_T_30792_stored_30957, __G_T_30792_stored_30988, __frontier_30781_alt_30869, _G_T_30792, _G_stored_30797, _G_stored_30881, _G_stored_30911, _G_stored_30941, _G_stored_30972, _frontier_30781, _frontier_alt_30805, _unvisited_alt_30821, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_est_30862, _unvisited_use_dense_30847)
                __unvisited_alt_30821_stored_30860 = glam_release!(__unvisited_alt_30821_stored_30860, glam_args)
                __unvisited_alt_30821_stored_30861 = glam_release!(__unvisited_alt_30821_stored_30861, glam_args)
                _unvisited_est_30862 = glam_release!(_unvisited_est_30862, glam_args)
                _unvisited_size_30858 = glam_release!(_unvisited_size_30858, glam_args)
                _unvisited_size_30859 = glam_release!(_unvisited_size_30859, glam_args)
                if _unvisited_use_dense_30847[]
                    _unvisited_nnz_count_30825 = glam_release!(_unvisited_nnz_count_30825, glam_args)
                    unvisited = glam_release!(unvisited, glam_args)
                    unvisited = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_unvisited_alt_30821, 0), finch_size(_unvisited_alt_30821, 1), ))
                    _unvisited_nnz_count_30825 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_30792_stored_30800, __G_T_30792_stored_30897, __G_T_30792_stored_30927, __G_T_30792_stored_30957, __G_T_30792_stored_30988, __frontier_30781_alt_30869, _G_T_30792, _G_stored_30797, _G_stored_30881, _G_stored_30911, _G_stored_30941, _G_stored_30972, _frontier_30781, _frontier_alt_30805, _unvisited_alt_30821, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_nnz_count_30825, ) = kernel_401816e6849a4eb8b22af10984d4f62f(_unvisited_alt_30821, frontier, __G_T_30792_stored_30800, __G_T_30792_stored_30897, __G_T_30792_stored_30927, __G_T_30792_stored_30957, __G_T_30792_stored_30988, __frontier_30781_alt_30869, _G_T_30792, _G_stored_30797, _G_stored_30881, _G_stored_30911, _G_stored_30941, _G_stored_30972, _frontier_30781, _frontier_alt_30805, G, H, W, bc_update, d, nS0, paths, upd, unvisited, _unvisited_nnz_count_30825, finch_size(_unvisited_alt_30821, 0), finch_size(_unvisited_alt_30821, 1))
                    _unvisited_use_dense_30847 = glam_release!(_unvisited_use_dense_30847, glam_args)
                    _unvisited_stored_30863 = glam_nnz(unvisited, _unvisited_nnz_count_30825, 0)
                    _unvisited_stored_30864 = glam_nnz(unvisited, _unvisited_nnz_count_30825, 1)
                    _unvisited_size_30865 = glam_size(unvisited, 0)
                    _unvisited_size_30866 = glam_size(unvisited, 1)
                    _unvisited_use_dense_30847 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _unvisited_to_sparse_30867 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_30792_stored_30800, __G_T_30792_stored_30897, __G_T_30792_stored_30927, __G_T_30792_stored_30957, __G_T_30792_stored_30988, __frontier_30781_alt_30869, _G_T_30792, _G_stored_30797, _G_stored_30881, _G_stored_30911, _G_stored_30941, _G_stored_30972, _frontier_30781, _frontier_alt_30805, _unvisited_alt_30821, _unvisited_to_sparse_30867, _unvisited_use_dense_30847, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_3663cc69f0c94f47aa80a5ef5f4eb394(_unvisited_stored_30863, _unvisited_stored_30864, _unvisited_size_30865, _unvisited_size_30866, __G_T_30792_stored_30800, __G_T_30792_stored_30897, __G_T_30792_stored_30927, __G_T_30792_stored_30957, __G_T_30792_stored_30988, __frontier_30781_alt_30869, _G_T_30792, _G_stored_30797, _G_stored_30881, _G_stored_30911, _G_stored_30941, _G_stored_30972, _frontier_30781, _frontier_alt_30805, _unvisited_alt_30821, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_use_dense_30847, _unvisited_to_sparse_30867)
                    _unvisited_size_30865 = glam_release!(_unvisited_size_30865, glam_args)
                    _unvisited_size_30866 = glam_release!(_unvisited_size_30866, glam_args)
                    _unvisited_stored_30863 = glam_release!(_unvisited_stored_30863, glam_args)
                    _unvisited_stored_30864 = glam_release!(_unvisited_stored_30864, glam_args)
                    if _unvisited_to_sparse_30867[]
                        _unvisited_to_sparse_30867 = glam_release!(_unvisited_to_sparse_30867, glam_args)
                        _unvisited_alt_30821 = glam_release!(_unvisited_alt_30821, glam_args)
                        _unvisited_alt_30821 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(unvisited, 0), finch_size(unvisited, 1), ))
                        (__G_T_30792_stored_30800, __G_T_30792_stored_30897, __G_T_30792_stored_30927, __G_T_30792_stored_30957, __G_T_30792_stored_30988, __frontier_30781_alt_30869, _G_T_30792, _G_stored_30797, _G_stored_30881, _G_stored_30911, _G_stored_30941, _G_stored_30972, _frontier_30781, _frontier_alt_30805, _unvisited_alt_30821, _unvisited_use_dense_30847, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_f5e6fa46804f4cc3999caa3a00a17730(unvisited, __G_T_30792_stored_30800, __G_T_30792_stored_30897, __G_T_30792_stored_30927, __G_T_30792_stored_30957, __G_T_30792_stored_30988, __frontier_30781_alt_30869, _G_T_30792, _G_stored_30797, _G_stored_30881, _G_stored_30911, _G_stored_30941, _G_stored_30972, _frontier_30781, _frontier_alt_30805, _unvisited_use_dense_30847, G, H, W, bc_update, d, frontier, nS0, paths, upd, _unvisited_alt_30821, finch_size(unvisited, 0), finch_size(unvisited, 1))
                    else
                        _unvisited_to_sparse_30867 = glam_release!(_unvisited_to_sparse_30867, glam_args)
                    end
                else
                    (__G_T_30792_stored_30800, __G_T_30792_stored_30897, __G_T_30792_stored_30927, __G_T_30792_stored_30957, __G_T_30792_stored_30988, __frontier_30781_alt_30869, _G_T_30792, _G_stored_30797, _G_stored_30881, _G_stored_30911, _G_stored_30941, _G_stored_30972, _frontier_30781, _frontier_alt_30805, _unvisited_alt_30821, _unvisited_use_dense_30847, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_ae40befe8d524653a2c23d2543e1465c(_unvisited_alt_30821, frontier, __G_T_30792_stored_30800, __G_T_30792_stored_30897, __G_T_30792_stored_30927, __G_T_30792_stored_30957, __G_T_30792_stored_30988, __frontier_30781_alt_30869, _G_T_30792, _G_stored_30797, _G_stored_30881, _G_stored_30911, _G_stored_30941, _G_stored_30972, _frontier_30781, _frontier_alt_30805, _unvisited_use_dense_30847, G, H, W, bc_update, d, nS0, paths, unvisited, upd, finch_size(_unvisited_alt_30821, 0), finch_size(_unvisited_alt_30821, 1))
                end
            end
            _unvisited_in_dense_30824 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__G_T_30792_stored_30800, __G_T_30792_stored_30897, __G_T_30792_stored_30927, __G_T_30792_stored_30957, __G_T_30792_stored_30988, __frontier_30781_alt_30869, _G_T_30792, _G_stored_30797, _G_stored_30881, _G_stored_30911, _G_stored_30941, _G_stored_30972, _frontier_30781, _frontier_alt_30805, _unvisited_alt_30821, _unvisited_in_dense_30824, _unvisited_use_dense_30847, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_eb0297d4ad0947389b777acff92e3dc6(_unvisited_use_dense_30847, __G_T_30792_stored_30800, __G_T_30792_stored_30897, __G_T_30792_stored_30927, __G_T_30792_stored_30957, __G_T_30792_stored_30988, __frontier_30781_alt_30869, _G_T_30792, _G_stored_30797, _G_stored_30881, _G_stored_30911, _G_stored_30941, _G_stored_30972, _frontier_30781, _frontier_alt_30805, _unvisited_alt_30821, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_in_dense_30824)
            _frontier_stored_30793 = glam_dimension_size(frontier, 0)
            if _unvisited_use_dense_30847[]
                _unvisited_use_dense_30847 = glam_release!(_unvisited_use_dense_30847, glam_args)
                _unvisited_stored_30794 = glam_nnz(unvisited, _unvisited_nnz_count_30825, 0)
                _frontier_stored_30795 = glam_dimension_size(frontier, 1)
                _G_size_30796 = glam_size(G, 0)
                _unvisited_stored_30798 = glam_nnz(unvisited, _unvisited_nnz_count_30825, 1)
                __G_T_30792_size_30799 = glam_size(_G_T_30792, 0)
                _frontier_size_30801 = glam_size(frontier, 1)
                _push_pull_cost_30802 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _push_pull_cost_30803 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _push_pull_condition_30804 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_30792_stored_30800, __G_T_30792_stored_30897, __G_T_30792_stored_30927, __G_T_30792_stored_30957, __G_T_30792_stored_30988, __frontier_30781_alt_30869, _G_T_30792, _G_stored_30797, _G_stored_30881, _G_stored_30911, _G_stored_30941, _G_stored_30972, _frontier_30781, _frontier_alt_30805, _push_pull_condition_30804, _unvisited_alt_30821, _unvisited_in_dense_30824, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_c4dee1ff82954fadb233df6cd7761938(_frontier_stored_30793, _unvisited_stored_30794, _frontier_stored_30795, _G_size_30796, _G_stored_30797, _unvisited_stored_30798, __G_T_30792_size_30799, __G_T_30792_stored_30800, _frontier_size_30801, __G_T_30792_stored_30897, __G_T_30792_stored_30927, __G_T_30792_stored_30957, __G_T_30792_stored_30988, __frontier_30781_alt_30869, _G_T_30792, _G_stored_30881, _G_stored_30911, _G_stored_30941, _G_stored_30972, _frontier_30781, _frontier_alt_30805, _unvisited_alt_30821, _unvisited_in_dense_30824, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _push_pull_cost_30802, _push_pull_cost_30803, _push_pull_condition_30804)
                __G_T_30792_size_30799 = glam_release!(__G_T_30792_size_30799, glam_args)
                _G_size_30796 = glam_release!(_G_size_30796, glam_args)
                _frontier_size_30801 = glam_release!(_frontier_size_30801, glam_args)
                _frontier_stored_30793 = glam_release!(_frontier_stored_30793, glam_args)
                _frontier_stored_30795 = glam_release!(_frontier_stored_30795, glam_args)
                _push_pull_cost_30802 = glam_release!(_push_pull_cost_30802, glam_args)
                _push_pull_cost_30803 = glam_release!(_push_pull_cost_30803, glam_args)
                _unvisited_stored_30794 = glam_release!(_unvisited_stored_30794, glam_args)
                _unvisited_stored_30798 = glam_release!(_unvisited_stored_30798, glam_args)
                if _push_pull_condition_30804[]
                    _push_pull_condition_30804 = glam_release!(_push_pull_condition_30804, glam_args)
                    ___frontier_30781_alt_30869_size_30935 = glam_size(__frontier_30781_alt_30869, 0)
                    ___frontier_30781_alt_30869_size_30936 = glam_size(__frontier_30781_alt_30869, 1)
                    _frontier_stored_30937 = glam_dimension_size(frontier, 0)
                    _unvisited_stored_30938 = glam_nnz(unvisited, _unvisited_nnz_count_30825, 0)
                    _frontier_stored_30939 = glam_dimension_size(frontier, 1)
                    _G_size_30940 = glam_size(G, 0)
                    _unvisited_stored_30942 = glam_nnz(unvisited, _unvisited_nnz_count_30825, 1)
                    __frontier_30781_est_30943 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    __frontier_30781_use_dense_30934 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_30792_stored_30800, __G_T_30792_stored_30897, __G_T_30792_stored_30927, __G_T_30792_stored_30957, __G_T_30792_stored_30988, __frontier_30781_alt_30869, __frontier_30781_use_dense_30934, _G_T_30792, _G_stored_30797, _G_stored_30881, _G_stored_30911, _G_stored_30941, _G_stored_30972, _frontier_30781, _frontier_alt_30805, _unvisited_alt_30821, _unvisited_in_dense_30824, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_08e560cf2aaa49f5b879700be14036f2(_frontier_stored_30937, _unvisited_stored_30938, _frontier_stored_30939, _G_size_30940, _G_stored_30941, _unvisited_stored_30942, ___frontier_30781_alt_30869_size_30935, ___frontier_30781_alt_30869_size_30936, __G_T_30792_stored_30800, __G_T_30792_stored_30897, __G_T_30792_stored_30927, __G_T_30792_stored_30957, __G_T_30792_stored_30988, __frontier_30781_alt_30869, _G_T_30792, _G_stored_30797, _G_stored_30881, _G_stored_30911, _G_stored_30972, _frontier_30781, _frontier_alt_30805, _unvisited_alt_30821, _unvisited_in_dense_30824, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_30781_est_30943, __frontier_30781_use_dense_30934)
                    ___frontier_30781_alt_30869_size_30935 = glam_release!(___frontier_30781_alt_30869_size_30935, glam_args)
                    ___frontier_30781_alt_30869_size_30936 = glam_release!(___frontier_30781_alt_30869_size_30936, glam_args)
                    __frontier_30781_est_30943 = glam_release!(__frontier_30781_est_30943, glam_args)
                    _G_size_30940 = glam_release!(_G_size_30940, glam_args)
                    _frontier_stored_30937 = glam_release!(_frontier_stored_30937, glam_args)
                    _frontier_stored_30939 = glam_release!(_frontier_stored_30939, glam_args)
                    _unvisited_stored_30938 = glam_release!(_unvisited_stored_30938, glam_args)
                    _unvisited_stored_30942 = glam_release!(_unvisited_stored_30942, glam_args)
                    if __frontier_30781_use_dense_30934[]
                        ___frontier_30781_alt_30869_nnz_count_30873 = glam_release!(___frontier_30781_alt_30869_nnz_count_30873, glam_args)
                        __frontier_30781_alt_30869 = glam_release!(__frontier_30781_alt_30869, glam_args)
                        __frontier_30781_alt_30869 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(frontier, 0), finch_size(G, 1), ))
                        ___frontier_30781_alt_30869_nnz_count_30873 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (__G_T_30792_stored_30800, __G_T_30792_stored_30897, __G_T_30792_stored_30927, __G_T_30792_stored_30957, __G_T_30792_stored_30988, __frontier_30781_alt_30869, _G_T_30792, _G_stored_30797, _G_stored_30881, _G_stored_30911, _G_stored_30941, _G_stored_30972, _frontier_30781, _frontier_alt_30805, _unvisited_alt_30821, _unvisited_in_dense_30824, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ___frontier_30781_alt_30869_nnz_count_30873, ) = kernel_1043cd53096d49bd8c6499f7c9ee0367(frontier, G, unvisited, __G_T_30792_stored_30800, __G_T_30792_stored_30897, __G_T_30792_stored_30927, __G_T_30792_stored_30957, __G_T_30792_stored_30988, _G_T_30792, _G_stored_30797, _G_stored_30881, _G_stored_30911, _G_stored_30941, _G_stored_30972, _frontier_30781, _frontier_alt_30805, _unvisited_alt_30821, _unvisited_in_dense_30824, H, W, bc_update, d, nS0, paths, upd, __frontier_30781_alt_30869, ___frontier_30781_alt_30869_nnz_count_30873, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(G, 1))
                        __frontier_30781_use_dense_30934 = glam_release!(__frontier_30781_use_dense_30934, glam_args)
                        ___frontier_30781_alt_30869_stored_30944 = glam_nnz(__frontier_30781_alt_30869, ___frontier_30781_alt_30869_nnz_count_30873, 0)
                        ___frontier_30781_alt_30869_stored_30945 = glam_nnz(__frontier_30781_alt_30869, ___frontier_30781_alt_30869_nnz_count_30873, 1)
                        ___frontier_30781_alt_30869_size_30946 = glam_size(__frontier_30781_alt_30869, 0)
                        ___frontier_30781_alt_30869_size_30947 = glam_size(__frontier_30781_alt_30869, 1)
                        __frontier_30781_use_dense_30934 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __frontier_30781_to_sparse_30948 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__G_T_30792_stored_30800, __G_T_30792_stored_30897, __G_T_30792_stored_30927, __G_T_30792_stored_30957, __G_T_30792_stored_30988, __frontier_30781_alt_30869, __frontier_30781_to_sparse_30948, __frontier_30781_use_dense_30934, _G_T_30792, _G_stored_30797, _G_stored_30881, _G_stored_30911, _G_stored_30941, _G_stored_30972, _frontier_30781, _frontier_alt_30805, _unvisited_alt_30821, _unvisited_in_dense_30824, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_d3b0ee4ab18d421691ce2b69fb675658(___frontier_30781_alt_30869_stored_30944, ___frontier_30781_alt_30869_stored_30945, ___frontier_30781_alt_30869_size_30946, ___frontier_30781_alt_30869_size_30947, __G_T_30792_stored_30800, __G_T_30792_stored_30897, __G_T_30792_stored_30927, __G_T_30792_stored_30957, __G_T_30792_stored_30988, __frontier_30781_alt_30869, _G_T_30792, _G_stored_30797, _G_stored_30881, _G_stored_30911, _G_stored_30941, _G_stored_30972, _frontier_30781, _frontier_alt_30805, _unvisited_alt_30821, _unvisited_in_dense_30824, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_30781_use_dense_30934, __frontier_30781_to_sparse_30948)
                        ___frontier_30781_alt_30869_size_30946 = glam_release!(___frontier_30781_alt_30869_size_30946, glam_args)
                        ___frontier_30781_alt_30869_size_30947 = glam_release!(___frontier_30781_alt_30869_size_30947, glam_args)
                        ___frontier_30781_alt_30869_stored_30944 = glam_release!(___frontier_30781_alt_30869_stored_30944, glam_args)
                        ___frontier_30781_alt_30869_stored_30945 = glam_release!(___frontier_30781_alt_30869_stored_30945, glam_args)
                        if __frontier_30781_to_sparse_30948[]
                            __frontier_30781_to_sparse_30948 = glam_release!(__frontier_30781_to_sparse_30948, glam_args)
                            _frontier_30781 = glam_release!(_frontier_30781, glam_args)
                            _frontier_30781 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_30781_alt_30869, 0), finch_size(__frontier_30781_alt_30869, 1), ))
                            (__G_T_30792_stored_30800, __G_T_30792_stored_30897, __G_T_30792_stored_30927, __G_T_30792_stored_30957, __G_T_30792_stored_30988, __frontier_30781_alt_30869, __frontier_30781_use_dense_30934, _G_T_30792, _G_stored_30797, _G_stored_30881, _G_stored_30911, _G_stored_30941, _G_stored_30972, _frontier_30781, _frontier_alt_30805, _unvisited_alt_30821, _unvisited_in_dense_30824, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_0a25c797f400434b8e73356752a1c268(__frontier_30781_alt_30869, __G_T_30792_stored_30800, __G_T_30792_stored_30897, __G_T_30792_stored_30927, __G_T_30792_stored_30957, __G_T_30792_stored_30988, __frontier_30781_use_dense_30934, _G_T_30792, _G_stored_30797, _G_stored_30881, _G_stored_30911, _G_stored_30941, _G_stored_30972, _frontier_alt_30805, _unvisited_alt_30821, _unvisited_in_dense_30824, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_30781, finch_size(__frontier_30781_alt_30869, 0), finch_size(__frontier_30781_alt_30869, 1))
                        else
                            __frontier_30781_to_sparse_30948 = glam_release!(__frontier_30781_to_sparse_30948, glam_args)
                        end
                    else
                        _frontier_30781 = glam_release!(_frontier_30781, glam_args)
                        _frontier_30781 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(frontier, 0), finch_size(G, 1), ))
                        (__G_T_30792_stored_30800, __G_T_30792_stored_30897, __G_T_30792_stored_30927, __G_T_30792_stored_30957, __G_T_30792_stored_30988, __frontier_30781_alt_30869, __frontier_30781_use_dense_30934, _G_T_30792, _G_stored_30797, _G_stored_30881, _G_stored_30911, _G_stored_30941, _G_stored_30972, _frontier_30781, _frontier_alt_30805, _unvisited_alt_30821, _unvisited_in_dense_30824, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_cd9005ec6ab04d90bd65e1a81d48a4af(frontier, G, unvisited, __G_T_30792_stored_30800, __G_T_30792_stored_30897, __G_T_30792_stored_30927, __G_T_30792_stored_30957, __G_T_30792_stored_30988, __frontier_30781_alt_30869, __frontier_30781_use_dense_30934, _G_T_30792, _G_stored_30797, _G_stored_30881, _G_stored_30911, _G_stored_30941, _G_stored_30972, _frontier_alt_30805, _unvisited_alt_30821, _unvisited_in_dense_30824, H, W, bc_update, d, nS0, paths, upd, _frontier_30781, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(G, 1))
                    end
                    __frontier_30781_in_dense_30872 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_30792_stored_30800, __G_T_30792_stored_30897, __G_T_30792_stored_30927, __G_T_30792_stored_30957, __G_T_30792_stored_30988, __frontier_30781_alt_30869, __frontier_30781_in_dense_30872, _G_T_30792, _G_stored_30797, _G_stored_30881, _G_stored_30911, _G_stored_30941, _G_stored_30972, _frontier_30781, _frontier_alt_30805, _unvisited_alt_30821, _unvisited_in_dense_30824, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_d56251daba0b479586067204ec2afbb6(__frontier_30781_use_dense_30934, __G_T_30792_stored_30800, __G_T_30792_stored_30897, __G_T_30792_stored_30927, __G_T_30792_stored_30957, __G_T_30792_stored_30988, __frontier_30781_alt_30869, _G_T_30792, _G_stored_30797, _G_stored_30881, _G_stored_30911, _G_stored_30941, _G_stored_30972, _frontier_30781, _frontier_alt_30805, _unvisited_alt_30821, _unvisited_in_dense_30824, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_30781_in_dense_30872)
                    __frontier_30781_use_dense_30934 = glam_release!(__frontier_30781_use_dense_30934, glam_args)
                else
                    _push_pull_condition_30804 = glam_release!(_push_pull_condition_30804, glam_args)
                    ___frontier_30781_alt_30869_size_30950 = glam_size(__frontier_30781_alt_30869, 0)
                    ___frontier_30781_alt_30869_size_30951 = glam_size(__frontier_30781_alt_30869, 1)
                    _frontier_stored_30952 = glam_dimension_size(frontier, 0)
                    _unvisited_stored_30953 = glam_nnz(unvisited, _unvisited_nnz_count_30825, 0)
                    __G_T_30792_size_30954 = glam_size(_G_T_30792, 0)
                    _unvisited_stored_30955 = glam_nnz(unvisited, _unvisited_nnz_count_30825, 1)
                    _frontier_stored_30956 = glam_dimension_size(frontier, 1)
                    _frontier_size_30958 = glam_size(frontier, 1)
                    __frontier_30781_est_30959 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    __frontier_30781_use_dense_30949 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_30792_stored_30800, __G_T_30792_stored_30897, __G_T_30792_stored_30927, __G_T_30792_stored_30957, __G_T_30792_stored_30988, __frontier_30781_alt_30869, __frontier_30781_use_dense_30949, _G_T_30792, _G_stored_30797, _G_stored_30881, _G_stored_30911, _G_stored_30941, _G_stored_30972, _frontier_30781, _frontier_alt_30805, _unvisited_alt_30821, _unvisited_in_dense_30824, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_4a47ab0beb27445c9c79fbf464c7ed96(_frontier_stored_30952, _unvisited_stored_30953, __G_T_30792_size_30954, _unvisited_stored_30955, _frontier_stored_30956, __G_T_30792_stored_30957, _frontier_size_30958, ___frontier_30781_alt_30869_size_30950, ___frontier_30781_alt_30869_size_30951, __G_T_30792_stored_30800, __G_T_30792_stored_30897, __G_T_30792_stored_30927, __G_T_30792_stored_30988, __frontier_30781_alt_30869, _G_T_30792, _G_stored_30797, _G_stored_30881, _G_stored_30911, _G_stored_30941, _G_stored_30972, _frontier_30781, _frontier_alt_30805, _unvisited_alt_30821, _unvisited_in_dense_30824, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_30781_est_30959, __frontier_30781_use_dense_30949)
                    ___frontier_30781_alt_30869_size_30950 = glam_release!(___frontier_30781_alt_30869_size_30950, glam_args)
                    ___frontier_30781_alt_30869_size_30951 = glam_release!(___frontier_30781_alt_30869_size_30951, glam_args)
                    __G_T_30792_size_30954 = glam_release!(__G_T_30792_size_30954, glam_args)
                    __frontier_30781_est_30959 = glam_release!(__frontier_30781_est_30959, glam_args)
                    _frontier_size_30958 = glam_release!(_frontier_size_30958, glam_args)
                    _frontier_stored_30952 = glam_release!(_frontier_stored_30952, glam_args)
                    _frontier_stored_30956 = glam_release!(_frontier_stored_30956, glam_args)
                    _unvisited_stored_30953 = glam_release!(_unvisited_stored_30953, glam_args)
                    _unvisited_stored_30955 = glam_release!(_unvisited_stored_30955, glam_args)
                    if __frontier_30781_use_dense_30949[]
                        ___frontier_30781_alt_30869_nnz_count_30873 = glam_release!(___frontier_30781_alt_30869_nnz_count_30873, glam_args)
                        __frontier_30781_alt_30869 = glam_release!(__frontier_30781_alt_30869, glam_args)
                        __frontier_30781_alt_30869 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(frontier, 0), finch_size(_G_T_30792, 0), ))
                        ___frontier_30781_alt_30869_nnz_count_30873 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        _short_circuit_36408 = Finch.ShortCircuitScalar{0.0, Float64}()
                        (__G_T_30792_stored_30800, __G_T_30792_stored_30897, __G_T_30792_stored_30927, __G_T_30792_stored_30957, __G_T_30792_stored_30988, __frontier_30781_alt_30869, _G_T_30792, _G_stored_30797, _G_stored_30881, _G_stored_30911, _G_stored_30941, _G_stored_30972, _frontier_30781, _frontier_alt_30805, _unvisited_alt_30821, _unvisited_in_dense_30824, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ___frontier_30781_alt_30869_nnz_count_30873, ) = kernel_5ac57cb0d6854688bc0d65054cf9f6f5(frontier, _G_T_30792, unvisited, __G_T_30792_stored_30800, __G_T_30792_stored_30897, __G_T_30792_stored_30927, __G_T_30792_stored_30957, __G_T_30792_stored_30988, _G_stored_30797, _G_stored_30881, _G_stored_30911, _G_stored_30941, _G_stored_30972, _frontier_30781, _frontier_alt_30805, _unvisited_alt_30821, _unvisited_in_dense_30824, G, H, W, bc_update, d, nS0, paths, upd, __frontier_30781_alt_30869, ___frontier_30781_alt_30869_nnz_count_30873, _short_circuit_36408, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(_G_T_30792, 0))
                        __frontier_30781_use_dense_30949 = glam_release!(__frontier_30781_use_dense_30949, glam_args)
                        _short_circuit_36408 = glam_release!(_short_circuit_36408, glam_args)
                        ___frontier_30781_alt_30869_stored_30960 = glam_nnz(__frontier_30781_alt_30869, ___frontier_30781_alt_30869_nnz_count_30873, 0)
                        ___frontier_30781_alt_30869_stored_30961 = glam_nnz(__frontier_30781_alt_30869, ___frontier_30781_alt_30869_nnz_count_30873, 1)
                        ___frontier_30781_alt_30869_size_30962 = glam_size(__frontier_30781_alt_30869, 0)
                        ___frontier_30781_alt_30869_size_30963 = glam_size(__frontier_30781_alt_30869, 1)
                        __frontier_30781_use_dense_30949 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __frontier_30781_to_sparse_30964 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__G_T_30792_stored_30800, __G_T_30792_stored_30897, __G_T_30792_stored_30927, __G_T_30792_stored_30957, __G_T_30792_stored_30988, __frontier_30781_alt_30869, __frontier_30781_to_sparse_30964, __frontier_30781_use_dense_30949, _G_T_30792, _G_stored_30797, _G_stored_30881, _G_stored_30911, _G_stored_30941, _G_stored_30972, _frontier_30781, _frontier_alt_30805, _unvisited_alt_30821, _unvisited_in_dense_30824, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_d3b0ee4ab18d421691ce2b69fb675658(___frontier_30781_alt_30869_stored_30960, ___frontier_30781_alt_30869_stored_30961, ___frontier_30781_alt_30869_size_30962, ___frontier_30781_alt_30869_size_30963, __G_T_30792_stored_30800, __G_T_30792_stored_30897, __G_T_30792_stored_30927, __G_T_30792_stored_30957, __G_T_30792_stored_30988, __frontier_30781_alt_30869, _G_T_30792, _G_stored_30797, _G_stored_30881, _G_stored_30911, _G_stored_30941, _G_stored_30972, _frontier_30781, _frontier_alt_30805, _unvisited_alt_30821, _unvisited_in_dense_30824, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_30781_use_dense_30949, __frontier_30781_to_sparse_30964)
                        ___frontier_30781_alt_30869_size_30962 = glam_release!(___frontier_30781_alt_30869_size_30962, glam_args)
                        ___frontier_30781_alt_30869_size_30963 = glam_release!(___frontier_30781_alt_30869_size_30963, glam_args)
                        ___frontier_30781_alt_30869_stored_30960 = glam_release!(___frontier_30781_alt_30869_stored_30960, glam_args)
                        ___frontier_30781_alt_30869_stored_30961 = glam_release!(___frontier_30781_alt_30869_stored_30961, glam_args)
                        if __frontier_30781_to_sparse_30964[]
                            __frontier_30781_to_sparse_30964 = glam_release!(__frontier_30781_to_sparse_30964, glam_args)
                            _frontier_30781 = glam_release!(_frontier_30781, glam_args)
                            _frontier_30781 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_30781_alt_30869, 0), finch_size(__frontier_30781_alt_30869, 1), ))
                            (__G_T_30792_stored_30800, __G_T_30792_stored_30897, __G_T_30792_stored_30927, __G_T_30792_stored_30957, __G_T_30792_stored_30988, __frontier_30781_alt_30869, __frontier_30781_use_dense_30949, _G_T_30792, _G_stored_30797, _G_stored_30881, _G_stored_30911, _G_stored_30941, _G_stored_30972, _frontier_30781, _frontier_alt_30805, _unvisited_alt_30821, _unvisited_in_dense_30824, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_0a25c797f400434b8e73356752a1c268(__frontier_30781_alt_30869, __G_T_30792_stored_30800, __G_T_30792_stored_30897, __G_T_30792_stored_30927, __G_T_30792_stored_30957, __G_T_30792_stored_30988, __frontier_30781_use_dense_30949, _G_T_30792, _G_stored_30797, _G_stored_30881, _G_stored_30911, _G_stored_30941, _G_stored_30972, _frontier_alt_30805, _unvisited_alt_30821, _unvisited_in_dense_30824, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_30781, finch_size(__frontier_30781_alt_30869, 0), finch_size(__frontier_30781_alt_30869, 1))
                        else
                            __frontier_30781_to_sparse_30964 = glam_release!(__frontier_30781_to_sparse_30964, glam_args)
                        end
                    else
                        _frontier_30781 = glam_release!(_frontier_30781, glam_args)
                        _frontier_30781 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(frontier, 0), finch_size(_G_T_30792, 0), ))
                        _short_circuit_36495 = Finch.ShortCircuitScalar{0.0, Float64}()
                        (__G_T_30792_stored_30800, __G_T_30792_stored_30897, __G_T_30792_stored_30927, __G_T_30792_stored_30957, __G_T_30792_stored_30988, __frontier_30781_alt_30869, __frontier_30781_use_dense_30949, _G_T_30792, _G_stored_30797, _G_stored_30881, _G_stored_30911, _G_stored_30941, _G_stored_30972, _frontier_30781, _frontier_alt_30805, _unvisited_alt_30821, _unvisited_in_dense_30824, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_62e024022a7f41b0a175e5e9d1e9be22(frontier, _G_T_30792, unvisited, __G_T_30792_stored_30800, __G_T_30792_stored_30897, __G_T_30792_stored_30927, __G_T_30792_stored_30957, __G_T_30792_stored_30988, __frontier_30781_alt_30869, __frontier_30781_use_dense_30949, _G_stored_30797, _G_stored_30881, _G_stored_30911, _G_stored_30941, _G_stored_30972, _frontier_alt_30805, _unvisited_alt_30821, _unvisited_in_dense_30824, G, H, W, bc_update, d, nS0, paths, upd, _frontier_30781, _short_circuit_36495, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(_G_T_30792, 0))
                        _short_circuit_36495 = glam_release!(_short_circuit_36495, glam_args)
                    end
                    __frontier_30781_in_dense_30872 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_30792_stored_30800, __G_T_30792_stored_30897, __G_T_30792_stored_30927, __G_T_30792_stored_30957, __G_T_30792_stored_30988, __frontier_30781_alt_30869, __frontier_30781_in_dense_30872, _G_T_30792, _G_stored_30797, _G_stored_30881, _G_stored_30911, _G_stored_30941, _G_stored_30972, _frontier_30781, _frontier_alt_30805, _unvisited_alt_30821, _unvisited_in_dense_30824, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_d56251daba0b479586067204ec2afbb6(__frontier_30781_use_dense_30949, __G_T_30792_stored_30800, __G_T_30792_stored_30897, __G_T_30792_stored_30927, __G_T_30792_stored_30957, __G_T_30792_stored_30988, __frontier_30781_alt_30869, _G_T_30792, _G_stored_30797, _G_stored_30881, _G_stored_30911, _G_stored_30941, _G_stored_30972, _frontier_30781, _frontier_alt_30805, _unvisited_alt_30821, _unvisited_in_dense_30824, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_30781_in_dense_30872)
                    __frontier_30781_use_dense_30949 = glam_release!(__frontier_30781_use_dense_30949, glam_args)
                end
            else
                _unvisited_use_dense_30847 = glam_release!(_unvisited_use_dense_30847, glam_args)
                _unvisited_stored_30794 = glam_dimension_size(_unvisited_alt_30821, 0)
                _frontier_stored_30795 = glam_dimension_size(frontier, 1)
                _G_size_30796 = glam_size(G, 0)
                _unvisited_stored_30798 = glam_dimension_size(_unvisited_alt_30821, 1)
                __G_T_30792_size_30799 = glam_size(_G_T_30792, 0)
                _frontier_size_30801 = glam_size(frontier, 1)
                _push_pull_cost_30802 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _push_pull_cost_30803 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _push_pull_condition_30804 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_30792_stored_30800, __G_T_30792_stored_30897, __G_T_30792_stored_30927, __G_T_30792_stored_30957, __G_T_30792_stored_30988, __frontier_30781_alt_30869, _G_T_30792, _G_stored_30797, _G_stored_30881, _G_stored_30911, _G_stored_30941, _G_stored_30972, _frontier_30781, _frontier_alt_30805, _push_pull_condition_30804, _unvisited_alt_30821, _unvisited_in_dense_30824, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_c4dee1ff82954fadb233df6cd7761938(_frontier_stored_30793, _unvisited_stored_30794, _frontier_stored_30795, _G_size_30796, _G_stored_30797, _unvisited_stored_30798, __G_T_30792_size_30799, __G_T_30792_stored_30800, _frontier_size_30801, __G_T_30792_stored_30897, __G_T_30792_stored_30927, __G_T_30792_stored_30957, __G_T_30792_stored_30988, __frontier_30781_alt_30869, _G_T_30792, _G_stored_30881, _G_stored_30911, _G_stored_30941, _G_stored_30972, _frontier_30781, _frontier_alt_30805, _unvisited_alt_30821, _unvisited_in_dense_30824, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _push_pull_cost_30802, _push_pull_cost_30803, _push_pull_condition_30804)
                __G_T_30792_size_30799 = glam_release!(__G_T_30792_size_30799, glam_args)
                _G_size_30796 = glam_release!(_G_size_30796, glam_args)
                _frontier_size_30801 = glam_release!(_frontier_size_30801, glam_args)
                _frontier_stored_30793 = glam_release!(_frontier_stored_30793, glam_args)
                _frontier_stored_30795 = glam_release!(_frontier_stored_30795, glam_args)
                _push_pull_cost_30802 = glam_release!(_push_pull_cost_30802, glam_args)
                _push_pull_cost_30803 = glam_release!(_push_pull_cost_30803, glam_args)
                _unvisited_stored_30794 = glam_release!(_unvisited_stored_30794, glam_args)
                _unvisited_stored_30798 = glam_release!(_unvisited_stored_30798, glam_args)
                if _push_pull_condition_30804[]
                    _push_pull_condition_30804 = glam_release!(_push_pull_condition_30804, glam_args)
                    ___frontier_30781_alt_30869_size_30966 = glam_size(__frontier_30781_alt_30869, 0)
                    ___frontier_30781_alt_30869_size_30967 = glam_size(__frontier_30781_alt_30869, 1)
                    _frontier_stored_30968 = glam_dimension_size(frontier, 0)
                    __unvisited_alt_30821_size_30969 = glam_size(_unvisited_alt_30821, 0)
                    _frontier_stored_30970 = glam_dimension_size(frontier, 1)
                    _G_size_30971 = glam_size(G, 0)
                    __unvisited_alt_30821_stored_30973 = glam_dimension_size(_unvisited_alt_30821, 1)
                    __frontier_30781_est_30974 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    __frontier_30781_use_dense_30965 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_30792_stored_30800, __G_T_30792_stored_30897, __G_T_30792_stored_30927, __G_T_30792_stored_30957, __G_T_30792_stored_30988, __frontier_30781_alt_30869, __frontier_30781_use_dense_30965, _G_T_30792, _G_stored_30797, _G_stored_30881, _G_stored_30911, _G_stored_30941, _G_stored_30972, _frontier_30781, _frontier_alt_30805, _unvisited_alt_30821, _unvisited_in_dense_30824, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_c31e51ec9837421bb0217758d2c53f76(_frontier_stored_30968, __unvisited_alt_30821_size_30969, _frontier_stored_30970, _G_size_30971, _G_stored_30972, __unvisited_alt_30821_stored_30973, ___frontier_30781_alt_30869_size_30966, ___frontier_30781_alt_30869_size_30967, __G_T_30792_stored_30800, __G_T_30792_stored_30897, __G_T_30792_stored_30927, __G_T_30792_stored_30957, __G_T_30792_stored_30988, __frontier_30781_alt_30869, _G_T_30792, _G_stored_30797, _G_stored_30881, _G_stored_30911, _G_stored_30941, _frontier_30781, _frontier_alt_30805, _unvisited_alt_30821, _unvisited_in_dense_30824, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_30781_est_30974, __frontier_30781_use_dense_30965)
                    ___frontier_30781_alt_30869_size_30966 = glam_release!(___frontier_30781_alt_30869_size_30966, glam_args)
                    ___frontier_30781_alt_30869_size_30967 = glam_release!(___frontier_30781_alt_30869_size_30967, glam_args)
                    __frontier_30781_est_30974 = glam_release!(__frontier_30781_est_30974, glam_args)
                    __unvisited_alt_30821_size_30969 = glam_release!(__unvisited_alt_30821_size_30969, glam_args)
                    __unvisited_alt_30821_stored_30973 = glam_release!(__unvisited_alt_30821_stored_30973, glam_args)
                    _G_size_30971 = glam_release!(_G_size_30971, glam_args)
                    _frontier_stored_30968 = glam_release!(_frontier_stored_30968, glam_args)
                    _frontier_stored_30970 = glam_release!(_frontier_stored_30970, glam_args)
                    if __frontier_30781_use_dense_30965[]
                        ___frontier_30781_alt_30869_nnz_count_30873 = glam_release!(___frontier_30781_alt_30869_nnz_count_30873, glam_args)
                        __frontier_30781_alt_30869 = glam_release!(__frontier_30781_alt_30869, glam_args)
                        __frontier_30781_alt_30869 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(frontier, 0), finch_size(G, 1), ))
                        ___frontier_30781_alt_30869_nnz_count_30873 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (__G_T_30792_stored_30800, __G_T_30792_stored_30897, __G_T_30792_stored_30927, __G_T_30792_stored_30957, __G_T_30792_stored_30988, __frontier_30781_alt_30869, _G_T_30792, _G_stored_30797, _G_stored_30881, _G_stored_30911, _G_stored_30941, _G_stored_30972, _frontier_30781, _frontier_alt_30805, _unvisited_alt_30821, _unvisited_in_dense_30824, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ___frontier_30781_alt_30869_nnz_count_30873, ) = kernel_a7c16bf7ac4b44cc993167074c6e623d(frontier, G, _unvisited_alt_30821, __G_T_30792_stored_30800, __G_T_30792_stored_30897, __G_T_30792_stored_30927, __G_T_30792_stored_30957, __G_T_30792_stored_30988, _G_T_30792, _G_stored_30797, _G_stored_30881, _G_stored_30911, _G_stored_30941, _G_stored_30972, _frontier_30781, _frontier_alt_30805, _unvisited_in_dense_30824, H, W, bc_update, d, nS0, paths, unvisited, upd, __frontier_30781_alt_30869, ___frontier_30781_alt_30869_nnz_count_30873, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(G, 1))
                        __frontier_30781_use_dense_30965 = glam_release!(__frontier_30781_use_dense_30965, glam_args)
                        ___frontier_30781_alt_30869_stored_30975 = glam_nnz(__frontier_30781_alt_30869, ___frontier_30781_alt_30869_nnz_count_30873, 0)
                        ___frontier_30781_alt_30869_stored_30976 = glam_nnz(__frontier_30781_alt_30869, ___frontier_30781_alt_30869_nnz_count_30873, 1)
                        ___frontier_30781_alt_30869_size_30977 = glam_size(__frontier_30781_alt_30869, 0)
                        ___frontier_30781_alt_30869_size_30978 = glam_size(__frontier_30781_alt_30869, 1)
                        __frontier_30781_use_dense_30965 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __frontier_30781_to_sparse_30979 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__G_T_30792_stored_30800, __G_T_30792_stored_30897, __G_T_30792_stored_30927, __G_T_30792_stored_30957, __G_T_30792_stored_30988, __frontier_30781_alt_30869, __frontier_30781_to_sparse_30979, __frontier_30781_use_dense_30965, _G_T_30792, _G_stored_30797, _G_stored_30881, _G_stored_30911, _G_stored_30941, _G_stored_30972, _frontier_30781, _frontier_alt_30805, _unvisited_alt_30821, _unvisited_in_dense_30824, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_d3b0ee4ab18d421691ce2b69fb675658(___frontier_30781_alt_30869_stored_30975, ___frontier_30781_alt_30869_stored_30976, ___frontier_30781_alt_30869_size_30977, ___frontier_30781_alt_30869_size_30978, __G_T_30792_stored_30800, __G_T_30792_stored_30897, __G_T_30792_stored_30927, __G_T_30792_stored_30957, __G_T_30792_stored_30988, __frontier_30781_alt_30869, _G_T_30792, _G_stored_30797, _G_stored_30881, _G_stored_30911, _G_stored_30941, _G_stored_30972, _frontier_30781, _frontier_alt_30805, _unvisited_alt_30821, _unvisited_in_dense_30824, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_30781_use_dense_30965, __frontier_30781_to_sparse_30979)
                        ___frontier_30781_alt_30869_size_30977 = glam_release!(___frontier_30781_alt_30869_size_30977, glam_args)
                        ___frontier_30781_alt_30869_size_30978 = glam_release!(___frontier_30781_alt_30869_size_30978, glam_args)
                        ___frontier_30781_alt_30869_stored_30975 = glam_release!(___frontier_30781_alt_30869_stored_30975, glam_args)
                        ___frontier_30781_alt_30869_stored_30976 = glam_release!(___frontier_30781_alt_30869_stored_30976, glam_args)
                        if __frontier_30781_to_sparse_30979[]
                            __frontier_30781_to_sparse_30979 = glam_release!(__frontier_30781_to_sparse_30979, glam_args)
                            _frontier_30781 = glam_release!(_frontier_30781, glam_args)
                            _frontier_30781 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_30781_alt_30869, 0), finch_size(__frontier_30781_alt_30869, 1), ))
                            (__G_T_30792_stored_30800, __G_T_30792_stored_30897, __G_T_30792_stored_30927, __G_T_30792_stored_30957, __G_T_30792_stored_30988, __frontier_30781_alt_30869, __frontier_30781_use_dense_30965, _G_T_30792, _G_stored_30797, _G_stored_30881, _G_stored_30911, _G_stored_30941, _G_stored_30972, _frontier_30781, _frontier_alt_30805, _unvisited_alt_30821, _unvisited_in_dense_30824, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_0a25c797f400434b8e73356752a1c268(__frontier_30781_alt_30869, __G_T_30792_stored_30800, __G_T_30792_stored_30897, __G_T_30792_stored_30927, __G_T_30792_stored_30957, __G_T_30792_stored_30988, __frontier_30781_use_dense_30965, _G_T_30792, _G_stored_30797, _G_stored_30881, _G_stored_30911, _G_stored_30941, _G_stored_30972, _frontier_alt_30805, _unvisited_alt_30821, _unvisited_in_dense_30824, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_30781, finch_size(__frontier_30781_alt_30869, 0), finch_size(__frontier_30781_alt_30869, 1))
                        else
                            __frontier_30781_to_sparse_30979 = glam_release!(__frontier_30781_to_sparse_30979, glam_args)
                        end
                    else
                        _frontier_30781 = glam_release!(_frontier_30781, glam_args)
                        _frontier_30781 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(frontier, 0), finch_size(G, 1), ))
                        (__G_T_30792_stored_30800, __G_T_30792_stored_30897, __G_T_30792_stored_30927, __G_T_30792_stored_30957, __G_T_30792_stored_30988, __frontier_30781_alt_30869, __frontier_30781_use_dense_30965, _G_T_30792, _G_stored_30797, _G_stored_30881, _G_stored_30911, _G_stored_30941, _G_stored_30972, _frontier_30781, _frontier_alt_30805, _unvisited_alt_30821, _unvisited_in_dense_30824, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_89bc093d71444c28b1232ec7a48dba95(frontier, G, _unvisited_alt_30821, __G_T_30792_stored_30800, __G_T_30792_stored_30897, __G_T_30792_stored_30927, __G_T_30792_stored_30957, __G_T_30792_stored_30988, __frontier_30781_alt_30869, __frontier_30781_use_dense_30965, _G_T_30792, _G_stored_30797, _G_stored_30881, _G_stored_30911, _G_stored_30941, _G_stored_30972, _frontier_alt_30805, _unvisited_in_dense_30824, H, W, bc_update, d, nS0, paths, unvisited, upd, _frontier_30781, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(G, 1))
                    end
                    __frontier_30781_in_dense_30872 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_30792_stored_30800, __G_T_30792_stored_30897, __G_T_30792_stored_30927, __G_T_30792_stored_30957, __G_T_30792_stored_30988, __frontier_30781_alt_30869, __frontier_30781_in_dense_30872, _G_T_30792, _G_stored_30797, _G_stored_30881, _G_stored_30911, _G_stored_30941, _G_stored_30972, _frontier_30781, _frontier_alt_30805, _unvisited_alt_30821, _unvisited_in_dense_30824, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_d56251daba0b479586067204ec2afbb6(__frontier_30781_use_dense_30965, __G_T_30792_stored_30800, __G_T_30792_stored_30897, __G_T_30792_stored_30927, __G_T_30792_stored_30957, __G_T_30792_stored_30988, __frontier_30781_alt_30869, _G_T_30792, _G_stored_30797, _G_stored_30881, _G_stored_30911, _G_stored_30941, _G_stored_30972, _frontier_30781, _frontier_alt_30805, _unvisited_alt_30821, _unvisited_in_dense_30824, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_30781_in_dense_30872)
                    __frontier_30781_use_dense_30965 = glam_release!(__frontier_30781_use_dense_30965, glam_args)
                else
                    _push_pull_condition_30804 = glam_release!(_push_pull_condition_30804, glam_args)
                    ___frontier_30781_alt_30869_size_30981 = glam_size(__frontier_30781_alt_30869, 0)
                    ___frontier_30781_alt_30869_size_30982 = glam_size(__frontier_30781_alt_30869, 1)
                    _frontier_stored_30983 = glam_dimension_size(frontier, 0)
                    __unvisited_alt_30821_size_30984 = glam_size(_unvisited_alt_30821, 0)
                    __G_T_30792_size_30985 = glam_size(_G_T_30792, 0)
                    __unvisited_alt_30821_stored_30986 = glam_dimension_size(_unvisited_alt_30821, 1)
                    _frontier_stored_30987 = glam_dimension_size(frontier, 1)
                    _frontier_size_30989 = glam_size(frontier, 1)
                    __frontier_30781_est_30990 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    __frontier_30781_use_dense_30980 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_30792_stored_30800, __G_T_30792_stored_30897, __G_T_30792_stored_30927, __G_T_30792_stored_30957, __G_T_30792_stored_30988, __frontier_30781_alt_30869, __frontier_30781_use_dense_30980, _G_T_30792, _G_stored_30797, _G_stored_30881, _G_stored_30911, _G_stored_30941, _G_stored_30972, _frontier_30781, _frontier_alt_30805, _unvisited_alt_30821, _unvisited_in_dense_30824, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_fe008facf7e94629aecbb35a235364a5(_frontier_stored_30983, __unvisited_alt_30821_size_30984, __G_T_30792_size_30985, __unvisited_alt_30821_stored_30986, _frontier_stored_30987, __G_T_30792_stored_30988, _frontier_size_30989, ___frontier_30781_alt_30869_size_30981, ___frontier_30781_alt_30869_size_30982, __G_T_30792_stored_30800, __G_T_30792_stored_30897, __G_T_30792_stored_30927, __G_T_30792_stored_30957, __frontier_30781_alt_30869, _G_T_30792, _G_stored_30797, _G_stored_30881, _G_stored_30911, _G_stored_30941, _G_stored_30972, _frontier_30781, _frontier_alt_30805, _unvisited_alt_30821, _unvisited_in_dense_30824, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_30781_est_30990, __frontier_30781_use_dense_30980)
                    ___frontier_30781_alt_30869_size_30981 = glam_release!(___frontier_30781_alt_30869_size_30981, glam_args)
                    ___frontier_30781_alt_30869_size_30982 = glam_release!(___frontier_30781_alt_30869_size_30982, glam_args)
                    __G_T_30792_size_30985 = glam_release!(__G_T_30792_size_30985, glam_args)
                    __frontier_30781_est_30990 = glam_release!(__frontier_30781_est_30990, glam_args)
                    __unvisited_alt_30821_size_30984 = glam_release!(__unvisited_alt_30821_size_30984, glam_args)
                    __unvisited_alt_30821_stored_30986 = glam_release!(__unvisited_alt_30821_stored_30986, glam_args)
                    _frontier_size_30989 = glam_release!(_frontier_size_30989, glam_args)
                    _frontier_stored_30983 = glam_release!(_frontier_stored_30983, glam_args)
                    _frontier_stored_30987 = glam_release!(_frontier_stored_30987, glam_args)
                    if __frontier_30781_use_dense_30980[]
                        ___frontier_30781_alt_30869_nnz_count_30873 = glam_release!(___frontier_30781_alt_30869_nnz_count_30873, glam_args)
                        __frontier_30781_alt_30869 = glam_release!(__frontier_30781_alt_30869, glam_args)
                        __frontier_30781_alt_30869 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(frontier, 0), finch_size(_G_T_30792, 0), ))
                        ___frontier_30781_alt_30869_nnz_count_30873 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        _short_circuit_37561 = Finch.ShortCircuitScalar{0.0, Float64}()
                        (__G_T_30792_stored_30800, __G_T_30792_stored_30897, __G_T_30792_stored_30927, __G_T_30792_stored_30957, __G_T_30792_stored_30988, __frontier_30781_alt_30869, _G_T_30792, _G_stored_30797, _G_stored_30881, _G_stored_30911, _G_stored_30941, _G_stored_30972, _frontier_30781, _frontier_alt_30805, _unvisited_alt_30821, _unvisited_in_dense_30824, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ___frontier_30781_alt_30869_nnz_count_30873, ) = kernel_8cc1d629b3e64ba59d365bd791ee7187(frontier, _G_T_30792, _unvisited_alt_30821, __G_T_30792_stored_30800, __G_T_30792_stored_30897, __G_T_30792_stored_30927, __G_T_30792_stored_30957, __G_T_30792_stored_30988, _G_stored_30797, _G_stored_30881, _G_stored_30911, _G_stored_30941, _G_stored_30972, _frontier_30781, _frontier_alt_30805, _unvisited_in_dense_30824, G, H, W, bc_update, d, nS0, paths, unvisited, upd, __frontier_30781_alt_30869, ___frontier_30781_alt_30869_nnz_count_30873, _short_circuit_37561, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(_G_T_30792, 0))
                        __frontier_30781_use_dense_30980 = glam_release!(__frontier_30781_use_dense_30980, glam_args)
                        _short_circuit_37561 = glam_release!(_short_circuit_37561, glam_args)
                        ___frontier_30781_alt_30869_stored_30991 = glam_nnz(__frontier_30781_alt_30869, ___frontier_30781_alt_30869_nnz_count_30873, 0)
                        ___frontier_30781_alt_30869_stored_30992 = glam_nnz(__frontier_30781_alt_30869, ___frontier_30781_alt_30869_nnz_count_30873, 1)
                        ___frontier_30781_alt_30869_size_30993 = glam_size(__frontier_30781_alt_30869, 0)
                        ___frontier_30781_alt_30869_size_30994 = glam_size(__frontier_30781_alt_30869, 1)
                        __frontier_30781_use_dense_30980 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __frontier_30781_to_sparse_30995 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__G_T_30792_stored_30800, __G_T_30792_stored_30897, __G_T_30792_stored_30927, __G_T_30792_stored_30957, __G_T_30792_stored_30988, __frontier_30781_alt_30869, __frontier_30781_to_sparse_30995, __frontier_30781_use_dense_30980, _G_T_30792, _G_stored_30797, _G_stored_30881, _G_stored_30911, _G_stored_30941, _G_stored_30972, _frontier_30781, _frontier_alt_30805, _unvisited_alt_30821, _unvisited_in_dense_30824, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_d3b0ee4ab18d421691ce2b69fb675658(___frontier_30781_alt_30869_stored_30991, ___frontier_30781_alt_30869_stored_30992, ___frontier_30781_alt_30869_size_30993, ___frontier_30781_alt_30869_size_30994, __G_T_30792_stored_30800, __G_T_30792_stored_30897, __G_T_30792_stored_30927, __G_T_30792_stored_30957, __G_T_30792_stored_30988, __frontier_30781_alt_30869, _G_T_30792, _G_stored_30797, _G_stored_30881, _G_stored_30911, _G_stored_30941, _G_stored_30972, _frontier_30781, _frontier_alt_30805, _unvisited_alt_30821, _unvisited_in_dense_30824, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_30781_use_dense_30980, __frontier_30781_to_sparse_30995)
                        ___frontier_30781_alt_30869_size_30993 = glam_release!(___frontier_30781_alt_30869_size_30993, glam_args)
                        ___frontier_30781_alt_30869_size_30994 = glam_release!(___frontier_30781_alt_30869_size_30994, glam_args)
                        ___frontier_30781_alt_30869_stored_30991 = glam_release!(___frontier_30781_alt_30869_stored_30991, glam_args)
                        ___frontier_30781_alt_30869_stored_30992 = glam_release!(___frontier_30781_alt_30869_stored_30992, glam_args)
                        if __frontier_30781_to_sparse_30995[]
                            __frontier_30781_to_sparse_30995 = glam_release!(__frontier_30781_to_sparse_30995, glam_args)
                            _frontier_30781 = glam_release!(_frontier_30781, glam_args)
                            _frontier_30781 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_30781_alt_30869, 0), finch_size(__frontier_30781_alt_30869, 1), ))
                            (__G_T_30792_stored_30800, __G_T_30792_stored_30897, __G_T_30792_stored_30927, __G_T_30792_stored_30957, __G_T_30792_stored_30988, __frontier_30781_alt_30869, __frontier_30781_use_dense_30980, _G_T_30792, _G_stored_30797, _G_stored_30881, _G_stored_30911, _G_stored_30941, _G_stored_30972, _frontier_30781, _frontier_alt_30805, _unvisited_alt_30821, _unvisited_in_dense_30824, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_0a25c797f400434b8e73356752a1c268(__frontier_30781_alt_30869, __G_T_30792_stored_30800, __G_T_30792_stored_30897, __G_T_30792_stored_30927, __G_T_30792_stored_30957, __G_T_30792_stored_30988, __frontier_30781_use_dense_30980, _G_T_30792, _G_stored_30797, _G_stored_30881, _G_stored_30911, _G_stored_30941, _G_stored_30972, _frontier_alt_30805, _unvisited_alt_30821, _unvisited_in_dense_30824, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_30781, finch_size(__frontier_30781_alt_30869, 0), finch_size(__frontier_30781_alt_30869, 1))
                        else
                            __frontier_30781_to_sparse_30995 = glam_release!(__frontier_30781_to_sparse_30995, glam_args)
                        end
                    else
                        _frontier_30781 = glam_release!(_frontier_30781, glam_args)
                        _frontier_30781 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(frontier, 0), finch_size(_G_T_30792, 0), ))
                        _short_circuit_37648 = Finch.ShortCircuitScalar{0.0, Float64}()
                        (__G_T_30792_stored_30800, __G_T_30792_stored_30897, __G_T_30792_stored_30927, __G_T_30792_stored_30957, __G_T_30792_stored_30988, __frontier_30781_alt_30869, __frontier_30781_use_dense_30980, _G_T_30792, _G_stored_30797, _G_stored_30881, _G_stored_30911, _G_stored_30941, _G_stored_30972, _frontier_30781, _frontier_alt_30805, _unvisited_alt_30821, _unvisited_in_dense_30824, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_8f30d487d8714caab9b3b6b6fe77ba47(frontier, _G_T_30792, _unvisited_alt_30821, __G_T_30792_stored_30800, __G_T_30792_stored_30897, __G_T_30792_stored_30927, __G_T_30792_stored_30957, __G_T_30792_stored_30988, __frontier_30781_alt_30869, __frontier_30781_use_dense_30980, _G_stored_30797, _G_stored_30881, _G_stored_30911, _G_stored_30941, _G_stored_30972, _frontier_alt_30805, _unvisited_in_dense_30824, G, H, W, bc_update, d, nS0, paths, unvisited, upd, _frontier_30781, _short_circuit_37648, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(_G_T_30792, 0))
                        _short_circuit_37648 = glam_release!(_short_circuit_37648, glam_args)
                    end
                    __frontier_30781_in_dense_30872 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_30792_stored_30800, __G_T_30792_stored_30897, __G_T_30792_stored_30927, __G_T_30792_stored_30957, __G_T_30792_stored_30988, __frontier_30781_alt_30869, __frontier_30781_in_dense_30872, _G_T_30792, _G_stored_30797, _G_stored_30881, _G_stored_30911, _G_stored_30941, _G_stored_30972, _frontier_30781, _frontier_alt_30805, _unvisited_alt_30821, _unvisited_in_dense_30824, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_d56251daba0b479586067204ec2afbb6(__frontier_30781_use_dense_30980, __G_T_30792_stored_30800, __G_T_30792_stored_30897, __G_T_30792_stored_30927, __G_T_30792_stored_30957, __G_T_30792_stored_30988, __frontier_30781_alt_30869, _G_T_30792, _G_stored_30797, _G_stored_30881, _G_stored_30911, _G_stored_30941, _G_stored_30972, _frontier_30781, _frontier_alt_30805, _unvisited_alt_30821, _unvisited_in_dense_30824, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_30781_in_dense_30872)
                    __frontier_30781_use_dense_30980 = glam_release!(__frontier_30781_use_dense_30980, glam_args)
                end
            end
        end
        __frontier_alt_30805_size_30811 = glam_size(_frontier_alt_30805, 0)
        __frontier_alt_30805_size_30812 = glam_size(_frontier_alt_30805, 1)
        if __frontier_30781_in_dense_30872[]
            __frontier_30781_stored_30813 = glam_nnz(__frontier_30781_alt_30869, ___frontier_30781_alt_30869_nnz_count_30873, 0)
            __frontier_30781_stored_30814 = glam_nnz(__frontier_30781_alt_30869, ___frontier_30781_alt_30869_nnz_count_30873, 1)
            _frontier_est_30815 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _frontier_use_dense_30810 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__G_T_30792_stored_30800, __G_T_30792_stored_30897, __G_T_30792_stored_30927, __G_T_30792_stored_30957, __G_T_30792_stored_30988, __frontier_30781_alt_30869, __frontier_30781_in_dense_30872, _G_T_30792, _G_stored_30797, _G_stored_30881, _G_stored_30911, _G_stored_30941, _G_stored_30972, _frontier_30781, _frontier_alt_30805, _frontier_use_dense_30810, _unvisited_alt_30821, _unvisited_in_dense_30824, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_26e861ff06cf4db5acb933d0c08b0d64(__frontier_30781_stored_30813, __frontier_30781_stored_30814, __frontier_alt_30805_size_30811, __frontier_alt_30805_size_30812, __G_T_30792_stored_30800, __G_T_30792_stored_30897, __G_T_30792_stored_30927, __G_T_30792_stored_30957, __G_T_30792_stored_30988, __frontier_30781_alt_30869, __frontier_30781_in_dense_30872, _G_T_30792, _G_stored_30797, _G_stored_30881, _G_stored_30911, _G_stored_30941, _G_stored_30972, _frontier_30781, _frontier_alt_30805, _unvisited_alt_30821, _unvisited_in_dense_30824, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_est_30815, _frontier_use_dense_30810)
            __frontier_30781_stored_30813 = glam_release!(__frontier_30781_stored_30813, glam_args)
            __frontier_30781_stored_30814 = glam_release!(__frontier_30781_stored_30814, glam_args)
            __frontier_alt_30805_size_30811 = glam_release!(__frontier_alt_30805_size_30811, glam_args)
            __frontier_alt_30805_size_30812 = glam_release!(__frontier_alt_30805_size_30812, glam_args)
            _frontier_est_30815 = glam_release!(_frontier_est_30815, glam_args)
            if _frontier_use_dense_30810[]
                __frontier_alt_30805_nnz_count_30809 = glam_release!(__frontier_alt_30805_nnz_count_30809, glam_args)
                _frontier_alt_30805 = glam_release!(_frontier_alt_30805, glam_args)
                _frontier_alt_30805 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__frontier_30781_alt_30869, 0), finch_size(__frontier_30781_alt_30869, 1), ))
                __frontier_alt_30805_nnz_count_30809 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__G_T_30792_stored_30800, __G_T_30792_stored_30897, __G_T_30792_stored_30927, __G_T_30792_stored_30957, __G_T_30792_stored_30988, __frontier_30781_alt_30869, __frontier_30781_in_dense_30872, _G_T_30792, _G_stored_30797, _G_stored_30881, _G_stored_30911, _G_stored_30941, _G_stored_30972, _frontier_30781, _frontier_alt_30805, _unvisited_alt_30821, _unvisited_in_dense_30824, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_alt_30805_nnz_count_30809, ) = kernel_881d9abff6f842b1a90d25ee0b66f21e(__frontier_30781_alt_30869, __G_T_30792_stored_30800, __G_T_30792_stored_30897, __G_T_30792_stored_30927, __G_T_30792_stored_30957, __G_T_30792_stored_30988, __frontier_30781_in_dense_30872, _G_T_30792, _G_stored_30797, _G_stored_30881, _G_stored_30911, _G_stored_30941, _G_stored_30972, _frontier_30781, _unvisited_alt_30821, _unvisited_in_dense_30824, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_alt_30805, __frontier_alt_30805_nnz_count_30809, finch_size(__frontier_30781_alt_30869, 0), finch_size(__frontier_30781_alt_30869, 1))
                _frontier_use_dense_30810 = glam_release!(_frontier_use_dense_30810, glam_args)
                __frontier_alt_30805_stored_30816 = glam_nnz(_frontier_alt_30805, __frontier_alt_30805_nnz_count_30809, 0)
                __frontier_alt_30805_stored_30817 = glam_nnz(_frontier_alt_30805, __frontier_alt_30805_nnz_count_30809, 1)
                __frontier_alt_30805_size_30818 = glam_size(_frontier_alt_30805, 0)
                __frontier_alt_30805_size_30819 = glam_size(_frontier_alt_30805, 1)
                _frontier_use_dense_30810 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _frontier_to_sparse_30820 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_30792_stored_30800, __G_T_30792_stored_30897, __G_T_30792_stored_30927, __G_T_30792_stored_30957, __G_T_30792_stored_30988, __frontier_30781_alt_30869, __frontier_30781_in_dense_30872, _G_T_30792, _G_stored_30797, _G_stored_30881, _G_stored_30911, _G_stored_30941, _G_stored_30972, _frontier_30781, _frontier_alt_30805, _frontier_to_sparse_30820, _frontier_use_dense_30810, _unvisited_alt_30821, _unvisited_in_dense_30824, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_faf7c35c37924bd09bfc19b34fa8203b(__frontier_alt_30805_stored_30816, __frontier_alt_30805_stored_30817, __frontier_alt_30805_size_30818, __frontier_alt_30805_size_30819, __G_T_30792_stored_30800, __G_T_30792_stored_30897, __G_T_30792_stored_30927, __G_T_30792_stored_30957, __G_T_30792_stored_30988, __frontier_30781_alt_30869, __frontier_30781_in_dense_30872, _G_T_30792, _G_stored_30797, _G_stored_30881, _G_stored_30911, _G_stored_30941, _G_stored_30972, _frontier_30781, _frontier_alt_30805, _unvisited_alt_30821, _unvisited_in_dense_30824, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_use_dense_30810, _frontier_to_sparse_30820)
                __frontier_alt_30805_size_30818 = glam_release!(__frontier_alt_30805_size_30818, glam_args)
                __frontier_alt_30805_size_30819 = glam_release!(__frontier_alt_30805_size_30819, glam_args)
                __frontier_alt_30805_stored_30816 = glam_release!(__frontier_alt_30805_stored_30816, glam_args)
                __frontier_alt_30805_stored_30817 = glam_release!(__frontier_alt_30805_stored_30817, glam_args)
                if _frontier_to_sparse_30820[]
                    _frontier_to_sparse_30820 = glam_release!(_frontier_to_sparse_30820, glam_args)
                    frontier = glam_release!(frontier, glam_args)
                    frontier = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_30781_alt_30869, 0), finch_size(__frontier_30781_alt_30869, 1), ))
                    (__G_T_30792_stored_30800, __G_T_30792_stored_30897, __G_T_30792_stored_30927, __G_T_30792_stored_30957, __G_T_30792_stored_30988, __frontier_30781_alt_30869, __frontier_30781_in_dense_30872, _G_T_30792, _G_stored_30797, _G_stored_30881, _G_stored_30911, _G_stored_30941, _G_stored_30972, _frontier_30781, _frontier_alt_30805, _frontier_use_dense_30810, _unvisited_alt_30821, _unvisited_in_dense_30824, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_c8d9d37718ce4d2bb5621d791682f013(__frontier_30781_alt_30869, __G_T_30792_stored_30800, __G_T_30792_stored_30897, __G_T_30792_stored_30927, __G_T_30792_stored_30957, __G_T_30792_stored_30988, __frontier_30781_in_dense_30872, _G_T_30792, _G_stored_30797, _G_stored_30881, _G_stored_30911, _G_stored_30941, _G_stored_30972, _frontier_30781, _frontier_alt_30805, _frontier_use_dense_30810, _unvisited_alt_30821, _unvisited_in_dense_30824, G, H, W, bc_update, d, nS0, paths, unvisited, upd, frontier, finch_size(__frontier_30781_alt_30869, 0), finch_size(__frontier_30781_alt_30869, 1))
                else
                    _frontier_to_sparse_30820 = glam_release!(_frontier_to_sparse_30820, glam_args)
                end
            else
                frontier = glam_release!(frontier, glam_args)
                frontier = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_30781_alt_30869, 0), finch_size(__frontier_30781_alt_30869, 1), ))
                (__G_T_30792_stored_30800, __G_T_30792_stored_30897, __G_T_30792_stored_30927, __G_T_30792_stored_30957, __G_T_30792_stored_30988, __frontier_30781_alt_30869, __frontier_30781_in_dense_30872, _G_T_30792, _G_stored_30797, _G_stored_30881, _G_stored_30911, _G_stored_30941, _G_stored_30972, _frontier_30781, _frontier_alt_30805, _frontier_use_dense_30810, _unvisited_alt_30821, _unvisited_in_dense_30824, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_c8d9d37718ce4d2bb5621d791682f013(__frontier_30781_alt_30869, __G_T_30792_stored_30800, __G_T_30792_stored_30897, __G_T_30792_stored_30927, __G_T_30792_stored_30957, __G_T_30792_stored_30988, __frontier_30781_in_dense_30872, _G_T_30792, _G_stored_30797, _G_stored_30881, _G_stored_30911, _G_stored_30941, _G_stored_30972, _frontier_30781, _frontier_alt_30805, _frontier_use_dense_30810, _unvisited_alt_30821, _unvisited_in_dense_30824, G, H, W, bc_update, d, nS0, paths, unvisited, upd, frontier, finch_size(__frontier_30781_alt_30869, 0), finch_size(__frontier_30781_alt_30869, 1))
            end
        else
            __frontier_30781_stored_30813 = glam_dimension_size(_frontier_30781, 0)
            __frontier_30781_stored_30814 = glam_dimension_size(_frontier_30781, 1)
            _frontier_est_30815 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _frontier_use_dense_30810 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__G_T_30792_stored_30800, __G_T_30792_stored_30897, __G_T_30792_stored_30927, __G_T_30792_stored_30957, __G_T_30792_stored_30988, __frontier_30781_alt_30869, __frontier_30781_in_dense_30872, _G_T_30792, _G_stored_30797, _G_stored_30881, _G_stored_30911, _G_stored_30941, _G_stored_30972, _frontier_30781, _frontier_alt_30805, _frontier_use_dense_30810, _unvisited_alt_30821, _unvisited_in_dense_30824, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_26e861ff06cf4db5acb933d0c08b0d64(__frontier_30781_stored_30813, __frontier_30781_stored_30814, __frontier_alt_30805_size_30811, __frontier_alt_30805_size_30812, __G_T_30792_stored_30800, __G_T_30792_stored_30897, __G_T_30792_stored_30927, __G_T_30792_stored_30957, __G_T_30792_stored_30988, __frontier_30781_alt_30869, __frontier_30781_in_dense_30872, _G_T_30792, _G_stored_30797, _G_stored_30881, _G_stored_30911, _G_stored_30941, _G_stored_30972, _frontier_30781, _frontier_alt_30805, _unvisited_alt_30821, _unvisited_in_dense_30824, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_est_30815, _frontier_use_dense_30810)
            __frontier_30781_stored_30813 = glam_release!(__frontier_30781_stored_30813, glam_args)
            __frontier_30781_stored_30814 = glam_release!(__frontier_30781_stored_30814, glam_args)
            __frontier_alt_30805_size_30811 = glam_release!(__frontier_alt_30805_size_30811, glam_args)
            __frontier_alt_30805_size_30812 = glam_release!(__frontier_alt_30805_size_30812, glam_args)
            _frontier_est_30815 = glam_release!(_frontier_est_30815, glam_args)
            if _frontier_use_dense_30810[]
                __frontier_alt_30805_nnz_count_30809 = glam_release!(__frontier_alt_30805_nnz_count_30809, glam_args)
                _frontier_alt_30805 = glam_release!(_frontier_alt_30805, glam_args)
                _frontier_alt_30805 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_frontier_30781, 0), finch_size(_frontier_30781, 1), ))
                __frontier_alt_30805_nnz_count_30809 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__G_T_30792_stored_30800, __G_T_30792_stored_30897, __G_T_30792_stored_30927, __G_T_30792_stored_30957, __G_T_30792_stored_30988, __frontier_30781_alt_30869, __frontier_30781_in_dense_30872, _G_T_30792, _G_stored_30797, _G_stored_30881, _G_stored_30911, _G_stored_30941, _G_stored_30972, _frontier_30781, _frontier_alt_30805, _unvisited_alt_30821, _unvisited_in_dense_30824, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_alt_30805_nnz_count_30809, ) = kernel_6082a43cba7b4e7d99b576f453f7827b(_frontier_30781, __G_T_30792_stored_30800, __G_T_30792_stored_30897, __G_T_30792_stored_30927, __G_T_30792_stored_30957, __G_T_30792_stored_30988, __frontier_30781_alt_30869, __frontier_30781_in_dense_30872, _G_T_30792, _G_stored_30797, _G_stored_30881, _G_stored_30911, _G_stored_30941, _G_stored_30972, _unvisited_alt_30821, _unvisited_in_dense_30824, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_alt_30805, __frontier_alt_30805_nnz_count_30809, finch_size(_frontier_30781, 0), finch_size(_frontier_30781, 1))
                _frontier_use_dense_30810 = glam_release!(_frontier_use_dense_30810, glam_args)
                __frontier_alt_30805_stored_30816 = glam_nnz(_frontier_alt_30805, __frontier_alt_30805_nnz_count_30809, 0)
                __frontier_alt_30805_stored_30817 = glam_nnz(_frontier_alt_30805, __frontier_alt_30805_nnz_count_30809, 1)
                __frontier_alt_30805_size_30818 = glam_size(_frontier_alt_30805, 0)
                __frontier_alt_30805_size_30819 = glam_size(_frontier_alt_30805, 1)
                _frontier_use_dense_30810 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _frontier_to_sparse_30820 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_30792_stored_30800, __G_T_30792_stored_30897, __G_T_30792_stored_30927, __G_T_30792_stored_30957, __G_T_30792_stored_30988, __frontier_30781_alt_30869, __frontier_30781_in_dense_30872, _G_T_30792, _G_stored_30797, _G_stored_30881, _G_stored_30911, _G_stored_30941, _G_stored_30972, _frontier_30781, _frontier_alt_30805, _frontier_to_sparse_30820, _frontier_use_dense_30810, _unvisited_alt_30821, _unvisited_in_dense_30824, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_faf7c35c37924bd09bfc19b34fa8203b(__frontier_alt_30805_stored_30816, __frontier_alt_30805_stored_30817, __frontier_alt_30805_size_30818, __frontier_alt_30805_size_30819, __G_T_30792_stored_30800, __G_T_30792_stored_30897, __G_T_30792_stored_30927, __G_T_30792_stored_30957, __G_T_30792_stored_30988, __frontier_30781_alt_30869, __frontier_30781_in_dense_30872, _G_T_30792, _G_stored_30797, _G_stored_30881, _G_stored_30911, _G_stored_30941, _G_stored_30972, _frontier_30781, _frontier_alt_30805, _unvisited_alt_30821, _unvisited_in_dense_30824, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_use_dense_30810, _frontier_to_sparse_30820)
                __frontier_alt_30805_size_30818 = glam_release!(__frontier_alt_30805_size_30818, glam_args)
                __frontier_alt_30805_size_30819 = glam_release!(__frontier_alt_30805_size_30819, glam_args)
                __frontier_alt_30805_stored_30816 = glam_release!(__frontier_alt_30805_stored_30816, glam_args)
                __frontier_alt_30805_stored_30817 = glam_release!(__frontier_alt_30805_stored_30817, glam_args)
                if _frontier_to_sparse_30820[]
                    _frontier_to_sparse_30820 = glam_release!(_frontier_to_sparse_30820, glam_args)
                    frontier = glam_release!(frontier, glam_args)
                    frontier = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_frontier_alt_30805, 0), finch_size(_frontier_alt_30805, 1), ))
                    (__G_T_30792_stored_30800, __G_T_30792_stored_30897, __G_T_30792_stored_30927, __G_T_30792_stored_30957, __G_T_30792_stored_30988, __frontier_30781_alt_30869, __frontier_30781_in_dense_30872, _G_T_30792, _G_stored_30797, _G_stored_30881, _G_stored_30911, _G_stored_30941, _G_stored_30972, _frontier_30781, _frontier_alt_30805, _frontier_use_dense_30810, _unvisited_alt_30821, _unvisited_in_dense_30824, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_13a70c563a824ff297334774cadda450(_frontier_alt_30805, __G_T_30792_stored_30800, __G_T_30792_stored_30897, __G_T_30792_stored_30927, __G_T_30792_stored_30957, __G_T_30792_stored_30988, __frontier_30781_alt_30869, __frontier_30781_in_dense_30872, _G_T_30792, _G_stored_30797, _G_stored_30881, _G_stored_30911, _G_stored_30941, _G_stored_30972, _frontier_30781, _frontier_use_dense_30810, _unvisited_alt_30821, _unvisited_in_dense_30824, G, H, W, bc_update, d, nS0, paths, unvisited, upd, frontier, finch_size(_frontier_alt_30805, 0), finch_size(_frontier_alt_30805, 1))
                else
                    _frontier_to_sparse_30820 = glam_release!(_frontier_to_sparse_30820, glam_args)
                end
            else
                frontier = glam_release!(frontier, glam_args)
                frontier = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_frontier_30781, 0), finch_size(_frontier_30781, 1), ))
                (__G_T_30792_stored_30800, __G_T_30792_stored_30897, __G_T_30792_stored_30927, __G_T_30792_stored_30957, __G_T_30792_stored_30988, __frontier_30781_alt_30869, __frontier_30781_in_dense_30872, _G_T_30792, _G_stored_30797, _G_stored_30881, _G_stored_30911, _G_stored_30941, _G_stored_30972, _frontier_30781, _frontier_alt_30805, _frontier_use_dense_30810, _unvisited_alt_30821, _unvisited_in_dense_30824, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_8705935e45284f04b410a2e8301af6ab(_frontier_30781, __G_T_30792_stored_30800, __G_T_30792_stored_30897, __G_T_30792_stored_30927, __G_T_30792_stored_30957, __G_T_30792_stored_30988, __frontier_30781_alt_30869, __frontier_30781_in_dense_30872, _G_T_30792, _G_stored_30797, _G_stored_30881, _G_stored_30911, _G_stored_30941, _G_stored_30972, _frontier_alt_30805, _frontier_use_dense_30810, _unvisited_alt_30821, _unvisited_in_dense_30824, G, H, W, bc_update, d, nS0, paths, unvisited, upd, frontier, finch_size(_frontier_30781, 0), finch_size(_frontier_30781, 1))
            end
        end
        _frontier_in_dense_30808 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (__G_T_30792_stored_30800, __G_T_30792_stored_30897, __G_T_30792_stored_30927, __G_T_30792_stored_30957, __G_T_30792_stored_30988, __frontier_30781_alt_30869, __frontier_30781_in_dense_30872, _G_T_30792, _G_stored_30797, _G_stored_30881, _G_stored_30911, _G_stored_30941, _G_stored_30972, _frontier_30781, _frontier_alt_30805, _frontier_in_dense_30808, _frontier_use_dense_30810, _unvisited_alt_30821, _unvisited_in_dense_30824, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_3646da4b876b4f51ad9af913528bea10(_frontier_use_dense_30810, __G_T_30792_stored_30800, __G_T_30792_stored_30897, __G_T_30792_stored_30927, __G_T_30792_stored_30957, __G_T_30792_stored_30988, __frontier_30781_alt_30869, __frontier_30781_in_dense_30872, _G_T_30792, _G_stored_30797, _G_stored_30881, _G_stored_30911, _G_stored_30941, _G_stored_30972, _frontier_30781, _frontier_alt_30805, _unvisited_alt_30821, _unvisited_in_dense_30824, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_in_dense_30808)
        if _frontier_use_dense_30810[]
            _frontier_use_dense_30810 = glam_release!(_frontier_use_dense_30810, glam_args)
            nonempty = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__G_T_30792_stored_30800, __G_T_30792_stored_30897, __G_T_30792_stored_30927, __G_T_30792_stored_30957, __G_T_30792_stored_30988, __frontier_30781_alt_30869, __frontier_30781_in_dense_30872, _G_T_30792, _G_stored_30797, _G_stored_30881, _G_stored_30911, _G_stored_30941, _G_stored_30972, _frontier_30781, _frontier_alt_30805, _frontier_in_dense_30808, _unvisited_alt_30821, _unvisited_in_dense_30824, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, ) = kernel_09a8eb01ba204249be2e9358fd52b35c(_frontier_alt_30805, __G_T_30792_stored_30800, __G_T_30792_stored_30897, __G_T_30792_stored_30927, __G_T_30792_stored_30957, __G_T_30792_stored_30988, __frontier_30781_alt_30869, __frontier_30781_in_dense_30872, _G_T_30792, _G_stored_30797, _G_stored_30881, _G_stored_30911, _G_stored_30941, _G_stored_30972, _frontier_30781, _frontier_in_dense_30808, _unvisited_alt_30821, _unvisited_in_dense_30824, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, nonempty, finch_size(_frontier_alt_30805, 0), finch_size(_frontier_alt_30805, 1))
        else
            _frontier_use_dense_30810 = glam_release!(_frontier_use_dense_30810, glam_args)
            nonempty = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__G_T_30792_stored_30800, __G_T_30792_stored_30897, __G_T_30792_stored_30927, __G_T_30792_stored_30957, __G_T_30792_stored_30988, __frontier_30781_alt_30869, __frontier_30781_in_dense_30872, _G_T_30792, _G_stored_30797, _G_stored_30881, _G_stored_30911, _G_stored_30941, _G_stored_30972, _frontier_30781, _frontier_alt_30805, _frontier_in_dense_30808, _unvisited_alt_30821, _unvisited_in_dense_30824, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, ) = kernel_51c8c86e5c3a41d5bfd249b9f11ad7c0(frontier, __G_T_30792_stored_30800, __G_T_30792_stored_30897, __G_T_30792_stored_30927, __G_T_30792_stored_30957, __G_T_30792_stored_30988, __frontier_30781_alt_30869, __frontier_30781_in_dense_30872, _G_T_30792, _G_stored_30797, _G_stored_30881, _G_stored_30911, _G_stored_30941, _G_stored_30972, _frontier_30781, _frontier_alt_30805, _frontier_in_dense_30808, _unvisited_alt_30821, _unvisited_in_dense_30824, G, H, W, bc_update, d, nS0, paths, unvisited, upd, nonempty, finch_size(frontier, 0), finch_size(frontier, 1))
        end
    end
    nonempty = glam_release!(nonempty, glam_args)
    ___frontier_30781_alt_30869_nnz_count_30873 = glam_release!(___frontier_30781_alt_30869_nnz_count_30873, glam_args)
    __G_T_30792_stored_30800 = glam_release!(__G_T_30792_stored_30800, glam_args)
    __G_T_30792_stored_30897 = glam_release!(__G_T_30792_stored_30897, glam_args)
    __G_T_30792_stored_30927 = glam_release!(__G_T_30792_stored_30927, glam_args)
    __G_T_30792_stored_30957 = glam_release!(__G_T_30792_stored_30957, glam_args)
    __G_T_30792_stored_30988 = glam_release!(__G_T_30792_stored_30988, glam_args)
    __frontier_30781_alt_30869 = glam_release!(__frontier_30781_alt_30869, glam_args)
    __frontier_alt_30805_nnz_count_30809 = glam_release!(__frontier_alt_30805_nnz_count_30809, glam_args)
    _G_T_30792 = glam_release!(_G_T_30792, glam_args)
    _G_stored_30797 = glam_release!(_G_stored_30797, glam_args)
    _G_stored_30881 = glam_release!(_G_stored_30881, glam_args)
    _G_stored_30911 = glam_release!(_G_stored_30911, glam_args)
    _G_stored_30941 = glam_release!(_G_stored_30941, glam_args)
    _G_stored_30972 = glam_release!(_G_stored_30972, glam_args)
    _frontier_30781 = glam_release!(_frontier_30781, glam_args)
    _frontier_alt_30805 = glam_release!(_frontier_alt_30805, glam_args)
    _unvisited_alt_30821 = glam_release!(_unvisited_alt_30821, glam_args)
    _unvisited_nnz_count_30825 = glam_release!(_unvisited_nnz_count_30825, glam_args)
    frontier = glam_release!(frontier, glam_args)
    unvisited = glam_release!(unvisited, glam_args)
    if _frontier_in_dense_30808[]
        _frontier_in_dense_30808 = glam_release!(_frontier_in_dense_30808, glam_args)
    else
        _frontier_in_dense_30808 = glam_release!(_frontier_in_dense_30808, glam_args)
    end
    _unvisited_in_alt_30868 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (__frontier_30781_in_dense_30872, _unvisited_in_alt_30868, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_765fab321fe64c4eac2f6e922d0384d5(_unvisited_in_dense_30824, __frontier_30781_in_dense_30872, G, H, W, bc_update, d, nS0, paths, upd, _unvisited_in_alt_30868)
    _unvisited_in_dense_30824 = glam_release!(_unvisited_in_dense_30824, glam_args)
    if _unvisited_in_alt_30868[]
        _unvisited_in_alt_30868 = glam_release!(_unvisited_in_alt_30868, glam_args)
    else
        _unvisited_in_alt_30868 = glam_release!(_unvisited_in_alt_30868, glam_args)
    end
    if __frontier_30781_in_dense_30872[]
        __frontier_30781_in_dense_30872 = glam_release!(__frontier_30781_in_dense_30872, glam_args)
    else
        __frontier_30781_in_dense_30872 = glam_release!(__frontier_30781_in_dense_30872, glam_args)
    end
    _condition_30789 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (_condition_30789, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_834a8d76e8384e54ab4761466ce9888d(bc_update, d, G, H, W, nS0, paths, upd, _condition_30789, finch_size(bc_update, 0), finch_size(bc_update, 1))
    _init_arg_30997 = glam_size(W, 0)
    _init_arg_30998 = glam_size(W, 1)
    _W_alt_30996 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(_init_arg_30997[]) * Int(_init_arg_30998[]))), Int(_init_arg_30998[])), Int(_init_arg_30997[])))
    _init_arg_30997 = glam_release!(_init_arg_30997, glam_args)
    _init_arg_30998 = glam_release!(_init_arg_30998, glam_args)
    __W_alt_30996_nnz_count_31000 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
    __W_alt_30996_nnz_count_31000 = glam_release!(__W_alt_30996_nnz_count_31000, glam_args)
    _W_in_dense_30999 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (_W_alt_30996, _W_in_dense_30999, _condition_30789, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_a50af877aa28417faccb6056ac89d871(_W_alt_30996, _condition_30789, G, H, W, bc_update, d, nS0, paths, upd, _W_in_dense_30999)
    _init_arg_31013 = glam_size(upd, 0)
    _init_arg_31014 = glam_size(upd, 1)
    _upd_alt_31012 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(_init_arg_31013[]) * Int(_init_arg_31014[]))), Int(_init_arg_31014[])), Int(_init_arg_31013[])))
    _init_arg_31013 = glam_release!(_init_arg_31013, glam_args)
    _init_arg_31014 = glam_release!(_init_arg_31014, glam_args)
    __upd_alt_31012_nnz_count_31016 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
    __upd_alt_31012_nnz_count_31016 = glam_release!(__upd_alt_31012_nnz_count_31016, glam_args)
    _upd_in_dense_31015 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (_W_alt_30996, _W_in_dense_30999, _condition_30789, _upd_alt_31012, _upd_in_dense_31015, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_4138bebd55554efbb4d56f466935d430(_W_alt_30996, _W_in_dense_30999, _condition_30789, _upd_alt_31012, G, H, W, bc_update, d, nS0, paths, upd, _upd_in_dense_31015)
    while _condition_30789[]
        _condition_30789 = glam_release!(_condition_30789, glam_args)
        _H_size_30776 = glam_size(H, 1)
        _W_in_dense_30999 = glam_release!(_W_in_dense_30999, glam_args)
        _upd_in_dense_31015 = glam_release!(_upd_in_dense_31015, glam_args)
        _H_size_30777 = glam_size(H, 2)
        _H_slice_30775 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, fill(Bool(false), 0)), Int(_H_size_30777[]), Finch.PlusOneVector(zeros(Int64, Int(_H_size_30776[]) + 1)), Finch.PlusOneVector(Int64[])), Int(_H_size_30776[])))
        _init_arg_30790 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        (_H_size_30776, _H_size_30777, _H_slice_30775, _W_alt_30996, _upd_alt_31012, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_a01ba643377e4846af327a1e1611e61c(d, _H_slice_30775, H, _H_size_30776, _H_size_30777, _W_alt_30996, _upd_alt_31012, G, W, bc_update, nS0, paths, upd, _init_arg_30790, finch_size(H, 1), finch_size(H, 2))
        _init_arg_30790 = glam_release!(_init_arg_30790, glam_args)
        __W_alt_30996_size_31002 = glam_size(_W_alt_30996, 0)
        __W_alt_30996_size_31003 = glam_size(_W_alt_30996, 1)
        __H_slice_30775_stored_31004 = glam_dimension_size(_H_slice_30775, 0)
        __H_slice_30775_stored_31005 = glam_dimension_size(_H_slice_30775, 1)
        _W_est_31006 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        _W_use_dense_31001 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (_H_size_30776, _H_size_30777, _H_slice_30775, _W_alt_30996, _W_use_dense_31001, _upd_alt_31012, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_2c0ce475cda4454bbf2792d109cbe941(__H_slice_30775_stored_31004, __H_slice_30775_stored_31005, __W_alt_30996_size_31002, __W_alt_30996_size_31003, _H_size_30776, _H_size_30777, _H_slice_30775, _W_alt_30996, _upd_alt_31012, G, H, W, bc_update, d, nS0, paths, upd, _W_est_31006, _W_use_dense_31001)
        __H_slice_30775_stored_31004 = glam_release!(__H_slice_30775_stored_31004, glam_args)
        __H_slice_30775_stored_31005 = glam_release!(__H_slice_30775_stored_31005, glam_args)
        __W_alt_30996_size_31002 = glam_release!(__W_alt_30996_size_31002, glam_args)
        __W_alt_30996_size_31003 = glam_release!(__W_alt_30996_size_31003, glam_args)
        _W_est_31006 = glam_release!(_W_est_31006, glam_args)
        if _W_use_dense_31001[]
            _W_alt_30996 = glam_release!(_W_alt_30996, glam_args)
            _W_alt_30996 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_H_slice_30775, 0), finch_size(_H_slice_30775, 1), ))
            __W_alt_30996_nnz_count_31000 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (_H_size_30776, _H_size_30777, _W_alt_30996, _upd_alt_31012, G, H, W, bc_update, d, nS0, paths, upd, __W_alt_30996_nnz_count_31000, ) = kernel_0b7d17c0ed634b43b9868bef85716904(_H_slice_30775, bc_update, paths, _H_size_30776, _H_size_30777, _upd_alt_31012, G, H, W, d, nS0, upd, _W_alt_30996, __W_alt_30996_nnz_count_31000, finch_size(_H_slice_30775, 0), finch_size(_H_slice_30775, 1))
            _H_slice_30775 = glam_release!(_H_slice_30775, glam_args)
            _W_use_dense_31001 = glam_release!(_W_use_dense_31001, glam_args)
            __W_alt_30996_stored_31007 = glam_nnz(_W_alt_30996, __W_alt_30996_nnz_count_31000, 0)
            __W_alt_30996_stored_31008 = glam_nnz(_W_alt_30996, __W_alt_30996_nnz_count_31000, 1)
            __W_alt_30996_nnz_count_31000 = glam_release!(__W_alt_30996_nnz_count_31000, glam_args)
            __W_alt_30996_size_31009 = glam_size(_W_alt_30996, 0)
            __W_alt_30996_size_31010 = glam_size(_W_alt_30996, 1)
            _W_use_dense_31001 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            _W_to_sparse_31011 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_H_size_30776, _H_size_30777, _W_alt_30996, _W_to_sparse_31011, _W_use_dense_31001, _upd_alt_31012, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_b082b77a24d24678b8540818bade2926(__W_alt_30996_stored_31007, __W_alt_30996_stored_31008, __W_alt_30996_size_31009, __W_alt_30996_size_31010, _H_size_30776, _H_size_30777, _W_alt_30996, _upd_alt_31012, G, H, W, bc_update, d, nS0, paths, upd, _W_use_dense_31001, _W_to_sparse_31011)
            __W_alt_30996_size_31009 = glam_release!(__W_alt_30996_size_31009, glam_args)
            __W_alt_30996_size_31010 = glam_release!(__W_alt_30996_size_31010, glam_args)
            __W_alt_30996_stored_31007 = glam_release!(__W_alt_30996_stored_31007, glam_args)
            __W_alt_30996_stored_31008 = glam_release!(__W_alt_30996_stored_31008, glam_args)
            if _W_to_sparse_31011[]
                _W_to_sparse_31011 = glam_release!(_W_to_sparse_31011, glam_args)
                W = glam_release!(W, glam_args)
                W = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_W_alt_30996, 0), finch_size(_W_alt_30996, 1), ))
                (_H_size_30776, _H_size_30777, _W_alt_30996, _W_use_dense_31001, _upd_alt_31012, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_f06f5a1d67514162938c4bd13aa33435(_W_alt_30996, _H_size_30776, _H_size_30777, _W_use_dense_31001, _upd_alt_31012, G, H, bc_update, d, nS0, paths, upd, W, finch_size(_W_alt_30996, 0), finch_size(_W_alt_30996, 1))
            else
                _W_to_sparse_31011 = glam_release!(_W_to_sparse_31011, glam_args)
            end
        else
            W = glam_release!(W, glam_args)
            W = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_H_slice_30775, 0), finch_size(_H_slice_30775, 1), ))
            (_H_size_30776, _H_size_30777, _W_alt_30996, _W_use_dense_31001, _upd_alt_31012, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_35f7e026056444cc92ac096a085681d4(_H_slice_30775, bc_update, paths, _H_size_30776, _H_size_30777, _W_alt_30996, _W_use_dense_31001, _upd_alt_31012, G, H, d, nS0, upd, W, finch_size(_H_slice_30775, 0), finch_size(_H_slice_30775, 1))
            _H_slice_30775 = glam_release!(_H_slice_30775, glam_args)
        end
        _W_in_dense_30999 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (_H_size_30776, _H_size_30777, _W_alt_30996, _W_in_dense_30999, _W_use_dense_31001, _upd_alt_31012, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_7576221f74d048a195cb62a92685fd6f(_W_use_dense_31001, _H_size_30776, _H_size_30777, _W_alt_30996, _upd_alt_31012, G, H, W, bc_update, d, nS0, paths, upd, _W_in_dense_30999)
        _H_slice_30778 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, fill(Bool(false), 0)), Int(_H_size_30777[]), Finch.PlusOneVector(zeros(Int64, Int(_H_size_30776[]) + 1)), Finch.PlusOneVector(Int64[])), Int(_H_size_30776[])))
        _H_size_30776 = glam_release!(_H_size_30776, glam_args)
        _H_size_30777 = glam_release!(_H_size_30777, glam_args)
        _init_arg_30791 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        (_H_slice_30778, _W_alt_30996, _W_in_dense_30999, _W_use_dense_31001, _upd_alt_31012, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_96d13584ffcd4afcb1d8a9e4e5089c0d(d, _H_slice_30778, H, _W_alt_30996, _W_in_dense_30999, _W_use_dense_31001, _upd_alt_31012, G, W, bc_update, nS0, paths, upd, _init_arg_30791, finch_size(H, 1), finch_size(H, 2))
        _init_arg_30791 = glam_release!(_init_arg_30791, glam_args)
        if _W_use_dense_31001[]
            _W_use_dense_31001 = glam_release!(_W_use_dense_31001, glam_args)
            __upd_alt_31012_size_31018 = glam_size(_upd_alt_31012, 0)
            __upd_alt_31012_size_31019 = glam_size(_upd_alt_31012, 1)
            __H_slice_30778_stored_31020 = glam_dimension_size(_H_slice_30778, 0)
            __H_slice_30778_stored_31021 = glam_dimension_size(_H_slice_30778, 1)
            _upd_est_31022 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _upd_use_dense_31017 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_H_slice_30778, _W_alt_30996, _W_in_dense_30999, _upd_alt_31012, _upd_use_dense_31017, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_796e1cffdf85431596e596f21b5d9127(__H_slice_30778_stored_31020, __H_slice_30778_stored_31021, __upd_alt_31012_size_31018, __upd_alt_31012_size_31019, _H_slice_30778, _W_alt_30996, _W_in_dense_30999, _upd_alt_31012, G, H, W, bc_update, d, nS0, paths, upd, _upd_est_31022, _upd_use_dense_31017)
            __H_slice_30778_stored_31020 = glam_release!(__H_slice_30778_stored_31020, glam_args)
            __H_slice_30778_stored_31021 = glam_release!(__H_slice_30778_stored_31021, glam_args)
            __upd_alt_31012_size_31018 = glam_release!(__upd_alt_31012_size_31018, glam_args)
            __upd_alt_31012_size_31019 = glam_release!(__upd_alt_31012_size_31019, glam_args)
            _upd_est_31022 = glam_release!(_upd_est_31022, glam_args)
            if _upd_use_dense_31017[]
                _upd_alt_31012 = glam_release!(_upd_alt_31012, glam_args)
                _upd_alt_31012 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_H_slice_30778, 0), finch_size(_H_slice_30778, 1), ))
                __upd_alt_31012_nnz_count_31016 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (_W_alt_30996, _W_in_dense_30999, _upd_alt_31012, G, H, W, bc_update, d, nS0, paths, upd, __upd_alt_31012_nnz_count_31016, ) = kernel_b2360295770a475b8657356086da7b56(_H_slice_30778, G, _W_alt_30996, _W_in_dense_30999, H, W, bc_update, d, nS0, paths, upd, _upd_alt_31012, __upd_alt_31012_nnz_count_31016, finch_size(_H_slice_30778, 0), finch_size(_H_slice_30778, 1), finch_size(G, 1))
                _H_slice_30778 = glam_release!(_H_slice_30778, glam_args)
                _upd_use_dense_31017 = glam_release!(_upd_use_dense_31017, glam_args)
                __upd_alt_31012_stored_31023 = glam_nnz(_upd_alt_31012, __upd_alt_31012_nnz_count_31016, 0)
                __upd_alt_31012_stored_31024 = glam_nnz(_upd_alt_31012, __upd_alt_31012_nnz_count_31016, 1)
                __upd_alt_31012_nnz_count_31016 = glam_release!(__upd_alt_31012_nnz_count_31016, glam_args)
                __upd_alt_31012_size_31025 = glam_size(_upd_alt_31012, 0)
                __upd_alt_31012_size_31026 = glam_size(_upd_alt_31012, 1)
                _upd_use_dense_31017 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _upd_to_sparse_31027 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_W_alt_30996, _W_in_dense_30999, _upd_alt_31012, _upd_to_sparse_31027, _upd_use_dense_31017, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_db87d65aa00a4848b9ae9e76eb03cf97(__upd_alt_31012_stored_31023, __upd_alt_31012_stored_31024, __upd_alt_31012_size_31025, __upd_alt_31012_size_31026, _W_alt_30996, _W_in_dense_30999, _upd_alt_31012, G, H, W, bc_update, d, nS0, paths, upd, _upd_use_dense_31017, _upd_to_sparse_31027)
                __upd_alt_31012_size_31025 = glam_release!(__upd_alt_31012_size_31025, glam_args)
                __upd_alt_31012_size_31026 = glam_release!(__upd_alt_31012_size_31026, glam_args)
                __upd_alt_31012_stored_31023 = glam_release!(__upd_alt_31012_stored_31023, glam_args)
                __upd_alt_31012_stored_31024 = glam_release!(__upd_alt_31012_stored_31024, glam_args)
                if _upd_to_sparse_31027[]
                    _upd_to_sparse_31027 = glam_release!(_upd_to_sparse_31027, glam_args)
                    upd = glam_release!(upd, glam_args)
                    upd = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_upd_alt_31012, 0), finch_size(_upd_alt_31012, 1), ))
                    (_W_alt_30996, _W_in_dense_30999, _upd_alt_31012, _upd_use_dense_31017, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_12ad4bdd117e472fb469aa8487ed72fb(_upd_alt_31012, _W_alt_30996, _W_in_dense_30999, _upd_use_dense_31017, G, H, W, bc_update, d, nS0, paths, upd, finch_size(_upd_alt_31012, 0), finch_size(_upd_alt_31012, 1))
                else
                    _upd_to_sparse_31027 = glam_release!(_upd_to_sparse_31027, glam_args)
                end
            else
                upd = glam_release!(upd, glam_args)
                upd = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_H_slice_30778, 0), finch_size(_H_slice_30778, 1), ))
                (_W_alt_30996, _W_in_dense_30999, _upd_alt_31012, _upd_use_dense_31017, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_fa9550783f8345939667c5660ff1f7e9(_H_slice_30778, G, _W_alt_30996, _W_in_dense_30999, _upd_alt_31012, _upd_use_dense_31017, H, W, bc_update, d, nS0, paths, upd, finch_size(_H_slice_30778, 0), finch_size(_H_slice_30778, 1), finch_size(G, 1))
                _H_slice_30778 = glam_release!(_H_slice_30778, glam_args)
            end
            _upd_in_dense_31015 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_W_alt_30996, _W_in_dense_30999, _upd_alt_31012, _upd_in_dense_31015, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_3941044887a949a58d3979ca07d2ba1e(_upd_use_dense_31017, _W_alt_30996, _W_in_dense_30999, _upd_alt_31012, G, H, W, bc_update, d, nS0, paths, upd, _upd_in_dense_31015)
            _upd_use_dense_31017 = glam_release!(_upd_use_dense_31017, glam_args)
        else
            _W_use_dense_31001 = glam_release!(_W_use_dense_31001, glam_args)
            __upd_alt_31012_size_31029 = glam_size(_upd_alt_31012, 0)
            __upd_alt_31012_size_31030 = glam_size(_upd_alt_31012, 1)
            __H_slice_30778_stored_31031 = glam_dimension_size(_H_slice_30778, 0)
            __H_slice_30778_stored_31032 = glam_dimension_size(_H_slice_30778, 1)
            _upd_est_31033 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _upd_use_dense_31028 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_H_slice_30778, _W_alt_30996, _W_in_dense_30999, _upd_alt_31012, _upd_use_dense_31028, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_796e1cffdf85431596e596f21b5d9127(__H_slice_30778_stored_31031, __H_slice_30778_stored_31032, __upd_alt_31012_size_31029, __upd_alt_31012_size_31030, _H_slice_30778, _W_alt_30996, _W_in_dense_30999, _upd_alt_31012, G, H, W, bc_update, d, nS0, paths, upd, _upd_est_31033, _upd_use_dense_31028)
            __H_slice_30778_stored_31031 = glam_release!(__H_slice_30778_stored_31031, glam_args)
            __H_slice_30778_stored_31032 = glam_release!(__H_slice_30778_stored_31032, glam_args)
            __upd_alt_31012_size_31029 = glam_release!(__upd_alt_31012_size_31029, glam_args)
            __upd_alt_31012_size_31030 = glam_release!(__upd_alt_31012_size_31030, glam_args)
            _upd_est_31033 = glam_release!(_upd_est_31033, glam_args)
            if _upd_use_dense_31028[]
                _upd_alt_31012 = glam_release!(_upd_alt_31012, glam_args)
                _upd_alt_31012 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_H_slice_30778, 0), finch_size(_H_slice_30778, 1), ))
                __upd_alt_31012_nnz_count_31016 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (_W_alt_30996, _W_in_dense_30999, _upd_alt_31012, G, H, W, bc_update, d, nS0, paths, upd, __upd_alt_31012_nnz_count_31016, ) = kernel_c28b2046e7de4186b8d71ad29f15b31f(_H_slice_30778, G, W, _W_alt_30996, _W_in_dense_30999, H, bc_update, d, nS0, paths, upd, _upd_alt_31012, __upd_alt_31012_nnz_count_31016, finch_size(_H_slice_30778, 0), finch_size(_H_slice_30778, 1), finch_size(G, 1))
                _H_slice_30778 = glam_release!(_H_slice_30778, glam_args)
                _upd_use_dense_31028 = glam_release!(_upd_use_dense_31028, glam_args)
                __upd_alt_31012_stored_31034 = glam_nnz(_upd_alt_31012, __upd_alt_31012_nnz_count_31016, 0)
                __upd_alt_31012_stored_31035 = glam_nnz(_upd_alt_31012, __upd_alt_31012_nnz_count_31016, 1)
                __upd_alt_31012_nnz_count_31016 = glam_release!(__upd_alt_31012_nnz_count_31016, glam_args)
                __upd_alt_31012_size_31036 = glam_size(_upd_alt_31012, 0)
                __upd_alt_31012_size_31037 = glam_size(_upd_alt_31012, 1)
                _upd_use_dense_31028 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _upd_to_sparse_31038 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_W_alt_30996, _W_in_dense_30999, _upd_alt_31012, _upd_to_sparse_31038, _upd_use_dense_31028, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_db87d65aa00a4848b9ae9e76eb03cf97(__upd_alt_31012_stored_31034, __upd_alt_31012_stored_31035, __upd_alt_31012_size_31036, __upd_alt_31012_size_31037, _W_alt_30996, _W_in_dense_30999, _upd_alt_31012, G, H, W, bc_update, d, nS0, paths, upd, _upd_use_dense_31028, _upd_to_sparse_31038)
                __upd_alt_31012_size_31036 = glam_release!(__upd_alt_31012_size_31036, glam_args)
                __upd_alt_31012_size_31037 = glam_release!(__upd_alt_31012_size_31037, glam_args)
                __upd_alt_31012_stored_31034 = glam_release!(__upd_alt_31012_stored_31034, glam_args)
                __upd_alt_31012_stored_31035 = glam_release!(__upd_alt_31012_stored_31035, glam_args)
                if _upd_to_sparse_31038[]
                    _upd_to_sparse_31038 = glam_release!(_upd_to_sparse_31038, glam_args)
                    upd = glam_release!(upd, glam_args)
                    upd = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_upd_alt_31012, 0), finch_size(_upd_alt_31012, 1), ))
                    (_W_alt_30996, _W_in_dense_30999, _upd_alt_31012, _upd_use_dense_31028, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_12ad4bdd117e472fb469aa8487ed72fb(_upd_alt_31012, _W_alt_30996, _W_in_dense_30999, _upd_use_dense_31028, G, H, W, bc_update, d, nS0, paths, upd, finch_size(_upd_alt_31012, 0), finch_size(_upd_alt_31012, 1))
                else
                    _upd_to_sparse_31038 = glam_release!(_upd_to_sparse_31038, glam_args)
                end
            else
                upd = glam_release!(upd, glam_args)
                upd = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_H_slice_30778, 0), finch_size(_H_slice_30778, 1), ))
                (_W_alt_30996, _W_in_dense_30999, _upd_alt_31012, _upd_use_dense_31028, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_42f471049b22426ebc93d862dcc9f486(_H_slice_30778, G, W, _W_alt_30996, _W_in_dense_30999, _upd_alt_31012, _upd_use_dense_31028, H, bc_update, d, nS0, paths, upd, finch_size(_H_slice_30778, 0), finch_size(_H_slice_30778, 1), finch_size(G, 1))
                _H_slice_30778 = glam_release!(_H_slice_30778, glam_args)
            end
            _upd_in_dense_31015 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_W_alt_30996, _W_in_dense_30999, _upd_alt_31012, _upd_in_dense_31015, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_3941044887a949a58d3979ca07d2ba1e(_upd_use_dense_31028, _W_alt_30996, _W_in_dense_30999, _upd_alt_31012, G, H, W, bc_update, d, nS0, paths, upd, _upd_in_dense_31015)
            _upd_use_dense_31028 = glam_release!(_upd_use_dense_31028, glam_args)
        end
        if _upd_in_dense_31015[]
            (_W_alt_30996, _W_in_dense_30999, _upd_alt_31012, _upd_in_dense_31015, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_2ea9bac6746e4db586b74b964316eec2(bc_update, _upd_alt_31012, paths, _W_alt_30996, _W_in_dense_30999, _upd_in_dense_31015, G, H, W, d, nS0, upd, finch_size(bc_update, 0), finch_size(bc_update, 1))
        else
            (_W_alt_30996, _W_in_dense_30999, _upd_alt_31012, _upd_in_dense_31015, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_e0d089c2519f43e3bb0588892ea0af80(bc_update, upd, paths, _W_alt_30996, _W_in_dense_30999, _upd_alt_31012, _upd_in_dense_31015, G, H, W, d, nS0, finch_size(bc_update, 0), finch_size(bc_update, 1))
        end
        _d_30786 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        _condition_30789 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        glam_release!(d, glam_args)
        (_W_alt_30996, _W_in_dense_30999, _condition_30789, _upd_alt_31012, _upd_in_dense_31015, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_33fd7230c375464e8efd22318692965b(d, _W_alt_30996, _W_in_dense_30999, _upd_alt_31012, _upd_in_dense_31015, G, H, W, bc_update, nS0, paths, upd, _d_30786, _condition_30789)
    end
    _condition_30789 = glam_release!(_condition_30789, glam_args)
    _W_alt_30996 = glam_release!(_W_alt_30996, glam_args)
    _upd_alt_31012 = glam_release!(_upd_alt_31012, glam_args)
    H = glam_release!(H, glam_args)
    W = glam_release!(W, glam_args)
    d = glam_release!(d, glam_args)
    paths = glam_release!(paths, glam_args)
    upd = glam_release!(upd, glam_args)
    if _W_in_dense_30999[]
        _W_in_dense_30999 = glam_release!(_W_in_dense_30999, glam_args)
    else
        _W_in_dense_30999 = glam_release!(_W_in_dense_30999, glam_args)
    end
    if _upd_in_dense_31015[]
        _upd_in_dense_31015 = glam_release!(_upd_in_dense_31015, glam_args)
    else
        _upd_in_dense_31015 = glam_release!(_upd_in_dense_31015, glam_args)
    end
    centrality = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(bc_update, 1), ))
    _centrality_30784 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(bc_update, 1), ))
    glam_release!(centrality, glam_args)
    (centrality, ) = kernel_e7efeb350a0c4100b627d6fddd9f90da(bc_update, nS0, centrality, _centrality_30784, finch_size(bc_update, 0), finch_size(bc_update, 1))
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
