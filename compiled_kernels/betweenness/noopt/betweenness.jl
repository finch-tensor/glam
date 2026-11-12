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
# arguments: S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_nnz_count#24591 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, #unvisited_nnz_count#24591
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
# arguments: #frontier#24560 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24571 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_in_dense#24574 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #frontier#24560, #frontier_alt#24571, #frontier_in_dense#24574, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_ae1237bf7f2545a99f53bf14adbbdd68_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v13[] := false
        return v0,v1,v13,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12
    end
end)

function kernel_ae1237bf7f2545a99f53bf14adbbdd68(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13)
    glam_s_v6 = Finch.Scalar{0, Int64}(glam_scalar_value(v6))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{false, Bool}(glam_scalar_value(v9))
    glam_s_v13 = Finch.Scalar{false, Bool}(glam_scalar_value(v13))
    glam_results = kernel_ae1237bf7f2545a99f53bf14adbbdd68_scalars(v0, v1, v2, v3, v4, v5, glam_s_v6, v7, glam_s_v8, glam_s_v9, v10, v11, v12, glam_s_v13)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v13, glam_s_v13)
    return map(x -> x === glam_s_v13 ? v13 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v6 ? v6 : x, glam_results)
end

# block kernel 2
# arguments: #frontier#24560 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24571 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_in_dense#24574 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#24587 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_dense#24590 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #frontier#24560, #frontier_alt#24571, #frontier_in_dense#24574, #unvisited_alt#24587, #unvisited_in_dense#24590, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_f82ca52aa3e74ac2a12392ca48f88810_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v15[] := true
        return v0,v1,v2,v3,v15,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14
    end
end)

function kernel_f82ca52aa3e74ac2a12392ca48f88810(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_s_v15 = Finch.Scalar{false, Bool}(glam_scalar_value(v15))
    glam_results = kernel_f82ca52aa3e74ac2a12392ca48f88810_scalars(v0, v1, glam_s_v2, v3, v4, v5, v6, v7, glam_s_v8, v9, glam_s_v10, glam_s_v11, v12, v13, v14, glam_s_v15)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v15, glam_s_v15)
    return map(x -> x === glam_s_v15 ? v15 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v8 ? v8 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 3
# arguments: ##frontier#24560_alt#24635 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier#24560 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24571 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_in_dense#24574 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#24587 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#24590 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24560_in_dense#24638 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#24560_alt#24635, ##frontier#24560_in_dense#24638, #frontier#24560, #frontier_alt#24571, #frontier_in_dense#24574, #unvisited_alt#24587, #unvisited_in_dense#24590, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_ffbd8d1e92504b34bd2332e54375e99f_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v17[] := false
        return v0,v17,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16
    end
end)

function kernel_ffbd8d1e92504b34bd2332e54375e99f(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17)
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{false, Bool}(glam_scalar_value(v13))
    glam_s_v17 = Finch.Scalar{false, Bool}(glam_scalar_value(v17))
    glam_results = kernel_ffbd8d1e92504b34bd2332e54375e99f_scalars(v0, v1, v2, glam_s_v3, v4, glam_s_v5, v6, v7, v8, v9, glam_s_v10, v11, glam_s_v12, glam_s_v13, v14, v15, v16, glam_s_v17)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v17, glam_s_v17)
    return map(x -> x === glam_s_v17 ? v17 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v10 ? v10 : x === glam_s_v5 ? v5 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 4
# arguments: d :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#24560_alt#24635 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#24647 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24662 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24677 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24692 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24560 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24571 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_in_dense#24574 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#24587 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#24590 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##frontier#24560_alt#24635, #G_stored#24647, #G_stored#24662, #G_stored#24677, #G_stored#24692, #frontier#24560, #frontier_alt#24571, #frontier_in_dense#24574, #unvisited_alt#24587, #unvisited_in_dense#24590, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_3c0a1518a42748c39fb5e04d27cfbc9a_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v0[] += 1
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v0,v15,v16,v17,v18,v19
    end
end)

function kernel_3c0a1518a42748c39fb5e04d27cfbc9a(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19)
    glam_s_v0 = Finch.Scalar{0, Int64}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v8 = Finch.Scalar{false, Bool}(glam_scalar_value(v8))
    glam_s_v10 = Finch.Scalar{false, Bool}(glam_scalar_value(v10))
    glam_s_v16 = Finch.Scalar{0, Int64}(glam_scalar_value(v16))
    glam_results = kernel_3c0a1518a42748c39fb5e04d27cfbc9a_scalars(glam_s_v0, v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, v7, glam_s_v8, v9, glam_s_v10, v11, v12, v13, v14, v15, glam_s_v16, v17, v18, v19)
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
# arguments: d :: FiberTensorFType(ElementLevelFType(fv=0)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), #frontier_alt#24571 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24560_alt#24635 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#24647 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24662 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24677 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24692 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24560 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#24587 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#24590 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #init_arg#24567 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##frontier#24560_alt#24635, #G_stored#24647, #G_stored#24662, #G_stored#24677, #G_stored#24692, #frontier#24560, #frontier_alt#24571, #unvisited_alt#24587, #unvisited_in_dense#24590, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Scalar{0, Int64}(0)
        v1 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Scalar{false, Bool}(false)
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Scalar{0, Int64}(0)
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Scalar{0, Int64}(0)
        v23 = 1
        v24 = 1
    Finch.@finch_kernel function kernel_d65702575d7e44da80ba384ad925dcdf_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v23,v24)
        v19[] := (v0[] - 1)
        for v45 = 1:v23
            for v46 = 1:v24
                let v47 = v2[v46,v45]
                    if !isequal((v47 > 0.0),false)
                        v1[v46,v45,identity(v19[] + 1)] <<Finch.initwrite(false)>>= (v47 > 0.0)
                    end
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v2,v9,v10,v11,v1,v12,v13,v0,v14,v15,v16,v17,v18
    end
end)

function kernel_d65702575d7e44da80ba384ad925dcdf(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v23, v24)
    glam_s_v0 = Finch.Scalar{0, Int64}(glam_scalar_value(v0))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v10 = Finch.Scalar{false, Bool}(glam_scalar_value(v10))
    glam_s_v15 = Finch.Scalar{0, Int64}(glam_scalar_value(v15))
    glam_s_v19 = Finch.Scalar{0, Int64}(glam_scalar_value(v19))
    glam_results = kernel_d65702575d7e44da80ba384ad925dcdf_scalars(glam_s_v0, v1, v2, v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, v9, glam_s_v10, v11, v12, v13, v14, glam_s_v15, v16, v17, v18, glam_s_v19, v23, v24)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v19, glam_s_v19)
    return map(x -> x === glam_s_v19 ? v19 : x === glam_s_v15 ? v15 : x === glam_s_v10 ? v10 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 6
# arguments: #unvisited_stored#24595 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#24596 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#24593 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#24594 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#24560_alt#24635 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#24647 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24662 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24677 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24692 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24560 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24571 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#24587 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_est#24597 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_use_dense#24592 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#24560_alt#24635, #G_stored#24647, #G_stored#24662, #G_stored#24677, #G_stored#24692, #frontier#24560, #frontier_alt#24571, #unvisited_alt#24587, #unvisited_use_dense#24592, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_54ce10a22f3d47ba88d387a4806f343d_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
        v22[] := min((v0[] * v1[]),(v2[] * v3[]))
        v23[] := (v22[] > (0.04 * (v2[] * v3[])))
        return v4,v5,v6,v7,v8,v9,v10,v11,v23,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21
    end
end)

function kernel_54ce10a22f3d47ba88d387a4806f343d(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23)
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
    glam_results = kernel_54ce10a22f3d47ba88d387a4806f343d_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, v9, v10, v11, v12, v13, v14, v15, glam_s_v16, v17, glam_s_v18, v19, v20, v21, glam_s_v22, glam_s_v23)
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
# arguments: paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24571 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#24560_alt#24635 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#24647 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24662 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24677 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24692 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24560 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#24587 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_nnz_count#24591 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_nnz_delta#25294 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##frontier#24560_alt#24635, #G_stored#24647, #G_stored#24662, #G_stored#24677, #G_stored#24692, #frontier#24560, #frontier_alt#24571, #unvisited_alt#24587, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, #unvisited_nnz_count#24591
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v14 = Finch.Scalar{0, Int64}(0)
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Scalar{0, Int64}(0)
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Scalar{0, Int64}(0)
        v19 = Finch.Scalar{0, Int64}(0)
        v20 = 1
        v21 = 1
    Finch.@finch_kernel function kernel_ae216fd282c84590bab7be31624fb983_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        v19 .= 0
        for v45 = 1:v20
            for v46 = 1:v21
                let v47 = v1[v46,v45]
                    v0[v46,v45] += v47
                    v19[] += Finch.and(v2[v46,v45],!(isequal(v47,0.0)))
                end
            end
        end
        v18[] += -(v19[])
        for v48 = 1:v20
            for v49 = 1:v21
                v2[v49,v48] &= isequal(v1[v49,v48],0.0)
            end
        end
        return v3,v4,v5,v6,v7,v8,v1,v9,v10,v11,v12,v13,v14,v15,v16,v0,v2,v17,v18
    end
end)

function kernel_ae216fd282c84590bab7be31624fb983(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21)
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v14 = Finch.Scalar{0, Int64}(glam_scalar_value(v14))
    glam_s_v16 = Finch.Scalar{0, Int64}(glam_scalar_value(v16))
    glam_s_v18 = Finch.Scalar{0, Int64}(glam_scalar_value(v18))
    glam_s_v19 = Finch.Scalar{0, Int64}(glam_scalar_value(v19))
    glam_results = kernel_ae216fd282c84590bab7be31624fb983_scalars(v0, v1, v2, v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, v9, v10, v11, v12, v13, glam_s_v14, v15, glam_s_v16, v17, glam_s_v18, glam_s_v19, v20, v21)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v16, glam_s_v16)
    glam_scalar_store!(v18, glam_s_v18)
    glam_scalar_store!(v19, glam_s_v19)
    return map(x -> x === glam_s_v19 ? v19 : x === glam_s_v18 ? v18 : x === glam_s_v16 ? v16 : x === glam_s_v14 ? v14 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 8
# arguments: #unvisited_stored#24598 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#24599 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#24600 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#24601 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#24560_alt#24635 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#24647 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24662 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24677 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24692 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24560 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24571 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#24587 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#24592 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_to_sparse#24602 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#24560_alt#24635, #G_stored#24647, #G_stored#24662, #G_stored#24677, #G_stored#24692, #frontier#24560, #frontier_alt#24571, #unvisited_alt#24587, #unvisited_to_sparse#24602, #unvisited_use_dense#24592, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_faa6e00abb5240deaa0a57c89bb3f25b_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
        v22[] := ((v0[] * v1[]) > (0.04 * (v2[] * v3[])))
        v23 .= false
        v23[] <<Finch.initwrite(false)>>= !(v22[])
        return v4,v5,v6,v7,v8,v9,v10,v11,v23,v22,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21
    end
end)

function kernel_faa6e00abb5240deaa0a57c89bb3f25b(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23)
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
    glam_results = kernel_faa6e00abb5240deaa0a57c89bb3f25b_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, v9, v10, v11, v12, v13, v14, v15, glam_s_v16, v17, glam_s_v18, v19, v20, v21, glam_s_v22, glam_s_v23)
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
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#24560_alt#24635 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#24647 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24662 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24677 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24692 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24560 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24571 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#24592 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#24587 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#24560_alt#24635, #G_stored#24647, #G_stored#24662, #G_stored#24677, #G_stored#24692, #frontier#24560, #frontier_alt#24571, #unvisited_alt#24587, #unvisited_use_dense#24592, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_0285fb7323ca4a4a8fa8bee3cafab58d_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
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

function kernel_0285fb7323ca4a4a8fa8bee3cafab58d(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20)
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v8 = Finch.Scalar{false, Bool}(glam_scalar_value(v8))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_s_v15 = Finch.Scalar{0, Int64}(glam_scalar_value(v15))
    glam_results = kernel_0285fb7323ca4a4a8fa8bee3cafab58d_scalars(v0, v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, v7, glam_s_v8, v9, v10, v11, v12, glam_s_v13, v14, glam_s_v15, v16, v17, v18, v19, v20)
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
# arguments: paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24571 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#24560_alt#24635 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#24647 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24662 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24677 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24692 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24560 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#24592 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#24587 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#24560_alt#24635, #G_stored#24647, #G_stored#24662, #G_stored#24677, #G_stored#24692, #frontier#24560, #frontier_alt#24571, #unvisited_alt#24587, #unvisited_use_dense#24592, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Scalar{false, Bool}(false)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v14 = Finch.Scalar{0, Int64}(0)
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Scalar{0, Int64}(0)
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v19 = 1
        v20 = 1
    Finch.@finch_kernel function kernel_ee7c6120717b4e61bb02b358995161db_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v18 .= false
        for v44 = 1:v19
            for v45 = 1:v20
                let v46 = v2[v45,v44]
                    let v47 = v1[v45,v44]
                        v0[v45,v44] += v47
                        if !isequal(Finch.and(v46,isequal(v47,0.0)),false)
                            v18[v45,v44] <<Finch.initwrite(false)>>= Finch.and(v46,isequal(v47,0.0))
                        end
                    end
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v1,v18,v9,v10,v11,v12,v13,v14,v15,v16,v0,v2,v17
    end
end)

function kernel_ee7c6120717b4e61bb02b358995161db(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20)
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v9 = Finch.Scalar{false, Bool}(glam_scalar_value(v9))
    glam_s_v14 = Finch.Scalar{0, Int64}(glam_scalar_value(v14))
    glam_s_v16 = Finch.Scalar{0, Int64}(glam_scalar_value(v16))
    glam_results = kernel_ee7c6120717b4e61bb02b358995161db_scalars(v0, v1, v2, v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, v10, v11, v12, v13, glam_s_v14, v15, glam_s_v16, v17, v18, v19, v20)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v16, glam_s_v16)
    return map(x -> x === glam_s_v16 ? v16 : x === glam_s_v14 ? v14 : x === glam_s_v9 ? v9 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 11
# arguments: ##unvisited_alt#24587_stored#24605 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##unvisited_alt#24587_stored#24606 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#24603 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#24604 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#24560_alt#24635 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#24647 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24662 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24677 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24692 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24560 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24571 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#24587 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_est#24607 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_use_dense#24592 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#24560_alt#24635, #G_stored#24647, #G_stored#24662, #G_stored#24677, #G_stored#24692, #frontier#24560, #frontier_alt#24571, #unvisited_alt#24587, #unvisited_use_dense#24592, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_54ce10a22f3d47ba88d387a4806f343d

# block kernel 12
# arguments: paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24571 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#24587 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#24560_alt#24635 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#24647 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24662 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24677 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24692 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24560 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #unvisited_nnz_count#24591 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##frontier#24560_alt#24635, #G_stored#24647, #G_stored#24662, #G_stored#24677, #G_stored#24692, #frontier#24560, #frontier_alt#24571, #unvisited_alt#24587, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, #unvisited_nnz_count#24591
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Scalar{0, Int64}(0)
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v18 = Finch.Scalar{0, Int64}(0)
        v19 = 1
        v20 = 1
    Finch.@finch_kernel function kernel_d7029792e3e0410bac60f7be6c72b725_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v17 .= false
        v18 .= 0
        for v44 = 1:v19
            for v45 = 1:v20
                let v46 = v2[v45,v44]
                    let v47 = v1[v45,v44]
                        v0[v45,v44] += v47
                        v17[v45,v44] <<Finch.initwrite(false)>>= Finch.and(v46,isequal(v47,0.0))
                        v18[] += !isequal(Finch.and(v46,isequal(v47,0.0)),false)
                    end
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v1,v2,v9,v10,v11,v12,v13,v14,v15,v0,v17,v16,v18
    end
end)

function kernel_d7029792e3e0410bac60f7be6c72b725(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20)
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_s_v15 = Finch.Scalar{0, Int64}(glam_scalar_value(v15))
    glam_s_v18 = Finch.Scalar{0, Int64}(glam_scalar_value(v18))
    glam_results = kernel_d7029792e3e0410bac60f7be6c72b725_scalars(v0, v1, v2, v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, v9, v10, v11, v12, glam_s_v13, v14, glam_s_v15, v16, v17, glam_s_v18, v19, v20)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v18, glam_s_v18)
    return map(x -> x === glam_s_v18 ? v18 : x === glam_s_v15 ? v15 : x === glam_s_v13 ? v13 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 13
# arguments: #unvisited_stored#24608 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#24609 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#24610 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#24611 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#24560_alt#24635 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#24647 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24662 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24677 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24692 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24560 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24571 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#24587 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#24592 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_to_sparse#24612 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#24560_alt#24635, #G_stored#24647, #G_stored#24662, #G_stored#24677, #G_stored#24692, #frontier#24560, #frontier_alt#24571, #unvisited_alt#24587, #unvisited_to_sparse#24612, #unvisited_use_dense#24592, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_faa6e00abb5240deaa0a57c89bb3f25b

# block kernel 14
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#24560_alt#24635 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#24647 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24662 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24677 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24692 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24560 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24571 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#24592 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#24587 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#24560_alt#24635, #G_stored#24647, #G_stored#24662, #G_stored#24677, #G_stored#24692, #frontier#24560, #frontier_alt#24571, #unvisited_alt#24587, #unvisited_use_dense#24592, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_0285fb7323ca4a4a8fa8bee3cafab58d

# block kernel 15
# arguments: paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24571 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#24587 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#24560_alt#24635 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#24647 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24662 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24677 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24692 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24560 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#24592 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##frontier#24560_alt#24635, #G_stored#24647, #G_stored#24662, #G_stored#24677, #G_stored#24692, #frontier#24560, #frontier_alt#24571, #unvisited_alt#24587, #unvisited_use_dense#24592, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Scalar{false, Bool}(false)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v14 = Finch.Scalar{0, Int64}(0)
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Scalar{0, Int64}(0)
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v19 = 1
        v20 = 1
    Finch.@finch_kernel function kernel_6c99375cfdbf42419570c696f6c4a437_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        for v44 = 1:v19
            for v45 = 1:v20
                let v46 = v1[v45,v44]
                    v0[v45,v44] += v46
                    v2[v45,v44] &= isequal(v46,0.0)
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v1,v2,v9,v10,v11,v12,v13,v14,v15,v16,v0,v17,v18
    end
end)

function kernel_6c99375cfdbf42419570c696f6c4a437(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20)
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v9 = Finch.Scalar{false, Bool}(glam_scalar_value(v9))
    glam_s_v14 = Finch.Scalar{0, Int64}(glam_scalar_value(v14))
    glam_s_v16 = Finch.Scalar{0, Int64}(glam_scalar_value(v16))
    glam_results = kernel_6c99375cfdbf42419570c696f6c4a437_scalars(v0, v1, v2, v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, v10, v11, v12, v13, glam_s_v14, v15, glam_s_v16, v17, v18, v19, v20)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v16, glam_s_v16)
    return map(x -> x === glam_s_v16 ? v16 : x === glam_s_v14 ? v14 : x === glam_s_v9 ? v9 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 16
# arguments: #unvisited_use_dense#24592 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#24560_alt#24635 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#24647 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24662 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24677 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24692 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24560 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24571 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#24587 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_dense#24590 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#24560_alt#24635, #G_stored#24647, #G_stored#24662, #G_stored#24677, #G_stored#24692, #frontier#24560, #frontier_alt#24571, #unvisited_alt#24587, #unvisited_in_dense#24590, #unvisited_use_dense#24592, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_14c8b953d9934369b1c3cd5adc12f0d0_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v19 .= false
        v19[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v5,v6,v7,v8,v19,v0,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18
    end
end)

function kernel_14c8b953d9934369b1c3cd5adc12f0d0(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_s_v15 = Finch.Scalar{0, Int64}(glam_scalar_value(v15))
    glam_s_v19 = Finch.Scalar{false, Bool}(glam_scalar_value(v19))
    glam_results = kernel_14c8b953d9934369b1c3cd5adc12f0d0_scalars(glam_s_v0, v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, v7, v8, v9, v10, v11, v12, glam_s_v13, v14, glam_s_v15, v16, v17, v18, glam_s_v19)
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
# arguments: ##frontier_alt#24571_size#24643 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_stored#24644 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#24571_size#24645 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_size#24646 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#24647 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#24648 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#24560_alt#24635_size#24641 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#24560_alt#24635_size#24642 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#24560_alt#24635 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#24662 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24677 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24692 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24560 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24571 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#24587 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#24590 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24560_est#24649 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24560_use_dense#24640 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#24560_alt#24635, ##frontier#24560_use_dense#24640, #G_stored#24647, #G_stored#24662, #G_stored#24677, #G_stored#24692, #frontier#24560, #frontier_alt#24571, #unvisited_alt#24587, #unvisited_in_dense#24590, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_32de6e7b268c47fd8663478334169e32_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27)
        v26[] := min(((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)) * max(min(v4[],v5[]),1)),(v6[] * v7[]))
        v27[] := (v26[] > (0.04 * (v6[] * v7[])))
        return v8,v27,v4,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25
    end
end)

function kernel_32de6e7b268c47fd8663478334169e32(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27)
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
    glam_results = kernel_32de6e7b268c47fd8663478334169e32_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, v12, v13, v14, glam_s_v15, v16, v17, v18, v19, glam_s_v20, v21, glam_s_v22, v23, v24, v25, glam_s_v26, glam_s_v27)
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
# arguments: #frontier_alt#24571 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_stored#24647 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24662 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24677 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24692 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24560 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#24587 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#24590 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24560_alt#24635 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ###frontier#24560_alt#24635_nnz_count#24639 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##frontier#24560_alt#24635, #G_stored#24647, #G_stored#24662, #G_stored#24677, #G_stored#24692, #frontier#24560, #frontier_alt#24571, #unvisited_alt#24587, #unvisited_in_dense#24590, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ###frontier#24560_alt#24635_nnz_count#24639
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
    Finch.@finch_kernel function kernel_d0c0da2681e24b81a6b179b1600e5d63_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v23)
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

function kernel_d0c0da2681e24b81a6b179b1600e5d63(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v23)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v9 = Finch.Scalar{false, Bool}(glam_scalar_value(v9))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_s_v15 = Finch.Scalar{0, Int64}(glam_scalar_value(v15))
    glam_s_v19 = Finch.Scalar{0, Int64}(glam_scalar_value(v19))
    glam_results = kernel_d0c0da2681e24b81a6b179b1600e5d63_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, v8, glam_s_v9, v10, v11, v12, glam_s_v13, v14, glam_s_v15, v16, v17, v18, glam_s_v19, v20, v21, v23)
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
# arguments: ###frontier#24560_alt#24635_stored#24650 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#24560_alt#24635_stored#24651 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#24560_alt#24635_size#24652 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#24560_alt#24635_size#24653 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#24560_alt#24635 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#24647 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24662 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24677 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24692 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24560 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24571 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#24587 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#24590 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24560_use_dense#24640 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#24560_to_sparse#24654 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#24560_alt#24635, ##frontier#24560_to_sparse#24654, ##frontier#24560_use_dense#24640, #G_stored#24647, #G_stored#24662, #G_stored#24677, #G_stored#24692, #frontier#24560, #frontier_alt#24571, #unvisited_alt#24587, #unvisited_in_dense#24590, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_2a5ad12cc7894f8d9cad11bf5d2c2fe7_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
        v23[] := ((v0[] * v1[]) > (0.04 * (v2[] * v3[])))
        v24 .= false
        v24[] <<Finch.initwrite(false)>>= !(v23[])
        return v4,v24,v23,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22
    end
end)

function kernel_2a5ad12cc7894f8d9cad11bf5d2c2fe7(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24)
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
    glam_results = kernel_2a5ad12cc7894f8d9cad11bf5d2c2fe7_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, v9, v10, v11, glam_s_v12, v13, v14, v15, v16, glam_s_v17, v18, glam_s_v19, v20, v21, v22, glam_s_v23, glam_s_v24)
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
# arguments: ##frontier#24560_alt#24635 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24560_use_dense#24640 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#24647 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24662 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24677 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24692 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#24571 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#24587 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#24590 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#24560 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##frontier#24560_alt#24635, ##frontier#24560_use_dense#24640, #G_stored#24647, #G_stored#24662, #G_stored#24677, #G_stored#24692, #frontier#24560, #frontier_alt#24571, #unvisited_alt#24587, #unvisited_in_dense#24590, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_5eca17589c1948edad48f6edc92b83ef_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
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

function kernel_5eca17589c1948edad48f6edc92b83ef(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21)
    glam_s_v1 = Finch.Scalar{false, Bool}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v8 = Finch.Scalar{false, Bool}(glam_scalar_value(v8))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_s_v15 = Finch.Scalar{0, Int64}(glam_scalar_value(v15))
    glam_results = kernel_5eca17589c1948edad48f6edc92b83ef_scalars(v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, v7, glam_s_v8, v9, v10, v11, v12, glam_s_v13, v14, glam_s_v15, v16, v17, v18, v19, v20, v21)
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
# arguments: #frontier_alt#24571 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#24560_alt#24635 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24560_use_dense#24640 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#24647 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24662 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24677 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24692 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_alt#24587 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#24590 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#24560 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##frontier#24560_alt#24635, ##frontier#24560_use_dense#24640, #G_stored#24647, #G_stored#24662, #G_stored#24677, #G_stored#24692, #frontier#24560, #frontier_alt#24571, #unvisited_alt#24587, #unvisited_in_dense#24590, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_815533eb64384981b84166d7f65f1883_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v23)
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

function kernel_815533eb64384981b84166d7f65f1883(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v23)
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v10 = Finch.Scalar{false, Bool}(glam_scalar_value(v10))
    glam_s_v14 = Finch.Scalar{0, Int64}(glam_scalar_value(v14))
    glam_s_v16 = Finch.Scalar{0, Int64}(glam_scalar_value(v16))
    glam_results = kernel_815533eb64384981b84166d7f65f1883_scalars(v0, v1, v2, v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, v9, glam_s_v10, v11, v12, v13, glam_s_v14, v15, glam_s_v16, v17, v18, v19, v20, v21, v23)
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
# arguments: ##frontier#24560_use_dense#24640 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#24560_alt#24635 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#24647 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24662 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24677 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24692 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24560 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24571 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#24587 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#24590 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24560_in_dense#24638 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#24560_alt#24635, ##frontier#24560_in_dense#24638, #G_stored#24647, #G_stored#24662, #G_stored#24677, #G_stored#24692, #frontier#24560, #frontier_alt#24571, #unvisited_alt#24587, #unvisited_in_dense#24590, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_fc935bd7d132452ba22d6c2670706045_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v20 .= false
        v20[] <<Finch.initwrite(false)>>= v0[]
        return v1,v20,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19
    end
end)

function kernel_fc935bd7d132452ba22d6c2670706045(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v9 = Finch.Scalar{false, Bool}(glam_scalar_value(v9))
    glam_s_v14 = Finch.Scalar{0, Int64}(glam_scalar_value(v14))
    glam_s_v16 = Finch.Scalar{0, Int64}(glam_scalar_value(v16))
    glam_s_v20 = Finch.Scalar{false, Bool}(glam_scalar_value(v20))
    glam_results = kernel_fc935bd7d132452ba22d6c2670706045_scalars(glam_s_v0, v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, v7, v8, glam_s_v9, v10, v11, v12, v13, glam_s_v14, v15, glam_s_v16, v17, v18, v19, glam_s_v20)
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
# arguments: ##frontier_alt#24571_size#24658 :: FiberTensorFType(ElementLevelFType(fv=0)), ##unvisited_alt#24587_size#24659 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier_alt#24571_size#24660 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_size#24661 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#24662 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##unvisited_alt#24587_stored#24663 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#24560_alt#24635_size#24656 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#24560_alt#24635_size#24657 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#24560_alt#24635 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#24647 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24677 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24692 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24560 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24571 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#24587 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#24590 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24560_est#24664 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24560_use_dense#24655 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#24560_alt#24635, ##frontier#24560_use_dense#24655, #G_stored#24647, #G_stored#24662, #G_stored#24677, #G_stored#24692, #frontier#24560, #frontier_alt#24571, #unvisited_alt#24587, #unvisited_in_dense#24590, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_1e2bce7b836848cda7a76beb2859c003_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27)
        v26[] := min(((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)) * max(min(v4[],v5[]),1)),(v6[] * v7[]))
        v27[] := (v26[] > (0.04 * (v6[] * v7[])))
        return v8,v27,v9,v4,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25
    end
end)

function kernel_1e2bce7b836848cda7a76beb2859c003(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27)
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
    glam_results = kernel_1e2bce7b836848cda7a76beb2859c003_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, v12, v13, v14, glam_s_v15, v16, v17, v18, v19, glam_s_v20, v21, glam_s_v22, v23, v24, v25, glam_s_v26, glam_s_v27)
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
# arguments: #frontier_alt#24571 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#24587 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #G_stored#24647 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24662 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24677 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24692 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24560 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_dense#24590 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24560_alt#24635 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ###frontier#24560_alt#24635_nnz_count#24639 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##frontier#24560_alt#24635, #G_stored#24647, #G_stored#24662, #G_stored#24677, #G_stored#24692, #frontier#24560, #frontier_alt#24571, #unvisited_alt#24587, #unvisited_in_dense#24590, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ###frontier#24560_alt#24635_nnz_count#24639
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
    Finch.@finch_kernel function kernel_1f64538b2c714f3d8148071b87739b00_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v23)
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

function kernel_1f64538b2c714f3d8148071b87739b00(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v23)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v8 = Finch.Scalar{false, Bool}(glam_scalar_value(v8))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_s_v14 = Finch.Scalar{0, Int64}(glam_scalar_value(v14))
    glam_s_v19 = Finch.Scalar{0, Int64}(glam_scalar_value(v19))
    glam_results = kernel_1f64538b2c714f3d8148071b87739b00_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, glam_s_v8, v9, v10, v11, glam_s_v12, v13, glam_s_v14, v15, v16, v17, v18, glam_s_v19, v20, v21, v23)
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
# arguments: ###frontier#24560_alt#24635_stored#24665 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#24560_alt#24635_stored#24666 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#24560_alt#24635_size#24667 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#24560_alt#24635_size#24668 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#24560_alt#24635 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#24647 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24662 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24677 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24692 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24560 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24571 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#24587 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#24590 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24560_use_dense#24655 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#24560_to_sparse#24669 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#24560_alt#24635, ##frontier#24560_to_sparse#24669, ##frontier#24560_use_dense#24655, #G_stored#24647, #G_stored#24662, #G_stored#24677, #G_stored#24692, #frontier#24560, #frontier_alt#24571, #unvisited_alt#24587, #unvisited_in_dense#24590, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_2a5ad12cc7894f8d9cad11bf5d2c2fe7

# block kernel 26
# arguments: ##frontier#24560_alt#24635 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24560_use_dense#24655 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#24647 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24662 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24677 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24692 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#24571 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#24587 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#24590 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#24560 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##frontier#24560_alt#24635, ##frontier#24560_use_dense#24655, #G_stored#24647, #G_stored#24662, #G_stored#24677, #G_stored#24692, #frontier#24560, #frontier_alt#24571, #unvisited_alt#24587, #unvisited_in_dense#24590, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_5eca17589c1948edad48f6edc92b83ef

# block kernel 27
# arguments: #frontier_alt#24571 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#24587 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#24560_alt#24635 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24560_use_dense#24655 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#24647 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24662 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24677 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24692 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_in_dense#24590 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#24560 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##frontier#24560_alt#24635, ##frontier#24560_use_dense#24655, #G_stored#24647, #G_stored#24662, #G_stored#24677, #G_stored#24692, #frontier#24560, #frontier_alt#24571, #unvisited_alt#24587, #unvisited_in_dense#24590, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_5c929f4726394b15a56c21a380f8cf74_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v23)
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

function kernel_5c929f4726394b15a56c21a380f8cf74(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v23)
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{false, Bool}(glam_scalar_value(v9))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_s_v15 = Finch.Scalar{0, Int64}(glam_scalar_value(v15))
    glam_results = kernel_5c929f4726394b15a56c21a380f8cf74_scalars(v0, v1, v2, v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, v10, v11, v12, glam_s_v13, v14, glam_s_v15, v16, v17, v18, v19, v20, v21, v23)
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
# arguments: ##frontier#24560_use_dense#24655 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#24560_alt#24635 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#24647 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24662 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24677 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24692 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24560 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24571 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#24587 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#24590 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24560_in_dense#24638 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#24560_alt#24635, ##frontier#24560_in_dense#24638, #G_stored#24647, #G_stored#24662, #G_stored#24677, #G_stored#24692, #frontier#24560, #frontier_alt#24571, #unvisited_alt#24587, #unvisited_in_dense#24590, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_fc935bd7d132452ba22d6c2670706045

# block kernel 29
# arguments: d :: FiberTensorFType(ElementLevelFType(fv=0)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24560_alt#24635 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#24647 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24662 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24677 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24692 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24560 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24571 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#24587 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#24590 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #init_arg#24567 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##frontier#24560_alt#24635, #G_stored#24647, #G_stored#24662, #G_stored#24677, #G_stored#24692, #frontier#24560, #frontier_alt#24571, #unvisited_alt#24587, #unvisited_in_dense#24590, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Scalar{0, Int64}(0)
        v1 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Scalar{false, Bool}(false)
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v15 = Finch.Scalar{0, Int64}(0)
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Scalar{0, Int64}(0)
        v23 = 1
        v24 = 1
    Finch.@finch_kernel function kernel_ec24419eb36f443da92a4b0ace051235_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v23,v24)
        v19[] := (v0[] - 1)
        for v45 = 1:v23
            for v46 = 1:v24
                let v47 = v2[v46,v45]
                    if !isequal((v47 > 0.0),false)
                        v1[v46,v45,identity(v19[] + 1)] <<Finch.initwrite(false)>>= (v47 > 0.0)
                    end
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v1,v13,v14,v0,v2,v15,v16,v17,v18
    end
end)

function kernel_ec24419eb36f443da92a4b0ace051235(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v23, v24)
    glam_s_v0 = Finch.Scalar{0, Int64}(glam_scalar_value(v0))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_s_v15 = Finch.Scalar{0, Int64}(glam_scalar_value(v15))
    glam_s_v19 = Finch.Scalar{0, Int64}(glam_scalar_value(v19))
    glam_results = kernel_ec24419eb36f443da92a4b0ace051235_scalars(glam_s_v0, v1, v2, v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, v9, v10, glam_s_v11, v12, v13, v14, glam_s_v15, v16, v17, v18, glam_s_v19, v23, v24)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v19, glam_s_v19)
    return map(x -> x === glam_s_v19 ? v19 : x === glam_s_v15 ? v15 : x === glam_s_v11 ? v11 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 30
# arguments: #unvisited_stored#24616 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#24617 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#24614 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#24615 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#24560_alt#24635 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#24647 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24662 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24677 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24692 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24560 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24571 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#24587 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_est#24618 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_use_dense#24613 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#24560_alt#24635, #G_stored#24647, #G_stored#24662, #G_stored#24677, #G_stored#24692, #frontier#24560, #frontier_alt#24571, #unvisited_alt#24587, #unvisited_use_dense#24613, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_54ce10a22f3d47ba88d387a4806f343d

# block kernel 31
# arguments: paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#24560_alt#24635 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#24647 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24662 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24677 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24692 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24560 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24571 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#24587 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_nnz_count#24591 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_nnz_delta#26910 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##frontier#24560_alt#24635, #G_stored#24647, #G_stored#24662, #G_stored#24677, #G_stored#24692, #frontier#24560, #frontier_alt#24571, #unvisited_alt#24587, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, #unvisited_nnz_count#24591
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v15 = Finch.Scalar{0, Int64}(0)
        v16 = Finch.Scalar{0, Int64}(0)
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Scalar{0, Int64}(0)
        v19 = Finch.Scalar{0, Int64}(0)
        v20 = 1
        v21 = 1
    Finch.@finch_kernel function kernel_5d5c13fbb66f49cd8a6b1edf70f9cd7f_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        v19 .= 0
        for v45 = 1:v20
            for v46 = 1:v21
                let v47 = v1[v46,v45]
                    v0[v46,v45] += v47
                    v19[] += Finch.and(v2[v46,v45],!(isequal(v47,0.0)))
                end
            end
        end
        v18[] += -(v19[])
        for v48 = 1:v20
            for v49 = 1:v21
                v2[v49,v48] &= isequal(v1[v49,v48],0.0)
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v1,v16,v0,v2,v17,v18
    end
end)

function kernel_5d5c13fbb66f49cd8a6b1edf70f9cd7f(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21)
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v15 = Finch.Scalar{0, Int64}(glam_scalar_value(v15))
    glam_s_v16 = Finch.Scalar{0, Int64}(glam_scalar_value(v16))
    glam_s_v18 = Finch.Scalar{0, Int64}(glam_scalar_value(v18))
    glam_s_v19 = Finch.Scalar{0, Int64}(glam_scalar_value(v19))
    glam_results = kernel_5d5c13fbb66f49cd8a6b1edf70f9cd7f_scalars(v0, v1, v2, v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, v9, v10, v11, v12, v13, v14, glam_s_v15, glam_s_v16, v17, glam_s_v18, glam_s_v19, v20, v21)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v16, glam_s_v16)
    glam_scalar_store!(v18, glam_s_v18)
    glam_scalar_store!(v19, glam_s_v19)
    return map(x -> x === glam_s_v19 ? v19 : x === glam_s_v18 ? v18 : x === glam_s_v16 ? v16 : x === glam_s_v15 ? v15 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 32
# arguments: #unvisited_stored#24619 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#24620 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#24621 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#24622 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#24560_alt#24635 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#24647 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24662 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24677 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24692 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24560 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24571 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#24587 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#24613 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_to_sparse#24623 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#24560_alt#24635, #G_stored#24647, #G_stored#24662, #G_stored#24677, #G_stored#24692, #frontier#24560, #frontier_alt#24571, #unvisited_alt#24587, #unvisited_to_sparse#24623, #unvisited_use_dense#24613, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_faa6e00abb5240deaa0a57c89bb3f25b

# block kernel 33
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#24560_alt#24635 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#24647 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24662 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24677 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24692 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24560 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24571 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#24613 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#24587 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#24560_alt#24635, #G_stored#24647, #G_stored#24662, #G_stored#24677, #G_stored#24692, #frontier#24560, #frontier_alt#24571, #unvisited_alt#24587, #unvisited_use_dense#24613, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_0285fb7323ca4a4a8fa8bee3cafab58d

# block kernel 34
# arguments: paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#24560_alt#24635 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#24647 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24662 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24677 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24692 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24560 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24571 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#24613 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#24587 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#24560_alt#24635, #G_stored#24647, #G_stored#24662, #G_stored#24677, #G_stored#24692, #frontier#24560, #frontier_alt#24571, #unvisited_alt#24587, #unvisited_use_dense#24613, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v10 = Finch.Scalar{false, Bool}(false)
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v15 = Finch.Scalar{0, Int64}(0)
        v16 = Finch.Scalar{0, Int64}(0)
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v19 = 1
        v20 = 1
    Finch.@finch_kernel function kernel_a659b04cd2474bf88c54c09b190a1b4e_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v18 .= false
        for v44 = 1:v19
            for v45 = 1:v20
                let v46 = v2[v45,v44]
                    let v47 = v1[v45,v44]
                        v0[v45,v44] += v47
                        if !isequal(Finch.and(v46,isequal(v47,0.0)),false)
                            v18[v45,v44] <<Finch.initwrite(false)>>= Finch.and(v46,isequal(v47,0.0))
                        end
                    end
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v18,v10,v11,v12,v13,v14,v15,v1,v16,v0,v2,v17
    end
end)

function kernel_a659b04cd2474bf88c54c09b190a1b4e(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20)
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v10 = Finch.Scalar{false, Bool}(glam_scalar_value(v10))
    glam_s_v15 = Finch.Scalar{0, Int64}(glam_scalar_value(v15))
    glam_s_v16 = Finch.Scalar{0, Int64}(glam_scalar_value(v16))
    glam_results = kernel_a659b04cd2474bf88c54c09b190a1b4e_scalars(v0, v1, v2, v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, v9, glam_s_v10, v11, v12, v13, v14, glam_s_v15, glam_s_v16, v17, v18, v19, v20)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v16, glam_s_v16)
    return map(x -> x === glam_s_v16 ? v16 : x === glam_s_v15 ? v15 : x === glam_s_v10 ? v10 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 35
# arguments: ##unvisited_alt#24587_stored#24626 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##unvisited_alt#24587_stored#24627 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#24624 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#24625 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#24560_alt#24635 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#24647 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24662 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24677 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24692 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24560 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24571 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#24587 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_est#24628 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_use_dense#24613 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#24560_alt#24635, #G_stored#24647, #G_stored#24662, #G_stored#24677, #G_stored#24692, #frontier#24560, #frontier_alt#24571, #unvisited_alt#24587, #unvisited_use_dense#24613, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_54ce10a22f3d47ba88d387a4806f343d

# block kernel 36
# arguments: paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#24587 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#24560_alt#24635 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#24647 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24662 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24677 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24692 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24560 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24571 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #unvisited_nnz_count#24591 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##frontier#24560_alt#24635, #G_stored#24647, #G_stored#24662, #G_stored#24677, #G_stored#24692, #frontier#24560, #frontier_alt#24571, #unvisited_alt#24587, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, #unvisited_nnz_count#24591
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v14 = Finch.Scalar{0, Int64}(0)
        v15 = Finch.Scalar{0, Int64}(0)
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v18 = Finch.Scalar{0, Int64}(0)
        v19 = 1
        v20 = 1
    Finch.@finch_kernel function kernel_a54cae44f22645b49d3ca53a8a0fd87c_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v17 .= false
        v18 .= 0
        for v44 = 1:v19
            for v45 = 1:v20
                let v46 = v2[v45,v44]
                    let v47 = v1[v45,v44]
                        v0[v45,v44] += v47
                        v17[v45,v44] <<Finch.initwrite(false)>>= Finch.and(v46,isequal(v47,0.0))
                        v18[] += !isequal(Finch.and(v46,isequal(v47,0.0)),false)
                    end
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v2,v10,v11,v12,v13,v14,v1,v15,v0,v17,v16,v18
    end
end)

function kernel_a54cae44f22645b49d3ca53a8a0fd87c(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20)
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v14 = Finch.Scalar{0, Int64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{0, Int64}(glam_scalar_value(v15))
    glam_s_v18 = Finch.Scalar{0, Int64}(glam_scalar_value(v18))
    glam_results = kernel_a54cae44f22645b49d3ca53a8a0fd87c_scalars(v0, v1, v2, v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, v9, v10, v11, v12, v13, glam_s_v14, glam_s_v15, v16, v17, glam_s_v18, v19, v20)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v18, glam_s_v18)
    return map(x -> x === glam_s_v18 ? v18 : x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 37
# arguments: #unvisited_stored#24629 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#24630 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#24631 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#24632 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#24560_alt#24635 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#24647 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24662 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24677 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24692 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24560 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24571 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#24587 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#24613 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_to_sparse#24633 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#24560_alt#24635, #G_stored#24647, #G_stored#24662, #G_stored#24677, #G_stored#24692, #frontier#24560, #frontier_alt#24571, #unvisited_alt#24587, #unvisited_to_sparse#24633, #unvisited_use_dense#24613, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_faa6e00abb5240deaa0a57c89bb3f25b

# block kernel 38
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#24560_alt#24635 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#24647 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24662 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24677 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24692 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24560 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24571 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#24613 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#24587 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#24560_alt#24635, #G_stored#24647, #G_stored#24662, #G_stored#24677, #G_stored#24692, #frontier#24560, #frontier_alt#24571, #unvisited_alt#24587, #unvisited_use_dense#24613, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_0285fb7323ca4a4a8fa8bee3cafab58d

# block kernel 39
# arguments: paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#24587 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#24560_alt#24635 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#24647 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24662 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24677 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24692 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24560 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24571 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#24613 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##frontier#24560_alt#24635, #G_stored#24647, #G_stored#24662, #G_stored#24677, #G_stored#24692, #frontier#24560, #frontier_alt#24571, #unvisited_alt#24587, #unvisited_use_dense#24613, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v10 = Finch.Scalar{false, Bool}(false)
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v15 = Finch.Scalar{0, Int64}(0)
        v16 = Finch.Scalar{0, Int64}(0)
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v19 = 1
        v20 = 1
    Finch.@finch_kernel function kernel_aec059eabcb84a07a03b7b16092e2310_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        for v44 = 1:v19
            for v45 = 1:v20
                let v46 = v1[v45,v44]
                    v0[v45,v44] += v46
                    v2[v45,v44] &= isequal(v46,0.0)
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v2,v10,v11,v12,v13,v14,v15,v1,v16,v0,v17,v18
    end
end)

function kernel_aec059eabcb84a07a03b7b16092e2310(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20)
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v10 = Finch.Scalar{false, Bool}(glam_scalar_value(v10))
    glam_s_v15 = Finch.Scalar{0, Int64}(glam_scalar_value(v15))
    glam_s_v16 = Finch.Scalar{0, Int64}(glam_scalar_value(v16))
    glam_results = kernel_aec059eabcb84a07a03b7b16092e2310_scalars(v0, v1, v2, v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, v9, glam_s_v10, v11, v12, v13, v14, glam_s_v15, glam_s_v16, v17, v18, v19, v20)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v16, glam_s_v16)
    return map(x -> x === glam_s_v16 ? v16 : x === glam_s_v15 ? v15 : x === glam_s_v10 ? v10 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 40
# arguments: #unvisited_use_dense#24613 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#24560_alt#24635 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#24647 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24662 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24677 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24692 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24560 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24571 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#24587 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_dense#24590 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#24560_alt#24635, #G_stored#24647, #G_stored#24662, #G_stored#24677, #G_stored#24692, #frontier#24560, #frontier_alt#24571, #unvisited_alt#24587, #unvisited_in_dense#24590, #unvisited_use_dense#24613, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_14c8b953d9934369b1c3cd5adc12f0d0

# block kernel 41
# arguments: #frontier_stored#24673 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#24674 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_stored#24675 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_size#24676 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#24677 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#24678 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#24560_alt#24635_size#24671 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#24560_alt#24635_size#24672 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#24560_alt#24635 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#24647 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24662 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24692 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24560 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24571 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#24587 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#24590 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24560_est#24679 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24560_use_dense#24670 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#24560_alt#24635, ##frontier#24560_use_dense#24670, #G_stored#24647, #G_stored#24662, #G_stored#24677, #G_stored#24692, #frontier#24560, #frontier_alt#24571, #unvisited_alt#24587, #unvisited_in_dense#24590, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_8610681176254d7699286ec54e1110ab_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27)
        v26[] := min(((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)) * max(min(v4[],v5[]),1)),(v6[] * v7[]))
        v27[] := (v26[] > (0.04 * (v6[] * v7[])))
        return v8,v27,v9,v10,v4,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25
    end
end)

function kernel_8610681176254d7699286ec54e1110ab(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27)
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
    glam_results = kernel_8610681176254d7699286ec54e1110ab_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, v12, v13, v14, glam_s_v15, v16, v17, v18, v19, glam_s_v20, v21, glam_s_v22, v23, v24, v25, glam_s_v26, glam_s_v27)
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
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_stored#24647 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24662 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24677 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24692 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24560 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24571 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#24587 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#24590 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24560_alt#24635 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ###frontier#24560_alt#24635_nnz_count#24639 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##frontier#24560_alt#24635, #G_stored#24647, #G_stored#24662, #G_stored#24677, #G_stored#24692, #frontier#24560, #frontier_alt#24571, #unvisited_alt#24587, #unvisited_in_dense#24590, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ###frontier#24560_alt#24635_nnz_count#24639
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
    Finch.@finch_kernel function kernel_c59bd1115453450a80c9ea81b1514c40_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v23)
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

function kernel_c59bd1115453450a80c9ea81b1514c40(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v23)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v10 = Finch.Scalar{false, Bool}(glam_scalar_value(v10))
    glam_s_v14 = Finch.Scalar{0, Int64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{0, Int64}(glam_scalar_value(v15))
    glam_s_v19 = Finch.Scalar{0, Int64}(glam_scalar_value(v19))
    glam_results = kernel_c59bd1115453450a80c9ea81b1514c40_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, v8, v9, glam_s_v10, v11, v12, v13, glam_s_v14, glam_s_v15, v16, v17, v18, glam_s_v19, v20, v21, v23)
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
# arguments: ###frontier#24560_alt#24635_stored#24680 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#24560_alt#24635_stored#24681 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#24560_alt#24635_size#24682 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#24560_alt#24635_size#24683 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#24560_alt#24635 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#24647 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24662 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24677 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24692 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24560 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24571 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#24587 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#24590 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24560_use_dense#24670 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#24560_to_sparse#24684 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#24560_alt#24635, ##frontier#24560_to_sparse#24684, ##frontier#24560_use_dense#24670, #G_stored#24647, #G_stored#24662, #G_stored#24677, #G_stored#24692, #frontier#24560, #frontier_alt#24571, #unvisited_alt#24587, #unvisited_in_dense#24590, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_2a5ad12cc7894f8d9cad11bf5d2c2fe7

# block kernel 44
# arguments: ##frontier#24560_alt#24635 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24560_use_dense#24670 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#24647 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24662 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24677 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24692 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#24571 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#24587 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#24590 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#24560 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##frontier#24560_alt#24635, ##frontier#24560_use_dense#24670, #G_stored#24647, #G_stored#24662, #G_stored#24677, #G_stored#24692, #frontier#24560, #frontier_alt#24571, #unvisited_alt#24587, #unvisited_in_dense#24590, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_5eca17589c1948edad48f6edc92b83ef

# block kernel 45
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#24560_alt#24635 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24560_use_dense#24670 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#24647 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24662 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24677 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24692 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#24571 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#24587 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#24590 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#24560 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##frontier#24560_alt#24635, ##frontier#24560_use_dense#24670, #G_stored#24647, #G_stored#24662, #G_stored#24677, #G_stored#24692, #frontier#24560, #frontier_alt#24571, #unvisited_alt#24587, #unvisited_in_dense#24590, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_b384327476a849fba3ce545e3c20ba24_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v23)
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

function kernel_b384327476a849fba3ce545e3c20ba24(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v23)
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_s_v15 = Finch.Scalar{0, Int64}(glam_scalar_value(v15))
    glam_s_v16 = Finch.Scalar{0, Int64}(glam_scalar_value(v16))
    glam_results = kernel_b384327476a849fba3ce545e3c20ba24_scalars(v0, v1, v2, v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, v9, v10, glam_s_v11, v12, v13, v14, glam_s_v15, glam_s_v16, v17, v18, v19, v20, v21, v23)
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
# arguments: ##frontier#24560_use_dense#24670 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#24560_alt#24635 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#24647 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24662 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24677 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24692 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24560 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24571 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#24587 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#24590 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24560_in_dense#24638 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#24560_alt#24635, ##frontier#24560_in_dense#24638, #G_stored#24647, #G_stored#24662, #G_stored#24677, #G_stored#24692, #frontier#24560, #frontier_alt#24571, #unvisited_alt#24587, #unvisited_in_dense#24590, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_fc935bd7d132452ba22d6c2670706045

# block kernel 47
# arguments: #frontier_stored#24688 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##unvisited_alt#24587_size#24689 :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_stored#24690 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_size#24691 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#24692 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##unvisited_alt#24587_stored#24693 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#24560_alt#24635_size#24686 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#24560_alt#24635_size#24687 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#24560_alt#24635 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#24647 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24662 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24677 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24560 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24571 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#24587 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#24590 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24560_est#24694 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24560_use_dense#24685 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#24560_alt#24635, ##frontier#24560_use_dense#24685, #G_stored#24647, #G_stored#24662, #G_stored#24677, #G_stored#24692, #frontier#24560, #frontier_alt#24571, #unvisited_alt#24587, #unvisited_in_dense#24590, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_1f8eeb6527944148b9d6ee64e494f094_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27)
        v26[] := min(((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)) * max(min(v4[],v5[]),1)),(v6[] * v7[]))
        v27[] := (v26[] > (0.04 * (v6[] * v7[])))
        return v8,v27,v9,v10,v11,v4,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25
    end
end)

function kernel_1f8eeb6527944148b9d6ee64e494f094(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27)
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
    glam_results = kernel_1f8eeb6527944148b9d6ee64e494f094_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, v12, v13, v14, glam_s_v15, v16, v17, v18, v19, glam_s_v20, v21, glam_s_v22, v23, v24, v25, glam_s_v26, glam_s_v27)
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
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#24587 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #G_stored#24647 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24662 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24677 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24692 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24560 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24571 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_dense#24590 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24560_alt#24635 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ###frontier#24560_alt#24635_nnz_count#24639 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##frontier#24560_alt#24635, #G_stored#24647, #G_stored#24662, #G_stored#24677, #G_stored#24692, #frontier#24560, #frontier_alt#24571, #unvisited_alt#24587, #unvisited_in_dense#24590, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ###frontier#24560_alt#24635_nnz_count#24639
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
    Finch.@finch_kernel function kernel_2240fbc68aca4f70892c2662f35fbeeb_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v23)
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

function kernel_2240fbc68aca4f70892c2662f35fbeeb(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v23)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v9 = Finch.Scalar{false, Bool}(glam_scalar_value(v9))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0, Int64}(glam_scalar_value(v14))
    glam_s_v19 = Finch.Scalar{0, Int64}(glam_scalar_value(v19))
    glam_results = kernel_2240fbc68aca4f70892c2662f35fbeeb_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, v8, glam_s_v9, v10, v11, v12, glam_s_v13, glam_s_v14, v15, v16, v17, v18, glam_s_v19, v20, v21, v23)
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
# arguments: ###frontier#24560_alt#24635_stored#24695 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#24560_alt#24635_stored#24696 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#24560_alt#24635_size#24697 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#24560_alt#24635_size#24698 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#24560_alt#24635 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#24647 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24662 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24677 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24692 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24560 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24571 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#24587 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#24590 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24560_use_dense#24685 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#24560_to_sparse#24699 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#24560_alt#24635, ##frontier#24560_to_sparse#24699, ##frontier#24560_use_dense#24685, #G_stored#24647, #G_stored#24662, #G_stored#24677, #G_stored#24692, #frontier#24560, #frontier_alt#24571, #unvisited_alt#24587, #unvisited_in_dense#24590, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_2a5ad12cc7894f8d9cad11bf5d2c2fe7

# block kernel 50
# arguments: ##frontier#24560_alt#24635 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24560_use_dense#24685 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#24647 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24662 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24677 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24692 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#24571 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#24587 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#24590 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#24560 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##frontier#24560_alt#24635, ##frontier#24560_use_dense#24685, #G_stored#24647, #G_stored#24662, #G_stored#24677, #G_stored#24692, #frontier#24560, #frontier_alt#24571, #unvisited_alt#24587, #unvisited_in_dense#24590, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_5eca17589c1948edad48f6edc92b83ef

# block kernel 51
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#24587 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#24560_alt#24635 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24560_use_dense#24685 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#24647 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24662 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24677 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24692 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#24571 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_dense#24590 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#24560 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##frontier#24560_alt#24635, ##frontier#24560_use_dense#24685, #G_stored#24647, #G_stored#24662, #G_stored#24677, #G_stored#24692, #frontier#24560, #frontier_alt#24571, #unvisited_alt#24587, #unvisited_in_dense#24590, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_1be52e3461594f29b493a076b5f00046_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v23)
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

function kernel_1be52e3461594f29b493a076b5f00046(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v23)
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v10 = Finch.Scalar{false, Bool}(glam_scalar_value(v10))
    glam_s_v14 = Finch.Scalar{0, Int64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{0, Int64}(glam_scalar_value(v15))
    glam_results = kernel_1be52e3461594f29b493a076b5f00046_scalars(v0, v1, v2, v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, v9, glam_s_v10, v11, v12, v13, glam_s_v14, glam_s_v15, v16, v17, v18, v19, v20, v21, v23)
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
# arguments: ##frontier#24560_use_dense#24685 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#24560_alt#24635 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#24647 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24662 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24677 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24692 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24560 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24571 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#24587 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#24590 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24560_in_dense#24638 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#24560_alt#24635, ##frontier#24560_in_dense#24638, #G_stored#24647, #G_stored#24662, #G_stored#24677, #G_stored#24692, #frontier#24560, #frontier_alt#24571, #unvisited_alt#24587, #unvisited_in_dense#24590, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_fc935bd7d132452ba22d6c2670706045

# block kernel 53
# arguments: ##frontier#24560_stored#24579 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24560_stored#24580 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#24571_size#24577 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier_alt#24571_size#24578 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#24560_alt#24635 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24560_in_dense#24638 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#24647 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24662 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24677 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24692 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24560 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24571 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#24587 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#24590 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_est#24581 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_use_dense#24576 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#24560_alt#24635, ##frontier#24560_in_dense#24638, #G_stored#24647, #G_stored#24662, #G_stored#24677, #G_stored#24692, #frontier#24560, #frontier_alt#24571, #frontier_use_dense#24576, #unvisited_alt#24587, #unvisited_in_dense#24590, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_2b0029ad8afa46b6b7b8ca5104dc821e_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25)
        v24[] := min((max(v0[],1) * max(v1[],1)),(v2[] * v3[]))
        v25[] := (v24[] > (0.04 * (v2[] * v3[])))
        return v4,v5,v6,v7,v8,v9,v10,v11,v25,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23
    end
end)

function kernel_2b0029ad8afa46b6b7b8ca5104dc821e(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25)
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
    glam_results = kernel_2b0029ad8afa46b6b7b8ca5104dc821e_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, v10, v11, v12, glam_s_v13, v14, v15, v16, v17, glam_s_v18, v19, glam_s_v20, v21, v22, v23, glam_s_v24, glam_s_v25)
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
# arguments: ##frontier#24560_alt#24635 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24560_in_dense#24638 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#24647 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24662 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24677 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24692 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24560 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#24587 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#24590 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24571 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier_alt#24571_nnz_count#24575 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##frontier#24560_alt#24635, ##frontier#24560_in_dense#24638, #G_stored#24647, #G_stored#24662, #G_stored#24677, #G_stored#24692, #frontier#24560, #frontier_alt#24571, #unvisited_alt#24587, #unvisited_in_dense#24590, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ##frontier_alt#24571_nnz_count#24575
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
    Finch.@finch_kernel function kernel_9c4c5a3c1d4b48f4a663113913c2d64a_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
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

function kernel_9c4c5a3c1d4b48f4a663113913c2d64a(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22)
    glam_s_v1 = Finch.Scalar{false, Bool}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v8 = Finch.Scalar{false, Bool}(glam_scalar_value(v8))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_s_v15 = Finch.Scalar{0, Int64}(glam_scalar_value(v15))
    glam_s_v20 = Finch.Scalar{0, Int64}(glam_scalar_value(v20))
    glam_results = kernel_9c4c5a3c1d4b48f4a663113913c2d64a_scalars(v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, v7, glam_s_v8, v9, v10, v11, v12, glam_s_v13, v14, glam_s_v15, v16, v17, v18, v19, glam_s_v20, v21, v22)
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
# arguments: ##frontier_alt#24571_stored#24582 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#24571_stored#24583 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#24571_size#24584 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier_alt#24571_size#24585 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#24560_alt#24635 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24560_in_dense#24638 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#24647 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24662 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24677 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24692 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24560 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24571 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#24587 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#24590 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_use_dense#24576 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_to_sparse#24586 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#24560_alt#24635, ##frontier#24560_in_dense#24638, #G_stored#24647, #G_stored#24662, #G_stored#24677, #G_stored#24692, #frontier#24560, #frontier_alt#24571, #frontier_to_sparse#24586, #frontier_use_dense#24576, #unvisited_alt#24587, #unvisited_in_dense#24590, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_17dc83eff0f34910b773758edfe2fbbb_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25)
        v24[] := ((v0[] * v1[]) > (0.04 * (v2[] * v3[])))
        v25 .= false
        v25[] <<Finch.initwrite(false)>>= !(v24[])
        return v4,v5,v6,v7,v8,v9,v10,v11,v25,v24,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23
    end
end)

function kernel_17dc83eff0f34910b773758edfe2fbbb(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25)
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
    glam_results = kernel_17dc83eff0f34910b773758edfe2fbbb_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, v10, v11, v12, glam_s_v13, v14, v15, v16, v17, glam_s_v18, v19, glam_s_v20, v21, v22, v23, glam_s_v24, glam_s_v25)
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
# arguments: ##frontier#24560_alt#24635 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24560_in_dense#24638 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#24647 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24662 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24677 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24692 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24560 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24571 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_use_dense#24576 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#24587 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#24590 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##frontier#24560_alt#24635, ##frontier#24560_in_dense#24638, #G_stored#24647, #G_stored#24662, #G_stored#24677, #G_stored#24692, #frontier#24560, #frontier_alt#24571, #frontier_use_dense#24576, #unvisited_alt#24587, #unvisited_in_dense#24590, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_0dece390ebbc44cb8bd5de9f87731c20_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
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

function kernel_0dece390ebbc44cb8bd5de9f87731c20(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22)
    glam_s_v1 = Finch.Scalar{false, Bool}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v8 = Finch.Scalar{false, Bool}(glam_scalar_value(v8))
    glam_s_v10 = Finch.Scalar{false, Bool}(glam_scalar_value(v10))
    glam_s_v15 = Finch.Scalar{0, Int64}(glam_scalar_value(v15))
    glam_s_v16 = Finch.Scalar{0, Int64}(glam_scalar_value(v16))
    glam_results = kernel_0dece390ebbc44cb8bd5de9f87731c20_scalars(v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, v7, glam_s_v8, v9, glam_s_v10, v11, v12, v13, v14, glam_s_v15, glam_s_v16, v17, v18, v19, v20, v21, v22)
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
# arguments: ##frontier#24560_alt#24635 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24560_in_dense#24638 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#24647 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24662 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24677 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24692 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24560 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24571 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_use_dense#24576 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#24587 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#24590 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##frontier#24560_alt#24635, ##frontier#24560_in_dense#24638, #G_stored#24647, #G_stored#24662, #G_stored#24677, #G_stored#24692, #frontier#24560, #frontier_alt#24571, #frontier_use_dense#24576, #unvisited_alt#24587, #unvisited_in_dense#24590, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_0dece390ebbc44cb8bd5de9f87731c20

# block kernel 58
# arguments: ##frontier#24560_stored#24579 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24560_stored#24580 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#24571_size#24577 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier_alt#24571_size#24578 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#24560_alt#24635 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24560_in_dense#24638 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#24647 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24662 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24677 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24692 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24560 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24571 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#24587 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#24590 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_est#24581 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_use_dense#24576 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#24560_alt#24635, ##frontier#24560_in_dense#24638, #G_stored#24647, #G_stored#24662, #G_stored#24677, #G_stored#24692, #frontier#24560, #frontier_alt#24571, #frontier_use_dense#24576, #unvisited_alt#24587, #unvisited_in_dense#24590, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_2b0029ad8afa46b6b7b8ca5104dc821e

# block kernel 59
# arguments: #frontier#24560 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24560_alt#24635 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24560_in_dense#24638 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#24647 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24662 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24677 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24692 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_alt#24587 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#24590 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24571 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier_alt#24571_nnz_count#24575 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##frontier#24560_alt#24635, ##frontier#24560_in_dense#24638, #G_stored#24647, #G_stored#24662, #G_stored#24677, #G_stored#24692, #frontier#24560, #frontier_alt#24571, #unvisited_alt#24587, #unvisited_in_dense#24590, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ##frontier_alt#24571_nnz_count#24575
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
    Finch.@finch_kernel function kernel_e0ed8431198e4afcbc9a8626b5ee6bd6_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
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

function kernel_e0ed8431198e4afcbc9a8626b5ee6bd6(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v8 = Finch.Scalar{false, Bool}(glam_scalar_value(v8))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_s_v15 = Finch.Scalar{0, Int64}(glam_scalar_value(v15))
    glam_s_v20 = Finch.Scalar{0, Int64}(glam_scalar_value(v20))
    glam_results = kernel_e0ed8431198e4afcbc9a8626b5ee6bd6_scalars(v0, v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, glam_s_v8, v9, v10, v11, v12, glam_s_v13, v14, glam_s_v15, v16, v17, v18, v19, glam_s_v20, v21, v22)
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
# arguments: ##frontier_alt#24571_stored#24582 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#24571_stored#24583 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#24571_size#24584 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier_alt#24571_size#24585 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#24560_alt#24635 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24560_in_dense#24638 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#24647 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24662 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24677 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24692 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24560 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24571 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#24587 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#24590 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_use_dense#24576 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_to_sparse#24586 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#24560_alt#24635, ##frontier#24560_in_dense#24638, #G_stored#24647, #G_stored#24662, #G_stored#24677, #G_stored#24692, #frontier#24560, #frontier_alt#24571, #frontier_to_sparse#24586, #frontier_use_dense#24576, #unvisited_alt#24587, #unvisited_in_dense#24590, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_17dc83eff0f34910b773758edfe2fbbb

# block kernel 61
# arguments: #frontier_alt#24571 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24560_alt#24635 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24560_in_dense#24638 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#24647 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24662 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24677 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24692 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24560 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_use_dense#24576 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#24587 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#24590 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##frontier#24560_alt#24635, ##frontier#24560_in_dense#24638, #G_stored#24647, #G_stored#24662, #G_stored#24677, #G_stored#24692, #frontier#24560, #frontier_alt#24571, #frontier_use_dense#24576, #unvisited_alt#24587, #unvisited_in_dense#24590, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_975f65b3f69143a294ff7b536ccbea22_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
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

function kernel_975f65b3f69143a294ff7b536ccbea22(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v8 = Finch.Scalar{false, Bool}(glam_scalar_value(v8))
    glam_s_v10 = Finch.Scalar{false, Bool}(glam_scalar_value(v10))
    glam_s_v15 = Finch.Scalar{0, Int64}(glam_scalar_value(v15))
    glam_s_v16 = Finch.Scalar{0, Int64}(glam_scalar_value(v16))
    glam_results = kernel_975f65b3f69143a294ff7b536ccbea22_scalars(v0, v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, glam_s_v8, v9, glam_s_v10, v11, v12, v13, v14, glam_s_v15, glam_s_v16, v17, v18, v19, v20, v21, v22)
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
# arguments: #frontier#24560 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24560_alt#24635 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24560_in_dense#24638 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#24647 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24662 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24677 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24692 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#24571 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_use_dense#24576 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#24587 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#24590 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##frontier#24560_alt#24635, ##frontier#24560_in_dense#24638, #G_stored#24647, #G_stored#24662, #G_stored#24677, #G_stored#24692, #frontier#24560, #frontier_alt#24571, #frontier_use_dense#24576, #unvisited_alt#24587, #unvisited_in_dense#24590, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_0ac4509dd5ae48d9a59b91cc436fbbab_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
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

function kernel_0ac4509dd5ae48d9a59b91cc436fbbab(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v8 = Finch.Scalar{false, Bool}(glam_scalar_value(v8))
    glam_s_v10 = Finch.Scalar{false, Bool}(glam_scalar_value(v10))
    glam_s_v15 = Finch.Scalar{0, Int64}(glam_scalar_value(v15))
    glam_s_v16 = Finch.Scalar{0, Int64}(glam_scalar_value(v16))
    glam_results = kernel_0ac4509dd5ae48d9a59b91cc436fbbab_scalars(v0, v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, glam_s_v8, v9, glam_s_v10, v11, v12, v13, v14, glam_s_v15, glam_s_v16, v17, v18, v19, v20, v21, v22)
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
# arguments: #frontier_use_dense#24576 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#24560_alt#24635 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24560_in_dense#24638 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#24647 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24662 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24677 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24692 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24560 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24571 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#24587 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#24590 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_in_dense#24574 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#24560_alt#24635, ##frontier#24560_in_dense#24638, #G_stored#24647, #G_stored#24662, #G_stored#24677, #G_stored#24692, #frontier#24560, #frontier_alt#24571, #frontier_in_dense#24574, #frontier_use_dense#24576, #unvisited_alt#24587, #unvisited_in_dense#24590, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_cb650de536874230a3c1d2cf03819d23_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        v21 .= false
        v21[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v5,v6,v7,v8,v21,v0,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20
    end
end)

function kernel_cb650de536874230a3c1d2cf03819d23(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21)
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
    glam_results = kernel_cb650de536874230a3c1d2cf03819d23_scalars(glam_s_v0, v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, v8, v9, glam_s_v10, v11, v12, v13, v14, glam_s_v15, v16, glam_s_v17, v18, v19, v20, glam_s_v21)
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
# arguments: #frontier_alt#24571 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24560_alt#24635 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24560_in_dense#24638 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#24647 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24662 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24677 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24692 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24560 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_in_dense#24574 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#24587 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#24590 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nonempty :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#24560_alt#24635, ##frontier#24560_in_dense#24638, #G_stored#24647, #G_stored#24662, #G_stored#24677, #G_stored#24692, #frontier#24560, #frontier_alt#24571, #frontier_in_dense#24574, #unvisited_alt#24587, #unvisited_in_dense#24590, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_a132374e5a4542e8b83ebfcc3d9b9975_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
        v21 .= false
        for v47 = 1:v22
            for v48 = 1:v23
                v21[] |= (v0[v48,v47] > 0.0)
            end
        end
        return v1,v2,v3,v4,v5,v6,v7,v0,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v21,v18,v19,v20
    end
end)

function kernel_a132374e5a4542e8b83ebfcc3d9b9975(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23)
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
    glam_results = kernel_a132374e5a4542e8b83ebfcc3d9b9975_scalars(v0, v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, glam_s_v8, v9, glam_s_v10, v11, v12, v13, v14, glam_s_v15, v16, glam_s_v17, v18, v19, v20, glam_s_v21, v22, v23)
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
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24560_alt#24635 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24560_in_dense#24638 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#24647 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24662 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24677 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24692 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24560 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24571 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_in_dense#24574 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#24587 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#24590 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nonempty :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#24560_alt#24635, ##frontier#24560_in_dense#24638, #G_stored#24647, #G_stored#24662, #G_stored#24677, #G_stored#24692, #frontier#24560, #frontier_alt#24571, #frontier_in_dense#24574, #unvisited_alt#24587, #unvisited_in_dense#24590, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_7fb6a9ce86f04b94a092e40983eed118_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
        v21 .= false
        for v47 = 1:v22
            for v48 = 1:v23
                v21[] |= (v0[v48,v47] > 0.0)
            end
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v0,v17,v21,v18,v19,v20
    end
end)

function kernel_7fb6a9ce86f04b94a092e40983eed118(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23)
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
    glam_results = kernel_7fb6a9ce86f04b94a092e40983eed118_scalars(v0, v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, v8, glam_s_v9, v10, glam_s_v11, v12, v13, v14, v15, glam_s_v16, glam_s_v17, v18, v19, v20, glam_s_v21, v22, v23)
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
# arguments: #unvisited_in_dense#24590 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#24560_in_dense#24638 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_alt#24634 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#24560_in_dense#24638, #unvisited_in_alt#24634, G, H, W, bc_update, d, nS0, paths, upd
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

# block kernel 67
# arguments: bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #condition#24568 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #condition#24568, G, H, W, bc_update, d, nS0, paths, upd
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

# block kernel 68
# arguments: #W_alt#24700 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #condition#24568 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#24703 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #W_alt#24700, #W_in_dense#24703, #condition#24568, G, H, W, bc_update, d, nS0, paths, upd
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

# block kernel 69
# arguments: #W_alt#24700 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#24703 :: FiberTensorFType(ElementLevelFType(fv=False)), #condition#24568 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#24716 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_in_dense#24719 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #W_alt#24700, #W_in_dense#24703, #condition#24568, #upd_alt#24716, #upd_in_dense#24719, G, H, W, bc_update, d, nS0, paths, upd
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

# block kernel 70
# arguments: d :: FiberTensorFType(ElementLevelFType(fv=0)), #H_slice#24554 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), #H_size#24555 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#24556 :: FiberTensorFType(ElementLevelFType(fv=0)), #W_alt#24700 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_alt#24716 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #init_arg#24569 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #H_size#24555, #H_size#24556, #H_slice#24554, #W_alt#24700, #upd_alt#24716, G, H, W, bc_update, d, nS0, paths, upd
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

# block kernel 71
# arguments: ##H_slice#24554_stored#24708 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##H_slice#24554_stored#24709 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##W_alt#24700_size#24706 :: FiberTensorFType(ElementLevelFType(fv=0)), ##W_alt#24700_size#24707 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#24555 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#24556 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_slice#24554 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #W_alt#24700 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_alt#24716 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #W_est#24710 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #W_use_dense#24705 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #H_size#24555, #H_size#24556, #H_slice#24554, #W_alt#24700, #W_use_dense#24705, #upd_alt#24716, G, H, W, bc_update, d, nS0, paths, upd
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

# block kernel 72
# arguments: #H_slice#24554 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #H_size#24555 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#24556 :: FiberTensorFType(ElementLevelFType(fv=0)), #upd_alt#24716 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #W_alt#24700 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##W_alt#24700_nnz_count#24704 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #H_size#24555, #H_size#24556, #W_alt#24700, #upd_alt#24716, G, H, W, bc_update, d, nS0, paths, upd, ##W_alt#24700_nnz_count#24704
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

# block kernel 73
# arguments: ##W_alt#24700_stored#24711 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##W_alt#24700_stored#24712 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##W_alt#24700_size#24713 :: FiberTensorFType(ElementLevelFType(fv=0)), ##W_alt#24700_size#24714 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#24555 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#24556 :: FiberTensorFType(ElementLevelFType(fv=0)), #W_alt#24700 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_alt#24716 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #W_use_dense#24705 :: FiberTensorFType(ElementLevelFType(fv=False)), #W_to_sparse#24715 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #H_size#24555, #H_size#24556, #W_alt#24700, #W_to_sparse#24715, #W_use_dense#24705, #upd_alt#24716, G, H, W, bc_update, d, nS0, paths, upd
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

# block kernel 74
# arguments: #W_alt#24700 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #H_size#24555 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#24556 :: FiberTensorFType(ElementLevelFType(fv=0)), #W_use_dense#24705 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#24716 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: #H_size#24555, #H_size#24556, #W_alt#24700, #W_use_dense#24705, #upd_alt#24716, G, H, W, bc_update, d, nS0, paths, upd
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

# block kernel 75
# arguments: #H_slice#24554 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #H_size#24555 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#24556 :: FiberTensorFType(ElementLevelFType(fv=0)), #W_alt#24700 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_use_dense#24705 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#24716 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: #H_size#24555, #H_size#24556, #W_alt#24700, #W_use_dense#24705, #upd_alt#24716, G, H, W, bc_update, d, nS0, paths, upd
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

# block kernel 76
# arguments: #W_use_dense#24705 :: FiberTensorFType(ElementLevelFType(fv=False)), #H_size#24555 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#24556 :: FiberTensorFType(ElementLevelFType(fv=0)), #W_alt#24700 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_alt#24716 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#24703 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #H_size#24555, #H_size#24556, #W_alt#24700, #W_in_dense#24703, #W_use_dense#24705, #upd_alt#24716, G, H, W, bc_update, d, nS0, paths, upd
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

# block kernel 77
# arguments: d :: FiberTensorFType(ElementLevelFType(fv=0)), #H_slice#24557 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), #W_alt#24700 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#24703 :: FiberTensorFType(ElementLevelFType(fv=False)), #W_use_dense#24705 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#24716 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #init_arg#24570 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #H_slice#24557, #W_alt#24700, #W_in_dense#24703, #W_use_dense#24705, #upd_alt#24716, G, H, W, bc_update, d, nS0, paths, upd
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

# block kernel 78
# arguments: ##H_slice#24557_stored#24724 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##H_slice#24557_stored#24725 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##upd_alt#24716_size#24722 :: FiberTensorFType(ElementLevelFType(fv=0)), ##upd_alt#24716_size#24723 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_slice#24557 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #W_alt#24700 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#24703 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#24716 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_est#24726 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #upd_use_dense#24721 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #H_slice#24557, #W_alt#24700, #W_in_dense#24703, #upd_alt#24716, #upd_use_dense#24721, G, H, W, bc_update, d, nS0, paths, upd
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

# block kernel 79
# arguments: #H_slice#24557 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #W_alt#24700 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#24703 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_alt#24716 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##upd_alt#24716_nnz_count#24720 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #W_alt#24700, #W_in_dense#24703, #upd_alt#24716, G, H, W, bc_update, d, nS0, paths, upd, ##upd_alt#24716_nnz_count#24720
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

# block kernel 80
# arguments: ##upd_alt#24716_stored#24727 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##upd_alt#24716_stored#24728 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##upd_alt#24716_size#24729 :: FiberTensorFType(ElementLevelFType(fv=0)), ##upd_alt#24716_size#24730 :: FiberTensorFType(ElementLevelFType(fv=0)), #W_alt#24700 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#24703 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#24716 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_use_dense#24721 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_to_sparse#24731 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #W_alt#24700, #W_in_dense#24703, #upd_alt#24716, #upd_to_sparse#24731, #upd_use_dense#24721, G, H, W, bc_update, d, nS0, paths, upd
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

# block kernel 81
# arguments: #upd_alt#24716 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_alt#24700 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#24703 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_use_dense#24721 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: #W_alt#24700, #W_in_dense#24703, #upd_alt#24716, #upd_use_dense#24721, G, H, W, bc_update, d, nS0, paths, upd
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

# block kernel 82
# arguments: #H_slice#24557 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #W_alt#24700 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#24703 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#24716 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_use_dense#24721 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: #W_alt#24700, #W_in_dense#24703, #upd_alt#24716, #upd_use_dense#24721, G, H, W, bc_update, d, nS0, paths, upd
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

# block kernel 83
# arguments: #upd_use_dense#24721 :: FiberTensorFType(ElementLevelFType(fv=False)), #W_alt#24700 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#24703 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#24716 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_in_dense#24719 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #W_alt#24700, #W_in_dense#24703, #upd_alt#24716, #upd_in_dense#24719, G, H, W, bc_update, d, nS0, paths, upd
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

# block kernel 84
# arguments: ##H_slice#24557_stored#24735 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##H_slice#24557_stored#24736 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##upd_alt#24716_size#24733 :: FiberTensorFType(ElementLevelFType(fv=0)), ##upd_alt#24716_size#24734 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_slice#24557 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #W_alt#24700 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#24703 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#24716 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_est#24737 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #upd_use_dense#24732 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #H_slice#24557, #W_alt#24700, #W_in_dense#24703, #upd_alt#24716, #upd_use_dense#24732, G, H, W, bc_update, d, nS0, paths, upd
# reuses kernel_4e339e107f3f4546b5874d893f5baef5

# block kernel 85
# arguments: #H_slice#24557 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #W_alt#24700 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#24703 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_alt#24716 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##upd_alt#24716_nnz_count#24720 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #W_alt#24700, #W_in_dense#24703, #upd_alt#24716, G, H, W, bc_update, d, nS0, paths, upd, ##upd_alt#24716_nnz_count#24720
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

# block kernel 86
# arguments: ##upd_alt#24716_stored#24738 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##upd_alt#24716_stored#24739 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##upd_alt#24716_size#24740 :: FiberTensorFType(ElementLevelFType(fv=0)), ##upd_alt#24716_size#24741 :: FiberTensorFType(ElementLevelFType(fv=0)), #W_alt#24700 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#24703 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#24716 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_use_dense#24732 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_to_sparse#24742 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #W_alt#24700, #W_in_dense#24703, #upd_alt#24716, #upd_to_sparse#24742, #upd_use_dense#24732, G, H, W, bc_update, d, nS0, paths, upd
# reuses kernel_911ed59722de496d8133f73f6cd812e3

# block kernel 87
# arguments: #upd_alt#24716 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_alt#24700 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#24703 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_use_dense#24732 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: #W_alt#24700, #W_in_dense#24703, #upd_alt#24716, #upd_use_dense#24732, G, H, W, bc_update, d, nS0, paths, upd
# reuses kernel_06b6622d56d740f6a8c97e536ca658be

# block kernel 88
# arguments: #H_slice#24557 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #W_alt#24700 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#24703 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#24716 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_use_dense#24732 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: #W_alt#24700, #W_in_dense#24703, #upd_alt#24716, #upd_use_dense#24732, G, H, W, bc_update, d, nS0, paths, upd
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

# block kernel 89
# arguments: #upd_use_dense#24732 :: FiberTensorFType(ElementLevelFType(fv=False)), #W_alt#24700 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#24703 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#24716 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_in_dense#24719 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #W_alt#24700, #W_in_dense#24703, #upd_alt#24716, #upd_in_dense#24719, G, H, W, bc_update, d, nS0, paths, upd
# reuses kernel_629e61ced59b4985aca421cf5adff1fa

# block kernel 90
# arguments: bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_alt#24716 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_alt#24700 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#24703 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_in_dense#24719 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: #W_alt#24700, #W_in_dense#24703, #upd_alt#24716, #upd_in_dense#24719, G, H, W, bc_update, d, nS0, paths, upd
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

# block kernel 91
# arguments: bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_alt#24700 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#24703 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#24716 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_in_dense#24719 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #W_alt#24700, #W_in_dense#24703, #upd_alt#24716, #upd_in_dense#24719, G, H, W, bc_update, d, nS0, paths, upd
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

# block kernel 92
# arguments: d :: FiberTensorFType(ElementLevelFType(fv=0)), #W_alt#24700 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#24703 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#24716 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_in_dense#24719 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #d#24565 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#24568 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #W_alt#24700, #W_in_dense#24703, #condition#24568, #upd_alt#24716, #upd_in_dense#24719, G, H, W, bc_update, d, nS0, paths, upd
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

# block kernel 93
# arguments: bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), centrality :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #centrality#24563 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0)))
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
    local nS0, nG0, paths, H, unvisited, _unvisited_nnz_count_24591, bc_update, W, upd, frontier, d, nonempty, _init_arg_24561, _init_arg_24562, _frontier_24560, _init_arg_24572, _init_arg_24573, _frontier_alt_24571, __frontier_alt_24571_nnz_count_24575, _frontier_in_dense_24574, _init_arg_24588, _init_arg_24589, _unvisited_alt_24587, _unvisited_in_dense_24590, _init_arg_24636, _init_arg_24637, __frontier_24560_alt_24635, ___frontier_24560_alt_24635_nnz_count_24639, __frontier_24560_in_dense_24638, _G_stored_24647, _G_stored_24662, _G_stored_24677, _G_stored_24692, _init_arg_24567, _unvisited_size_24593, _unvisited_size_24594, _unvisited_stored_24595, _unvisited_stored_24596, _unvisited_est_24597, _unvisited_use_dense_24592, _unvisited_nnz_delta_25294, _unvisited_stored_24598, _unvisited_stored_24599, _unvisited_size_24600, _unvisited_size_24601, _unvisited_to_sparse_24602, _unvisited_size_24603, _unvisited_size_24604, __unvisited_alt_24587_stored_24605, __unvisited_alt_24587_stored_24606, _unvisited_est_24607, _unvisited_stored_24608, _unvisited_stored_24609, _unvisited_size_24610, _unvisited_size_24611, _unvisited_to_sparse_24612, ___frontier_24560_alt_24635_size_24641, ___frontier_24560_alt_24635_size_24642, __frontier_alt_24571_size_24643, _unvisited_stored_24644, __frontier_alt_24571_size_24645, _G_size_24646, _unvisited_stored_24648, __frontier_24560_est_24649, __frontier_24560_use_dense_24640, ___frontier_24560_alt_24635_stored_24650, ___frontier_24560_alt_24635_stored_24651, ___frontier_24560_alt_24635_size_24652, ___frontier_24560_alt_24635_size_24653, __frontier_24560_to_sparse_24654, ___frontier_24560_alt_24635_size_24656, ___frontier_24560_alt_24635_size_24657, __frontier_alt_24571_size_24658, __unvisited_alt_24587_size_24659, __frontier_alt_24571_size_24660, _G_size_24661, __unvisited_alt_24587_stored_24663, __frontier_24560_est_24664, __frontier_24560_use_dense_24655, ___frontier_24560_alt_24635_stored_24665, ___frontier_24560_alt_24635_stored_24666, ___frontier_24560_alt_24635_size_24667, ___frontier_24560_alt_24635_size_24668, __frontier_24560_to_sparse_24669, _unvisited_size_24614, _unvisited_size_24615, _unvisited_stored_24616, _unvisited_stored_24617, _unvisited_est_24618, _unvisited_use_dense_24613, _unvisited_nnz_delta_26910, _unvisited_stored_24619, _unvisited_stored_24620, _unvisited_size_24621, _unvisited_size_24622, _unvisited_to_sparse_24623, _unvisited_size_24624, _unvisited_size_24625, __unvisited_alt_24587_stored_24626, __unvisited_alt_24587_stored_24627, _unvisited_est_24628, _unvisited_stored_24629, _unvisited_stored_24630, _unvisited_size_24631, _unvisited_size_24632, _unvisited_to_sparse_24633, ___frontier_24560_alt_24635_size_24671, ___frontier_24560_alt_24635_size_24672, _frontier_stored_24673, _unvisited_stored_24674, _frontier_stored_24675, _G_size_24676, _unvisited_stored_24678, __frontier_24560_est_24679, __frontier_24560_use_dense_24670, ___frontier_24560_alt_24635_stored_24680, ___frontier_24560_alt_24635_stored_24681, ___frontier_24560_alt_24635_size_24682, ___frontier_24560_alt_24635_size_24683, __frontier_24560_to_sparse_24684, ___frontier_24560_alt_24635_size_24686, ___frontier_24560_alt_24635_size_24687, _frontier_stored_24688, __unvisited_alt_24587_size_24689, _frontier_stored_24690, _G_size_24691, __unvisited_alt_24587_stored_24693, __frontier_24560_est_24694, __frontier_24560_use_dense_24685, ___frontier_24560_alt_24635_stored_24695, ___frontier_24560_alt_24635_stored_24696, ___frontier_24560_alt_24635_size_24697, ___frontier_24560_alt_24635_size_24698, __frontier_24560_to_sparse_24699, __frontier_alt_24571_size_24577, __frontier_alt_24571_size_24578, __frontier_24560_stored_24579, __frontier_24560_stored_24580, _frontier_est_24581, _frontier_use_dense_24576, __frontier_alt_24571_stored_24582, __frontier_alt_24571_stored_24583, __frontier_alt_24571_size_24584, __frontier_alt_24571_size_24585, _frontier_to_sparse_24586, _unvisited_in_alt_24634, _condition_24568, _init_arg_24701, _init_arg_24702, _W_alt_24700, __W_alt_24700_nnz_count_24704, _W_in_dense_24703, _init_arg_24717, _init_arg_24718, _upd_alt_24716, __upd_alt_24716_nnz_count_24720, _upd_in_dense_24719, _H_size_24555, _H_size_24556, _H_slice_24554, _init_arg_24569, __W_alt_24700_size_24706, __W_alt_24700_size_24707, __H_slice_24554_stored_24708, __H_slice_24554_stored_24709, _W_est_24710, _W_use_dense_24705, __W_alt_24700_stored_24711, __W_alt_24700_stored_24712, __W_alt_24700_size_24713, __W_alt_24700_size_24714, _W_to_sparse_24715, _H_slice_24557, _init_arg_24570, __upd_alt_24716_size_24722, __upd_alt_24716_size_24723, __H_slice_24557_stored_24724, __H_slice_24557_stored_24725, _upd_est_24726, _upd_use_dense_24721, __upd_alt_24716_stored_24727, __upd_alt_24716_stored_24728, __upd_alt_24716_size_24729, __upd_alt_24716_size_24730, _upd_to_sparse_24731, __upd_alt_24716_size_24733, __upd_alt_24716_size_24734, __H_slice_24557_stored_24735, __H_slice_24557_stored_24736, _upd_est_24737, _upd_use_dense_24732, __upd_alt_24716_stored_24738, __upd_alt_24716_stored_24739, __upd_alt_24716_size_24740, __upd_alt_24716_size_24741, _upd_to_sparse_24742, _d_24565, centrality, _centrality_24563
    glam_args = (G, S, )
    nS0 = glam_size(S, 0)
    nG0 = glam_size(G, 0)
    paths = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(nS0[]) * Int(nG0[]))), Int(nG0[])), Int(nS0[])))
    H = Finch.Tensor(Finch.SparseHashLevel{Int64}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, fill(Bool(false), 0)), Int(nG0[]), Finch.PlusOneVector(zeros(Int64, 0 * Int(nS0[]) + 1)), Finch.PlusOneVector(Int64[])), Int(nS0[])), Int(nG0[]), 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(zeros(Int64, 2)), UInt8[], Int64[], Tuple{Int64,Int64,UInt8}[], Int64[], zeros(Int, 1)))
    unvisited = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(nS0[]) * Int(nG0[]))), Int(nG0[])), Int(nS0[])))
    _unvisited_nnz_count_24591 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
    _unvisited_nnz_count_24591 = glam_release!(_unvisited_nnz_count_24591, glam_args)
    bc_update = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(nS0[]) * Int(nG0[]))), Int(nG0[])), Int(nS0[])))
    W = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(nS0[]) * Int(nG0[]))), Int(nG0[]), Finch.PlusOneVector(zeros(Int64, Int(nS0[]) + 1)), zeros(Bool, Int(nS0[]) * Int(nG0[])), Finch.PlusOneVector(Int64[])), Int(nS0[])))
    upd = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(nS0[]) * Int(nG0[]))), Int(nG0[]), Finch.PlusOneVector(zeros(Int64, Int(nS0[]) + 1)), zeros(Bool, Int(nS0[]) * Int(nG0[])), Finch.PlusOneVector(Int64[])), Int(nS0[])))
    nG0 = glam_release!(nG0, glam_args)
    frontier = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(S, 0), finch_size(S, 1), ))
    d = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    nonempty = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    _unvisited_nnz_count_24591 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    (G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, _unvisited_nnz_count_24591, ) = kernel_eee169715289438abaec219c316afddf(S, paths, unvisited, G, H, W, bc_update, nS0, upd, frontier, d, nonempty, _unvisited_nnz_count_24591, finch_size(S, 0), finch_size(S, 1), finch_size(unvisited, 0), finch_size(unvisited, 1))
    _init_arg_24561 = glam_size(frontier, 0)
    _init_arg_24562 = glam_size(frontier, 1)
    _frontier_24560 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(_init_arg_24561[]) * Int(_init_arg_24562[]))), Int(_init_arg_24562[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_24561[]) + 1)), zeros(Bool, Int(_init_arg_24561[]) * Int(_init_arg_24562[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_24561[])))
    _init_arg_24561 = glam_release!(_init_arg_24561, glam_args)
    _init_arg_24562 = glam_release!(_init_arg_24562, glam_args)
    _init_arg_24572 = glam_size(frontier, 0)
    _init_arg_24573 = glam_size(frontier, 1)
    _frontier_alt_24571 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(_init_arg_24572[]) * Int(_init_arg_24573[]))), Int(_init_arg_24573[])), Int(_init_arg_24572[])))
    _init_arg_24572 = glam_release!(_init_arg_24572, glam_args)
    _init_arg_24573 = glam_release!(_init_arg_24573, glam_args)
    __frontier_alt_24571_nnz_count_24575 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
    __frontier_alt_24571_nnz_count_24575 = glam_release!(__frontier_alt_24571_nnz_count_24575, glam_args)
    _frontier_in_dense_24574 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (_frontier_24560, _frontier_alt_24571, _frontier_in_dense_24574, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, ) = kernel_ae1237bf7f2545a99f53bf14adbbdd68(_frontier_24560, _frontier_alt_24571, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, _frontier_in_dense_24574)
    _init_arg_24588 = glam_size(unvisited, 0)
    _init_arg_24589 = glam_size(unvisited, 1)
    _unvisited_alt_24587 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_24588[]) * Int(_init_arg_24589[]))), Int(_init_arg_24589[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_24588[]) + 1)), zeros(Bool, Int(_init_arg_24588[]) * Int(_init_arg_24589[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_24588[])))
    _init_arg_24588 = glam_release!(_init_arg_24588, glam_args)
    _init_arg_24589 = glam_release!(_init_arg_24589, glam_args)
    _unvisited_in_dense_24590 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (_frontier_24560, _frontier_alt_24571, _frontier_in_dense_24574, _unvisited_alt_24587, _unvisited_in_dense_24590, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, ) = kernel_f82ca52aa3e74ac2a12392ca48f88810(_frontier_24560, _frontier_alt_24571, _frontier_in_dense_24574, _unvisited_alt_24587, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, _unvisited_in_dense_24590)
    _init_arg_24636 = glam_size(_frontier_24560, 0)
    _init_arg_24637 = glam_size(_frontier_24560, 1)
    __frontier_24560_alt_24635 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(_init_arg_24636[]) * Int(_init_arg_24637[]))), Int(_init_arg_24637[])), Int(_init_arg_24636[])))
    _init_arg_24636 = glam_release!(_init_arg_24636, glam_args)
    _init_arg_24637 = glam_release!(_init_arg_24637, glam_args)
    ___frontier_24560_alt_24635_nnz_count_24639 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
    __frontier_24560_in_dense_24638 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (__frontier_24560_alt_24635, __frontier_24560_in_dense_24638, _frontier_24560, _frontier_alt_24571, _frontier_in_dense_24574, _unvisited_alt_24587, _unvisited_in_dense_24590, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, ) = kernel_ffbd8d1e92504b34bd2332e54375e99f(__frontier_24560_alt_24635, _frontier_24560, _frontier_alt_24571, _frontier_in_dense_24574, _unvisited_alt_24587, _unvisited_in_dense_24590, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, __frontier_24560_in_dense_24638)
    _G_stored_24647 = glam_dimension_size(G, 1)
    _G_stored_24662 = glam_dimension_size(G, 1)
    _G_stored_24677 = glam_dimension_size(G, 1)
    _G_stored_24692 = glam_dimension_size(G, 1)
    while nonempty[]
        nonempty = glam_release!(nonempty, glam_args)
        (__frontier_24560_alt_24635, _G_stored_24647, _G_stored_24662, _G_stored_24677, _G_stored_24692, _frontier_24560, _frontier_alt_24571, _frontier_in_dense_24574, _unvisited_alt_24587, _unvisited_in_dense_24590, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_3c0a1518a42748c39fb5e04d27cfbc9a(d, __frontier_24560_alt_24635, _G_stored_24647, _G_stored_24662, _G_stored_24677, _G_stored_24692, _frontier_24560, _frontier_alt_24571, _frontier_in_dense_24574, _unvisited_alt_24587, _unvisited_in_dense_24590, G, H, W, bc_update, frontier, nS0, paths, unvisited, upd)
        __frontier_24560_in_dense_24638 = glam_release!(__frontier_24560_in_dense_24638, glam_args)
        if _frontier_in_dense_24574[]
            _frontier_in_dense_24574 = glam_release!(_frontier_in_dense_24574, glam_args)
            _init_arg_24567 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (__frontier_24560_alt_24635, _G_stored_24647, _G_stored_24662, _G_stored_24677, _G_stored_24692, _frontier_24560, _frontier_alt_24571, _unvisited_alt_24587, _unvisited_in_dense_24590, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_d65702575d7e44da80ba384ad925dcdf(d, H, _frontier_alt_24571, __frontier_24560_alt_24635, _G_stored_24647, _G_stored_24662, _G_stored_24677, _G_stored_24692, _frontier_24560, _unvisited_alt_24587, _unvisited_in_dense_24590, G, W, bc_update, frontier, nS0, paths, unvisited, upd, _init_arg_24567, finch_size(_frontier_alt_24571, 0), finch_size(_frontier_alt_24571, 1))
            _init_arg_24567 = glam_release!(_init_arg_24567, glam_args)
            if _unvisited_in_dense_24590[]
                _unvisited_in_dense_24590 = glam_release!(_unvisited_in_dense_24590, glam_args)
                _unvisited_size_24593 = glam_size(unvisited, 0)
                _unvisited_size_24594 = glam_size(unvisited, 1)
                _unvisited_stored_24595 = glam_nnz(unvisited, _unvisited_nnz_count_24591, 0)
                _unvisited_stored_24596 = glam_nnz(unvisited, _unvisited_nnz_count_24591, 1)
                _unvisited_est_24597 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _unvisited_use_dense_24592 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_24560_alt_24635, _G_stored_24647, _G_stored_24662, _G_stored_24677, _G_stored_24692, _frontier_24560, _frontier_alt_24571, _unvisited_alt_24587, _unvisited_use_dense_24592, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_54ce10a22f3d47ba88d387a4806f343d(_unvisited_stored_24595, _unvisited_stored_24596, _unvisited_size_24593, _unvisited_size_24594, __frontier_24560_alt_24635, _G_stored_24647, _G_stored_24662, _G_stored_24677, _G_stored_24692, _frontier_24560, _frontier_alt_24571, _unvisited_alt_24587, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_est_24597, _unvisited_use_dense_24592)
                _unvisited_est_24597 = glam_release!(_unvisited_est_24597, glam_args)
                _unvisited_size_24593 = glam_release!(_unvisited_size_24593, glam_args)
                _unvisited_size_24594 = glam_release!(_unvisited_size_24594, glam_args)
                _unvisited_stored_24595 = glam_release!(_unvisited_stored_24595, glam_args)
                _unvisited_stored_24596 = glam_release!(_unvisited_stored_24596, glam_args)
                if _unvisited_use_dense_24592[]
                    _unvisited_nnz_delta_25294 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__frontier_24560_alt_24635, _G_stored_24647, _G_stored_24662, _G_stored_24677, _G_stored_24692, _frontier_24560, _frontier_alt_24571, _unvisited_alt_24587, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_nnz_count_24591, ) = kernel_ae216fd282c84590bab7be31624fb983(paths, _frontier_alt_24571, unvisited, __frontier_24560_alt_24635, _G_stored_24647, _G_stored_24662, _G_stored_24677, _G_stored_24692, _frontier_24560, _unvisited_alt_24587, G, H, W, bc_update, d, frontier, nS0, upd, _unvisited_nnz_count_24591, _unvisited_nnz_delta_25294, finch_size(paths, 0), finch_size(paths, 1))
                    _unvisited_nnz_delta_25294 = glam_release!(_unvisited_nnz_delta_25294, glam_args)
                    _unvisited_use_dense_24592 = glam_release!(_unvisited_use_dense_24592, glam_args)
                    _unvisited_stored_24598 = glam_nnz(unvisited, _unvisited_nnz_count_24591, 0)
                    _unvisited_stored_24599 = glam_nnz(unvisited, _unvisited_nnz_count_24591, 1)
                    _unvisited_size_24600 = glam_size(unvisited, 0)
                    _unvisited_size_24601 = glam_size(unvisited, 1)
                    _unvisited_use_dense_24592 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _unvisited_to_sparse_24602 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__frontier_24560_alt_24635, _G_stored_24647, _G_stored_24662, _G_stored_24677, _G_stored_24692, _frontier_24560, _frontier_alt_24571, _unvisited_alt_24587, _unvisited_to_sparse_24602, _unvisited_use_dense_24592, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_faa6e00abb5240deaa0a57c89bb3f25b(_unvisited_stored_24598, _unvisited_stored_24599, _unvisited_size_24600, _unvisited_size_24601, __frontier_24560_alt_24635, _G_stored_24647, _G_stored_24662, _G_stored_24677, _G_stored_24692, _frontier_24560, _frontier_alt_24571, _unvisited_alt_24587, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_use_dense_24592, _unvisited_to_sparse_24602)
                    _unvisited_size_24600 = glam_release!(_unvisited_size_24600, glam_args)
                    _unvisited_size_24601 = glam_release!(_unvisited_size_24601, glam_args)
                    _unvisited_stored_24598 = glam_release!(_unvisited_stored_24598, glam_args)
                    _unvisited_stored_24599 = glam_release!(_unvisited_stored_24599, glam_args)
                    if _unvisited_to_sparse_24602[]
                        _unvisited_to_sparse_24602 = glam_release!(_unvisited_to_sparse_24602, glam_args)
                        _unvisited_alt_24587 = glam_release!(_unvisited_alt_24587, glam_args)
                        _unvisited_alt_24587 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(unvisited, 0), finch_size(unvisited, 1), ))
                        (__frontier_24560_alt_24635, _G_stored_24647, _G_stored_24662, _G_stored_24677, _G_stored_24692, _frontier_24560, _frontier_alt_24571, _unvisited_alt_24587, _unvisited_use_dense_24592, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_0285fb7323ca4a4a8fa8bee3cafab58d(unvisited, __frontier_24560_alt_24635, _G_stored_24647, _G_stored_24662, _G_stored_24677, _G_stored_24692, _frontier_24560, _frontier_alt_24571, _unvisited_use_dense_24592, G, H, W, bc_update, d, frontier, nS0, paths, upd, _unvisited_alt_24587, finch_size(unvisited, 0), finch_size(unvisited, 1))
                    else
                        _unvisited_to_sparse_24602 = glam_release!(_unvisited_to_sparse_24602, glam_args)
                    end
                else
                    _unvisited_alt_24587 = glam_release!(_unvisited_alt_24587, glam_args)
                    _unvisited_alt_24587 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(paths, 0), finch_size(paths, 1), ))
                    (__frontier_24560_alt_24635, _G_stored_24647, _G_stored_24662, _G_stored_24677, _G_stored_24692, _frontier_24560, _frontier_alt_24571, _unvisited_alt_24587, _unvisited_use_dense_24592, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_ee7c6120717b4e61bb02b358995161db(paths, _frontier_alt_24571, unvisited, __frontier_24560_alt_24635, _G_stored_24647, _G_stored_24662, _G_stored_24677, _G_stored_24692, _frontier_24560, _unvisited_use_dense_24592, G, H, W, bc_update, d, frontier, nS0, upd, _unvisited_alt_24587, finch_size(paths, 0), finch_size(paths, 1))
                end
            else
                _unvisited_in_dense_24590 = glam_release!(_unvisited_in_dense_24590, glam_args)
                _unvisited_size_24603 = glam_size(unvisited, 0)
                _unvisited_size_24604 = glam_size(unvisited, 1)
                __unvisited_alt_24587_stored_24605 = glam_dimension_size(_unvisited_alt_24587, 0)
                __unvisited_alt_24587_stored_24606 = glam_dimension_size(_unvisited_alt_24587, 1)
                _unvisited_est_24607 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _unvisited_use_dense_24592 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_24560_alt_24635, _G_stored_24647, _G_stored_24662, _G_stored_24677, _G_stored_24692, _frontier_24560, _frontier_alt_24571, _unvisited_alt_24587, _unvisited_use_dense_24592, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_54ce10a22f3d47ba88d387a4806f343d(__unvisited_alt_24587_stored_24605, __unvisited_alt_24587_stored_24606, _unvisited_size_24603, _unvisited_size_24604, __frontier_24560_alt_24635, _G_stored_24647, _G_stored_24662, _G_stored_24677, _G_stored_24692, _frontier_24560, _frontier_alt_24571, _unvisited_alt_24587, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_est_24607, _unvisited_use_dense_24592)
                __unvisited_alt_24587_stored_24605 = glam_release!(__unvisited_alt_24587_stored_24605, glam_args)
                __unvisited_alt_24587_stored_24606 = glam_release!(__unvisited_alt_24587_stored_24606, glam_args)
                _unvisited_est_24607 = glam_release!(_unvisited_est_24607, glam_args)
                _unvisited_size_24603 = glam_release!(_unvisited_size_24603, glam_args)
                _unvisited_size_24604 = glam_release!(_unvisited_size_24604, glam_args)
                if _unvisited_use_dense_24592[]
                    _unvisited_nnz_count_24591 = glam_release!(_unvisited_nnz_count_24591, glam_args)
                    unvisited = glam_release!(unvisited, glam_args)
                    unvisited = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(paths, 0), finch_size(paths, 1), ))
                    _unvisited_nnz_count_24591 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__frontier_24560_alt_24635, _G_stored_24647, _G_stored_24662, _G_stored_24677, _G_stored_24692, _frontier_24560, _frontier_alt_24571, _unvisited_alt_24587, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_nnz_count_24591, ) = kernel_d7029792e3e0410bac60f7be6c72b725(paths, _frontier_alt_24571, _unvisited_alt_24587, __frontier_24560_alt_24635, _G_stored_24647, _G_stored_24662, _G_stored_24677, _G_stored_24692, _frontier_24560, G, H, W, bc_update, d, frontier, nS0, upd, unvisited, _unvisited_nnz_count_24591, finch_size(paths, 0), finch_size(paths, 1))
                    _unvisited_use_dense_24592 = glam_release!(_unvisited_use_dense_24592, glam_args)
                    _unvisited_stored_24608 = glam_nnz(unvisited, _unvisited_nnz_count_24591, 0)
                    _unvisited_stored_24609 = glam_nnz(unvisited, _unvisited_nnz_count_24591, 1)
                    _unvisited_size_24610 = glam_size(unvisited, 0)
                    _unvisited_size_24611 = glam_size(unvisited, 1)
                    _unvisited_use_dense_24592 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _unvisited_to_sparse_24612 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__frontier_24560_alt_24635, _G_stored_24647, _G_stored_24662, _G_stored_24677, _G_stored_24692, _frontier_24560, _frontier_alt_24571, _unvisited_alt_24587, _unvisited_to_sparse_24612, _unvisited_use_dense_24592, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_faa6e00abb5240deaa0a57c89bb3f25b(_unvisited_stored_24608, _unvisited_stored_24609, _unvisited_size_24610, _unvisited_size_24611, __frontier_24560_alt_24635, _G_stored_24647, _G_stored_24662, _G_stored_24677, _G_stored_24692, _frontier_24560, _frontier_alt_24571, _unvisited_alt_24587, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_use_dense_24592, _unvisited_to_sparse_24612)
                    _unvisited_size_24610 = glam_release!(_unvisited_size_24610, glam_args)
                    _unvisited_size_24611 = glam_release!(_unvisited_size_24611, glam_args)
                    _unvisited_stored_24608 = glam_release!(_unvisited_stored_24608, glam_args)
                    _unvisited_stored_24609 = glam_release!(_unvisited_stored_24609, glam_args)
                    if _unvisited_to_sparse_24612[]
                        _unvisited_to_sparse_24612 = glam_release!(_unvisited_to_sparse_24612, glam_args)
                        _unvisited_alt_24587 = glam_release!(_unvisited_alt_24587, glam_args)
                        _unvisited_alt_24587 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(unvisited, 0), finch_size(unvisited, 1), ))
                        (__frontier_24560_alt_24635, _G_stored_24647, _G_stored_24662, _G_stored_24677, _G_stored_24692, _frontier_24560, _frontier_alt_24571, _unvisited_alt_24587, _unvisited_use_dense_24592, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_0285fb7323ca4a4a8fa8bee3cafab58d(unvisited, __frontier_24560_alt_24635, _G_stored_24647, _G_stored_24662, _G_stored_24677, _G_stored_24692, _frontier_24560, _frontier_alt_24571, _unvisited_use_dense_24592, G, H, W, bc_update, d, frontier, nS0, paths, upd, _unvisited_alt_24587, finch_size(unvisited, 0), finch_size(unvisited, 1))
                    else
                        _unvisited_to_sparse_24612 = glam_release!(_unvisited_to_sparse_24612, glam_args)
                    end
                else
                    (__frontier_24560_alt_24635, _G_stored_24647, _G_stored_24662, _G_stored_24677, _G_stored_24692, _frontier_24560, _frontier_alt_24571, _unvisited_alt_24587, _unvisited_use_dense_24592, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_6c99375cfdbf42419570c696f6c4a437(paths, _frontier_alt_24571, _unvisited_alt_24587, __frontier_24560_alt_24635, _G_stored_24647, _G_stored_24662, _G_stored_24677, _G_stored_24692, _frontier_24560, _unvisited_use_dense_24592, G, H, W, bc_update, d, frontier, nS0, unvisited, upd, finch_size(paths, 0), finch_size(paths, 1))
                end
            end
            _unvisited_in_dense_24590 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__frontier_24560_alt_24635, _G_stored_24647, _G_stored_24662, _G_stored_24677, _G_stored_24692, _frontier_24560, _frontier_alt_24571, _unvisited_alt_24587, _unvisited_in_dense_24590, _unvisited_use_dense_24592, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_14c8b953d9934369b1c3cd5adc12f0d0(_unvisited_use_dense_24592, __frontier_24560_alt_24635, _G_stored_24647, _G_stored_24662, _G_stored_24677, _G_stored_24692, _frontier_24560, _frontier_alt_24571, _unvisited_alt_24587, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_in_dense_24590)
            if _unvisited_use_dense_24592[]
                _unvisited_use_dense_24592 = glam_release!(_unvisited_use_dense_24592, glam_args)
                ___frontier_24560_alt_24635_size_24641 = glam_size(__frontier_24560_alt_24635, 0)
                ___frontier_24560_alt_24635_size_24642 = glam_size(__frontier_24560_alt_24635, 1)
                __frontier_alt_24571_size_24643 = glam_size(_frontier_alt_24571, 0)
                _unvisited_stored_24644 = glam_nnz(unvisited, _unvisited_nnz_count_24591, 0)
                __frontier_alt_24571_size_24645 = glam_size(_frontier_alt_24571, 1)
                _G_size_24646 = glam_size(G, 0)
                _unvisited_stored_24648 = glam_nnz(unvisited, _unvisited_nnz_count_24591, 1)
                __frontier_24560_est_24649 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                __frontier_24560_use_dense_24640 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_24560_alt_24635, __frontier_24560_use_dense_24640, _G_stored_24647, _G_stored_24662, _G_stored_24677, _G_stored_24692, _frontier_24560, _frontier_alt_24571, _unvisited_alt_24587, _unvisited_in_dense_24590, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_32de6e7b268c47fd8663478334169e32(__frontier_alt_24571_size_24643, _unvisited_stored_24644, __frontier_alt_24571_size_24645, _G_size_24646, _G_stored_24647, _unvisited_stored_24648, ___frontier_24560_alt_24635_size_24641, ___frontier_24560_alt_24635_size_24642, __frontier_24560_alt_24635, _G_stored_24662, _G_stored_24677, _G_stored_24692, _frontier_24560, _frontier_alt_24571, _unvisited_alt_24587, _unvisited_in_dense_24590, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_24560_est_24649, __frontier_24560_use_dense_24640)
                ___frontier_24560_alt_24635_size_24641 = glam_release!(___frontier_24560_alt_24635_size_24641, glam_args)
                ___frontier_24560_alt_24635_size_24642 = glam_release!(___frontier_24560_alt_24635_size_24642, glam_args)
                __frontier_24560_est_24649 = glam_release!(__frontier_24560_est_24649, glam_args)
                __frontier_alt_24571_size_24643 = glam_release!(__frontier_alt_24571_size_24643, glam_args)
                __frontier_alt_24571_size_24645 = glam_release!(__frontier_alt_24571_size_24645, glam_args)
                _G_size_24646 = glam_release!(_G_size_24646, glam_args)
                _unvisited_stored_24644 = glam_release!(_unvisited_stored_24644, glam_args)
                _unvisited_stored_24648 = glam_release!(_unvisited_stored_24648, glam_args)
                if __frontier_24560_use_dense_24640[]
                    ___frontier_24560_alt_24635_nnz_count_24639 = glam_release!(___frontier_24560_alt_24635_nnz_count_24639, glam_args)
                    __frontier_24560_alt_24635 = glam_release!(__frontier_24560_alt_24635, glam_args)
                    __frontier_24560_alt_24635 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_frontier_alt_24571, 0), finch_size(G, 1), ))
                    ___frontier_24560_alt_24635_nnz_count_24639 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__frontier_24560_alt_24635, _G_stored_24647, _G_stored_24662, _G_stored_24677, _G_stored_24692, _frontier_24560, _frontier_alt_24571, _unvisited_alt_24587, _unvisited_in_dense_24590, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ___frontier_24560_alt_24635_nnz_count_24639, ) = kernel_d0c0da2681e24b81a6b179b1600e5d63(_frontier_alt_24571, G, unvisited, _G_stored_24647, _G_stored_24662, _G_stored_24677, _G_stored_24692, _frontier_24560, _unvisited_alt_24587, _unvisited_in_dense_24590, H, W, bc_update, d, frontier, nS0, paths, upd, __frontier_24560_alt_24635, ___frontier_24560_alt_24635_nnz_count_24639, finch_size(_frontier_alt_24571, 0), finch_size(_frontier_alt_24571, 1), finch_size(G, 1))
                    __frontier_24560_use_dense_24640 = glam_release!(__frontier_24560_use_dense_24640, glam_args)
                    ___frontier_24560_alt_24635_stored_24650 = glam_nnz(__frontier_24560_alt_24635, ___frontier_24560_alt_24635_nnz_count_24639, 0)
                    ___frontier_24560_alt_24635_stored_24651 = glam_nnz(__frontier_24560_alt_24635, ___frontier_24560_alt_24635_nnz_count_24639, 1)
                    ___frontier_24560_alt_24635_size_24652 = glam_size(__frontier_24560_alt_24635, 0)
                    ___frontier_24560_alt_24635_size_24653 = glam_size(__frontier_24560_alt_24635, 1)
                    __frontier_24560_use_dense_24640 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __frontier_24560_to_sparse_24654 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__frontier_24560_alt_24635, __frontier_24560_to_sparse_24654, __frontier_24560_use_dense_24640, _G_stored_24647, _G_stored_24662, _G_stored_24677, _G_stored_24692, _frontier_24560, _frontier_alt_24571, _unvisited_alt_24587, _unvisited_in_dense_24590, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_2a5ad12cc7894f8d9cad11bf5d2c2fe7(___frontier_24560_alt_24635_stored_24650, ___frontier_24560_alt_24635_stored_24651, ___frontier_24560_alt_24635_size_24652, ___frontier_24560_alt_24635_size_24653, __frontier_24560_alt_24635, _G_stored_24647, _G_stored_24662, _G_stored_24677, _G_stored_24692, _frontier_24560, _frontier_alt_24571, _unvisited_alt_24587, _unvisited_in_dense_24590, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_24560_use_dense_24640, __frontier_24560_to_sparse_24654)
                    ___frontier_24560_alt_24635_size_24652 = glam_release!(___frontier_24560_alt_24635_size_24652, glam_args)
                    ___frontier_24560_alt_24635_size_24653 = glam_release!(___frontier_24560_alt_24635_size_24653, glam_args)
                    ___frontier_24560_alt_24635_stored_24650 = glam_release!(___frontier_24560_alt_24635_stored_24650, glam_args)
                    ___frontier_24560_alt_24635_stored_24651 = glam_release!(___frontier_24560_alt_24635_stored_24651, glam_args)
                    if __frontier_24560_to_sparse_24654[]
                        __frontier_24560_to_sparse_24654 = glam_release!(__frontier_24560_to_sparse_24654, glam_args)
                        _frontier_24560 = glam_release!(_frontier_24560, glam_args)
                        _frontier_24560 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_24560_alt_24635, 0), finch_size(__frontier_24560_alt_24635, 1), ))
                        (__frontier_24560_alt_24635, __frontier_24560_use_dense_24640, _G_stored_24647, _G_stored_24662, _G_stored_24677, _G_stored_24692, _frontier_24560, _frontier_alt_24571, _unvisited_alt_24587, _unvisited_in_dense_24590, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_5eca17589c1948edad48f6edc92b83ef(__frontier_24560_alt_24635, __frontier_24560_use_dense_24640, _G_stored_24647, _G_stored_24662, _G_stored_24677, _G_stored_24692, _frontier_alt_24571, _unvisited_alt_24587, _unvisited_in_dense_24590, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_24560, finch_size(__frontier_24560_alt_24635, 0), finch_size(__frontier_24560_alt_24635, 1))
                    else
                        __frontier_24560_to_sparse_24654 = glam_release!(__frontier_24560_to_sparse_24654, glam_args)
                    end
                else
                    _frontier_24560 = glam_release!(_frontier_24560, glam_args)
                    _frontier_24560 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_frontier_alt_24571, 0), finch_size(G, 1), ))
                    (__frontier_24560_alt_24635, __frontier_24560_use_dense_24640, _G_stored_24647, _G_stored_24662, _G_stored_24677, _G_stored_24692, _frontier_24560, _frontier_alt_24571, _unvisited_alt_24587, _unvisited_in_dense_24590, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_815533eb64384981b84166d7f65f1883(_frontier_alt_24571, G, unvisited, __frontier_24560_alt_24635, __frontier_24560_use_dense_24640, _G_stored_24647, _G_stored_24662, _G_stored_24677, _G_stored_24692, _unvisited_alt_24587, _unvisited_in_dense_24590, H, W, bc_update, d, frontier, nS0, paths, upd, _frontier_24560, finch_size(_frontier_alt_24571, 0), finch_size(_frontier_alt_24571, 1), finch_size(G, 1))
                end
                __frontier_24560_in_dense_24638 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_24560_alt_24635, __frontier_24560_in_dense_24638, _G_stored_24647, _G_stored_24662, _G_stored_24677, _G_stored_24692, _frontier_24560, _frontier_alt_24571, _unvisited_alt_24587, _unvisited_in_dense_24590, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_fc935bd7d132452ba22d6c2670706045(__frontier_24560_use_dense_24640, __frontier_24560_alt_24635, _G_stored_24647, _G_stored_24662, _G_stored_24677, _G_stored_24692, _frontier_24560, _frontier_alt_24571, _unvisited_alt_24587, _unvisited_in_dense_24590, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_24560_in_dense_24638)
                __frontier_24560_use_dense_24640 = glam_release!(__frontier_24560_use_dense_24640, glam_args)
            else
                _unvisited_use_dense_24592 = glam_release!(_unvisited_use_dense_24592, glam_args)
                ___frontier_24560_alt_24635_size_24656 = glam_size(__frontier_24560_alt_24635, 0)
                ___frontier_24560_alt_24635_size_24657 = glam_size(__frontier_24560_alt_24635, 1)
                __frontier_alt_24571_size_24658 = glam_size(_frontier_alt_24571, 0)
                __unvisited_alt_24587_size_24659 = glam_size(_unvisited_alt_24587, 0)
                __frontier_alt_24571_size_24660 = glam_size(_frontier_alt_24571, 1)
                _G_size_24661 = glam_size(G, 0)
                __unvisited_alt_24587_stored_24663 = glam_dimension_size(_unvisited_alt_24587, 1)
                __frontier_24560_est_24664 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                __frontier_24560_use_dense_24655 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_24560_alt_24635, __frontier_24560_use_dense_24655, _G_stored_24647, _G_stored_24662, _G_stored_24677, _G_stored_24692, _frontier_24560, _frontier_alt_24571, _unvisited_alt_24587, _unvisited_in_dense_24590, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_1e2bce7b836848cda7a76beb2859c003(__frontier_alt_24571_size_24658, __unvisited_alt_24587_size_24659, __frontier_alt_24571_size_24660, _G_size_24661, _G_stored_24662, __unvisited_alt_24587_stored_24663, ___frontier_24560_alt_24635_size_24656, ___frontier_24560_alt_24635_size_24657, __frontier_24560_alt_24635, _G_stored_24647, _G_stored_24677, _G_stored_24692, _frontier_24560, _frontier_alt_24571, _unvisited_alt_24587, _unvisited_in_dense_24590, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_24560_est_24664, __frontier_24560_use_dense_24655)
                ___frontier_24560_alt_24635_size_24656 = glam_release!(___frontier_24560_alt_24635_size_24656, glam_args)
                ___frontier_24560_alt_24635_size_24657 = glam_release!(___frontier_24560_alt_24635_size_24657, glam_args)
                __frontier_24560_est_24664 = glam_release!(__frontier_24560_est_24664, glam_args)
                __frontier_alt_24571_size_24658 = glam_release!(__frontier_alt_24571_size_24658, glam_args)
                __frontier_alt_24571_size_24660 = glam_release!(__frontier_alt_24571_size_24660, glam_args)
                __unvisited_alt_24587_size_24659 = glam_release!(__unvisited_alt_24587_size_24659, glam_args)
                __unvisited_alt_24587_stored_24663 = glam_release!(__unvisited_alt_24587_stored_24663, glam_args)
                _G_size_24661 = glam_release!(_G_size_24661, glam_args)
                if __frontier_24560_use_dense_24655[]
                    ___frontier_24560_alt_24635_nnz_count_24639 = glam_release!(___frontier_24560_alt_24635_nnz_count_24639, glam_args)
                    __frontier_24560_alt_24635 = glam_release!(__frontier_24560_alt_24635, glam_args)
                    __frontier_24560_alt_24635 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_frontier_alt_24571, 0), finch_size(G, 1), ))
                    ___frontier_24560_alt_24635_nnz_count_24639 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__frontier_24560_alt_24635, _G_stored_24647, _G_stored_24662, _G_stored_24677, _G_stored_24692, _frontier_24560, _frontier_alt_24571, _unvisited_alt_24587, _unvisited_in_dense_24590, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ___frontier_24560_alt_24635_nnz_count_24639, ) = kernel_1f64538b2c714f3d8148071b87739b00(_frontier_alt_24571, G, _unvisited_alt_24587, _G_stored_24647, _G_stored_24662, _G_stored_24677, _G_stored_24692, _frontier_24560, _unvisited_in_dense_24590, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_24560_alt_24635, ___frontier_24560_alt_24635_nnz_count_24639, finch_size(_frontier_alt_24571, 0), finch_size(_frontier_alt_24571, 1), finch_size(G, 1))
                    __frontier_24560_use_dense_24655 = glam_release!(__frontier_24560_use_dense_24655, glam_args)
                    ___frontier_24560_alt_24635_stored_24665 = glam_nnz(__frontier_24560_alt_24635, ___frontier_24560_alt_24635_nnz_count_24639, 0)
                    ___frontier_24560_alt_24635_stored_24666 = glam_nnz(__frontier_24560_alt_24635, ___frontier_24560_alt_24635_nnz_count_24639, 1)
                    ___frontier_24560_alt_24635_size_24667 = glam_size(__frontier_24560_alt_24635, 0)
                    ___frontier_24560_alt_24635_size_24668 = glam_size(__frontier_24560_alt_24635, 1)
                    __frontier_24560_use_dense_24655 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __frontier_24560_to_sparse_24669 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__frontier_24560_alt_24635, __frontier_24560_to_sparse_24669, __frontier_24560_use_dense_24655, _G_stored_24647, _G_stored_24662, _G_stored_24677, _G_stored_24692, _frontier_24560, _frontier_alt_24571, _unvisited_alt_24587, _unvisited_in_dense_24590, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_2a5ad12cc7894f8d9cad11bf5d2c2fe7(___frontier_24560_alt_24635_stored_24665, ___frontier_24560_alt_24635_stored_24666, ___frontier_24560_alt_24635_size_24667, ___frontier_24560_alt_24635_size_24668, __frontier_24560_alt_24635, _G_stored_24647, _G_stored_24662, _G_stored_24677, _G_stored_24692, _frontier_24560, _frontier_alt_24571, _unvisited_alt_24587, _unvisited_in_dense_24590, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_24560_use_dense_24655, __frontier_24560_to_sparse_24669)
                    ___frontier_24560_alt_24635_size_24667 = glam_release!(___frontier_24560_alt_24635_size_24667, glam_args)
                    ___frontier_24560_alt_24635_size_24668 = glam_release!(___frontier_24560_alt_24635_size_24668, glam_args)
                    ___frontier_24560_alt_24635_stored_24665 = glam_release!(___frontier_24560_alt_24635_stored_24665, glam_args)
                    ___frontier_24560_alt_24635_stored_24666 = glam_release!(___frontier_24560_alt_24635_stored_24666, glam_args)
                    if __frontier_24560_to_sparse_24669[]
                        __frontier_24560_to_sparse_24669 = glam_release!(__frontier_24560_to_sparse_24669, glam_args)
                        _frontier_24560 = glam_release!(_frontier_24560, glam_args)
                        _frontier_24560 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_24560_alt_24635, 0), finch_size(__frontier_24560_alt_24635, 1), ))
                        (__frontier_24560_alt_24635, __frontier_24560_use_dense_24655, _G_stored_24647, _G_stored_24662, _G_stored_24677, _G_stored_24692, _frontier_24560, _frontier_alt_24571, _unvisited_alt_24587, _unvisited_in_dense_24590, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_5eca17589c1948edad48f6edc92b83ef(__frontier_24560_alt_24635, __frontier_24560_use_dense_24655, _G_stored_24647, _G_stored_24662, _G_stored_24677, _G_stored_24692, _frontier_alt_24571, _unvisited_alt_24587, _unvisited_in_dense_24590, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_24560, finch_size(__frontier_24560_alt_24635, 0), finch_size(__frontier_24560_alt_24635, 1))
                    else
                        __frontier_24560_to_sparse_24669 = glam_release!(__frontier_24560_to_sparse_24669, glam_args)
                    end
                else
                    _frontier_24560 = glam_release!(_frontier_24560, glam_args)
                    _frontier_24560 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_frontier_alt_24571, 0), finch_size(G, 1), ))
                    (__frontier_24560_alt_24635, __frontier_24560_use_dense_24655, _G_stored_24647, _G_stored_24662, _G_stored_24677, _G_stored_24692, _frontier_24560, _frontier_alt_24571, _unvisited_alt_24587, _unvisited_in_dense_24590, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_5c929f4726394b15a56c21a380f8cf74(_frontier_alt_24571, G, _unvisited_alt_24587, __frontier_24560_alt_24635, __frontier_24560_use_dense_24655, _G_stored_24647, _G_stored_24662, _G_stored_24677, _G_stored_24692, _unvisited_in_dense_24590, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_24560, finch_size(_frontier_alt_24571, 0), finch_size(_frontier_alt_24571, 1), finch_size(G, 1))
                end
                __frontier_24560_in_dense_24638 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_24560_alt_24635, __frontier_24560_in_dense_24638, _G_stored_24647, _G_stored_24662, _G_stored_24677, _G_stored_24692, _frontier_24560, _frontier_alt_24571, _unvisited_alt_24587, _unvisited_in_dense_24590, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_fc935bd7d132452ba22d6c2670706045(__frontier_24560_use_dense_24655, __frontier_24560_alt_24635, _G_stored_24647, _G_stored_24662, _G_stored_24677, _G_stored_24692, _frontier_24560, _frontier_alt_24571, _unvisited_alt_24587, _unvisited_in_dense_24590, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_24560_in_dense_24638)
                __frontier_24560_use_dense_24655 = glam_release!(__frontier_24560_use_dense_24655, glam_args)
            end
        else
            _frontier_in_dense_24574 = glam_release!(_frontier_in_dense_24574, glam_args)
            _init_arg_24567 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (__frontier_24560_alt_24635, _G_stored_24647, _G_stored_24662, _G_stored_24677, _G_stored_24692, _frontier_24560, _frontier_alt_24571, _unvisited_alt_24587, _unvisited_in_dense_24590, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_ec24419eb36f443da92a4b0ace051235(d, H, frontier, __frontier_24560_alt_24635, _G_stored_24647, _G_stored_24662, _G_stored_24677, _G_stored_24692, _frontier_24560, _frontier_alt_24571, _unvisited_alt_24587, _unvisited_in_dense_24590, G, W, bc_update, nS0, paths, unvisited, upd, _init_arg_24567, finch_size(frontier, 0), finch_size(frontier, 1))
            _init_arg_24567 = glam_release!(_init_arg_24567, glam_args)
            if _unvisited_in_dense_24590[]
                _unvisited_in_dense_24590 = glam_release!(_unvisited_in_dense_24590, glam_args)
                _unvisited_size_24614 = glam_size(unvisited, 0)
                _unvisited_size_24615 = glam_size(unvisited, 1)
                _unvisited_stored_24616 = glam_nnz(unvisited, _unvisited_nnz_count_24591, 0)
                _unvisited_stored_24617 = glam_nnz(unvisited, _unvisited_nnz_count_24591, 1)
                _unvisited_est_24618 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _unvisited_use_dense_24613 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_24560_alt_24635, _G_stored_24647, _G_stored_24662, _G_stored_24677, _G_stored_24692, _frontier_24560, _frontier_alt_24571, _unvisited_alt_24587, _unvisited_use_dense_24613, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_54ce10a22f3d47ba88d387a4806f343d(_unvisited_stored_24616, _unvisited_stored_24617, _unvisited_size_24614, _unvisited_size_24615, __frontier_24560_alt_24635, _G_stored_24647, _G_stored_24662, _G_stored_24677, _G_stored_24692, _frontier_24560, _frontier_alt_24571, _unvisited_alt_24587, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_est_24618, _unvisited_use_dense_24613)
                _unvisited_est_24618 = glam_release!(_unvisited_est_24618, glam_args)
                _unvisited_size_24614 = glam_release!(_unvisited_size_24614, glam_args)
                _unvisited_size_24615 = glam_release!(_unvisited_size_24615, glam_args)
                _unvisited_stored_24616 = glam_release!(_unvisited_stored_24616, glam_args)
                _unvisited_stored_24617 = glam_release!(_unvisited_stored_24617, glam_args)
                if _unvisited_use_dense_24613[]
                    _unvisited_nnz_delta_26910 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__frontier_24560_alt_24635, _G_stored_24647, _G_stored_24662, _G_stored_24677, _G_stored_24692, _frontier_24560, _frontier_alt_24571, _unvisited_alt_24587, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_nnz_count_24591, ) = kernel_5d5c13fbb66f49cd8a6b1edf70f9cd7f(paths, frontier, unvisited, __frontier_24560_alt_24635, _G_stored_24647, _G_stored_24662, _G_stored_24677, _G_stored_24692, _frontier_24560, _frontier_alt_24571, _unvisited_alt_24587, G, H, W, bc_update, d, nS0, upd, _unvisited_nnz_count_24591, _unvisited_nnz_delta_26910, finch_size(paths, 0), finch_size(paths, 1))
                    _unvisited_nnz_delta_26910 = glam_release!(_unvisited_nnz_delta_26910, glam_args)
                    _unvisited_use_dense_24613 = glam_release!(_unvisited_use_dense_24613, glam_args)
                    _unvisited_stored_24619 = glam_nnz(unvisited, _unvisited_nnz_count_24591, 0)
                    _unvisited_stored_24620 = glam_nnz(unvisited, _unvisited_nnz_count_24591, 1)
                    _unvisited_size_24621 = glam_size(unvisited, 0)
                    _unvisited_size_24622 = glam_size(unvisited, 1)
                    _unvisited_use_dense_24613 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _unvisited_to_sparse_24623 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__frontier_24560_alt_24635, _G_stored_24647, _G_stored_24662, _G_stored_24677, _G_stored_24692, _frontier_24560, _frontier_alt_24571, _unvisited_alt_24587, _unvisited_to_sparse_24623, _unvisited_use_dense_24613, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_faa6e00abb5240deaa0a57c89bb3f25b(_unvisited_stored_24619, _unvisited_stored_24620, _unvisited_size_24621, _unvisited_size_24622, __frontier_24560_alt_24635, _G_stored_24647, _G_stored_24662, _G_stored_24677, _G_stored_24692, _frontier_24560, _frontier_alt_24571, _unvisited_alt_24587, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_use_dense_24613, _unvisited_to_sparse_24623)
                    _unvisited_size_24621 = glam_release!(_unvisited_size_24621, glam_args)
                    _unvisited_size_24622 = glam_release!(_unvisited_size_24622, glam_args)
                    _unvisited_stored_24619 = glam_release!(_unvisited_stored_24619, glam_args)
                    _unvisited_stored_24620 = glam_release!(_unvisited_stored_24620, glam_args)
                    if _unvisited_to_sparse_24623[]
                        _unvisited_to_sparse_24623 = glam_release!(_unvisited_to_sparse_24623, glam_args)
                        _unvisited_alt_24587 = glam_release!(_unvisited_alt_24587, glam_args)
                        _unvisited_alt_24587 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(unvisited, 0), finch_size(unvisited, 1), ))
                        (__frontier_24560_alt_24635, _G_stored_24647, _G_stored_24662, _G_stored_24677, _G_stored_24692, _frontier_24560, _frontier_alt_24571, _unvisited_alt_24587, _unvisited_use_dense_24613, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_0285fb7323ca4a4a8fa8bee3cafab58d(unvisited, __frontier_24560_alt_24635, _G_stored_24647, _G_stored_24662, _G_stored_24677, _G_stored_24692, _frontier_24560, _frontier_alt_24571, _unvisited_use_dense_24613, G, H, W, bc_update, d, frontier, nS0, paths, upd, _unvisited_alt_24587, finch_size(unvisited, 0), finch_size(unvisited, 1))
                    else
                        _unvisited_to_sparse_24623 = glam_release!(_unvisited_to_sparse_24623, glam_args)
                    end
                else
                    _unvisited_alt_24587 = glam_release!(_unvisited_alt_24587, glam_args)
                    _unvisited_alt_24587 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(paths, 0), finch_size(paths, 1), ))
                    (__frontier_24560_alt_24635, _G_stored_24647, _G_stored_24662, _G_stored_24677, _G_stored_24692, _frontier_24560, _frontier_alt_24571, _unvisited_alt_24587, _unvisited_use_dense_24613, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_a659b04cd2474bf88c54c09b190a1b4e(paths, frontier, unvisited, __frontier_24560_alt_24635, _G_stored_24647, _G_stored_24662, _G_stored_24677, _G_stored_24692, _frontier_24560, _frontier_alt_24571, _unvisited_use_dense_24613, G, H, W, bc_update, d, nS0, upd, _unvisited_alt_24587, finch_size(paths, 0), finch_size(paths, 1))
                end
            else
                _unvisited_in_dense_24590 = glam_release!(_unvisited_in_dense_24590, glam_args)
                _unvisited_size_24624 = glam_size(unvisited, 0)
                _unvisited_size_24625 = glam_size(unvisited, 1)
                __unvisited_alt_24587_stored_24626 = glam_dimension_size(_unvisited_alt_24587, 0)
                __unvisited_alt_24587_stored_24627 = glam_dimension_size(_unvisited_alt_24587, 1)
                _unvisited_est_24628 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _unvisited_use_dense_24613 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_24560_alt_24635, _G_stored_24647, _G_stored_24662, _G_stored_24677, _G_stored_24692, _frontier_24560, _frontier_alt_24571, _unvisited_alt_24587, _unvisited_use_dense_24613, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_54ce10a22f3d47ba88d387a4806f343d(__unvisited_alt_24587_stored_24626, __unvisited_alt_24587_stored_24627, _unvisited_size_24624, _unvisited_size_24625, __frontier_24560_alt_24635, _G_stored_24647, _G_stored_24662, _G_stored_24677, _G_stored_24692, _frontier_24560, _frontier_alt_24571, _unvisited_alt_24587, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_est_24628, _unvisited_use_dense_24613)
                __unvisited_alt_24587_stored_24626 = glam_release!(__unvisited_alt_24587_stored_24626, glam_args)
                __unvisited_alt_24587_stored_24627 = glam_release!(__unvisited_alt_24587_stored_24627, glam_args)
                _unvisited_est_24628 = glam_release!(_unvisited_est_24628, glam_args)
                _unvisited_size_24624 = glam_release!(_unvisited_size_24624, glam_args)
                _unvisited_size_24625 = glam_release!(_unvisited_size_24625, glam_args)
                if _unvisited_use_dense_24613[]
                    _unvisited_nnz_count_24591 = glam_release!(_unvisited_nnz_count_24591, glam_args)
                    unvisited = glam_release!(unvisited, glam_args)
                    unvisited = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(paths, 0), finch_size(paths, 1), ))
                    _unvisited_nnz_count_24591 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__frontier_24560_alt_24635, _G_stored_24647, _G_stored_24662, _G_stored_24677, _G_stored_24692, _frontier_24560, _frontier_alt_24571, _unvisited_alt_24587, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_nnz_count_24591, ) = kernel_a54cae44f22645b49d3ca53a8a0fd87c(paths, frontier, _unvisited_alt_24587, __frontier_24560_alt_24635, _G_stored_24647, _G_stored_24662, _G_stored_24677, _G_stored_24692, _frontier_24560, _frontier_alt_24571, G, H, W, bc_update, d, nS0, upd, unvisited, _unvisited_nnz_count_24591, finch_size(paths, 0), finch_size(paths, 1))
                    _unvisited_use_dense_24613 = glam_release!(_unvisited_use_dense_24613, glam_args)
                    _unvisited_stored_24629 = glam_nnz(unvisited, _unvisited_nnz_count_24591, 0)
                    _unvisited_stored_24630 = glam_nnz(unvisited, _unvisited_nnz_count_24591, 1)
                    _unvisited_size_24631 = glam_size(unvisited, 0)
                    _unvisited_size_24632 = glam_size(unvisited, 1)
                    _unvisited_use_dense_24613 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _unvisited_to_sparse_24633 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__frontier_24560_alt_24635, _G_stored_24647, _G_stored_24662, _G_stored_24677, _G_stored_24692, _frontier_24560, _frontier_alt_24571, _unvisited_alt_24587, _unvisited_to_sparse_24633, _unvisited_use_dense_24613, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_faa6e00abb5240deaa0a57c89bb3f25b(_unvisited_stored_24629, _unvisited_stored_24630, _unvisited_size_24631, _unvisited_size_24632, __frontier_24560_alt_24635, _G_stored_24647, _G_stored_24662, _G_stored_24677, _G_stored_24692, _frontier_24560, _frontier_alt_24571, _unvisited_alt_24587, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_use_dense_24613, _unvisited_to_sparse_24633)
                    _unvisited_size_24631 = glam_release!(_unvisited_size_24631, glam_args)
                    _unvisited_size_24632 = glam_release!(_unvisited_size_24632, glam_args)
                    _unvisited_stored_24629 = glam_release!(_unvisited_stored_24629, glam_args)
                    _unvisited_stored_24630 = glam_release!(_unvisited_stored_24630, glam_args)
                    if _unvisited_to_sparse_24633[]
                        _unvisited_to_sparse_24633 = glam_release!(_unvisited_to_sparse_24633, glam_args)
                        _unvisited_alt_24587 = glam_release!(_unvisited_alt_24587, glam_args)
                        _unvisited_alt_24587 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(unvisited, 0), finch_size(unvisited, 1), ))
                        (__frontier_24560_alt_24635, _G_stored_24647, _G_stored_24662, _G_stored_24677, _G_stored_24692, _frontier_24560, _frontier_alt_24571, _unvisited_alt_24587, _unvisited_use_dense_24613, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_0285fb7323ca4a4a8fa8bee3cafab58d(unvisited, __frontier_24560_alt_24635, _G_stored_24647, _G_stored_24662, _G_stored_24677, _G_stored_24692, _frontier_24560, _frontier_alt_24571, _unvisited_use_dense_24613, G, H, W, bc_update, d, frontier, nS0, paths, upd, _unvisited_alt_24587, finch_size(unvisited, 0), finch_size(unvisited, 1))
                    else
                        _unvisited_to_sparse_24633 = glam_release!(_unvisited_to_sparse_24633, glam_args)
                    end
                else
                    (__frontier_24560_alt_24635, _G_stored_24647, _G_stored_24662, _G_stored_24677, _G_stored_24692, _frontier_24560, _frontier_alt_24571, _unvisited_alt_24587, _unvisited_use_dense_24613, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_aec059eabcb84a07a03b7b16092e2310(paths, frontier, _unvisited_alt_24587, __frontier_24560_alt_24635, _G_stored_24647, _G_stored_24662, _G_stored_24677, _G_stored_24692, _frontier_24560, _frontier_alt_24571, _unvisited_use_dense_24613, G, H, W, bc_update, d, nS0, unvisited, upd, finch_size(paths, 0), finch_size(paths, 1))
                end
            end
            _unvisited_in_dense_24590 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__frontier_24560_alt_24635, _G_stored_24647, _G_stored_24662, _G_stored_24677, _G_stored_24692, _frontier_24560, _frontier_alt_24571, _unvisited_alt_24587, _unvisited_in_dense_24590, _unvisited_use_dense_24613, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_14c8b953d9934369b1c3cd5adc12f0d0(_unvisited_use_dense_24613, __frontier_24560_alt_24635, _G_stored_24647, _G_stored_24662, _G_stored_24677, _G_stored_24692, _frontier_24560, _frontier_alt_24571, _unvisited_alt_24587, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_in_dense_24590)
            if _unvisited_use_dense_24613[]
                _unvisited_use_dense_24613 = glam_release!(_unvisited_use_dense_24613, glam_args)
                ___frontier_24560_alt_24635_size_24671 = glam_size(__frontier_24560_alt_24635, 0)
                ___frontier_24560_alt_24635_size_24672 = glam_size(__frontier_24560_alt_24635, 1)
                _frontier_stored_24673 = glam_dimension_size(frontier, 0)
                _unvisited_stored_24674 = glam_nnz(unvisited, _unvisited_nnz_count_24591, 0)
                _frontier_stored_24675 = glam_dimension_size(frontier, 1)
                _G_size_24676 = glam_size(G, 0)
                _unvisited_stored_24678 = glam_nnz(unvisited, _unvisited_nnz_count_24591, 1)
                __frontier_24560_est_24679 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                __frontier_24560_use_dense_24670 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_24560_alt_24635, __frontier_24560_use_dense_24670, _G_stored_24647, _G_stored_24662, _G_stored_24677, _G_stored_24692, _frontier_24560, _frontier_alt_24571, _unvisited_alt_24587, _unvisited_in_dense_24590, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_8610681176254d7699286ec54e1110ab(_frontier_stored_24673, _unvisited_stored_24674, _frontier_stored_24675, _G_size_24676, _G_stored_24677, _unvisited_stored_24678, ___frontier_24560_alt_24635_size_24671, ___frontier_24560_alt_24635_size_24672, __frontier_24560_alt_24635, _G_stored_24647, _G_stored_24662, _G_stored_24692, _frontier_24560, _frontier_alt_24571, _unvisited_alt_24587, _unvisited_in_dense_24590, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_24560_est_24679, __frontier_24560_use_dense_24670)
                ___frontier_24560_alt_24635_size_24671 = glam_release!(___frontier_24560_alt_24635_size_24671, glam_args)
                ___frontier_24560_alt_24635_size_24672 = glam_release!(___frontier_24560_alt_24635_size_24672, glam_args)
                __frontier_24560_est_24679 = glam_release!(__frontier_24560_est_24679, glam_args)
                _G_size_24676 = glam_release!(_G_size_24676, glam_args)
                _frontier_stored_24673 = glam_release!(_frontier_stored_24673, glam_args)
                _frontier_stored_24675 = glam_release!(_frontier_stored_24675, glam_args)
                _unvisited_stored_24674 = glam_release!(_unvisited_stored_24674, glam_args)
                _unvisited_stored_24678 = glam_release!(_unvisited_stored_24678, glam_args)
                if __frontier_24560_use_dense_24670[]
                    ___frontier_24560_alt_24635_nnz_count_24639 = glam_release!(___frontier_24560_alt_24635_nnz_count_24639, glam_args)
                    __frontier_24560_alt_24635 = glam_release!(__frontier_24560_alt_24635, glam_args)
                    __frontier_24560_alt_24635 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(frontier, 0), finch_size(G, 1), ))
                    ___frontier_24560_alt_24635_nnz_count_24639 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__frontier_24560_alt_24635, _G_stored_24647, _G_stored_24662, _G_stored_24677, _G_stored_24692, _frontier_24560, _frontier_alt_24571, _unvisited_alt_24587, _unvisited_in_dense_24590, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ___frontier_24560_alt_24635_nnz_count_24639, ) = kernel_c59bd1115453450a80c9ea81b1514c40(frontier, G, unvisited, _G_stored_24647, _G_stored_24662, _G_stored_24677, _G_stored_24692, _frontier_24560, _frontier_alt_24571, _unvisited_alt_24587, _unvisited_in_dense_24590, H, W, bc_update, d, nS0, paths, upd, __frontier_24560_alt_24635, ___frontier_24560_alt_24635_nnz_count_24639, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(G, 1))
                    __frontier_24560_use_dense_24670 = glam_release!(__frontier_24560_use_dense_24670, glam_args)
                    ___frontier_24560_alt_24635_stored_24680 = glam_nnz(__frontier_24560_alt_24635, ___frontier_24560_alt_24635_nnz_count_24639, 0)
                    ___frontier_24560_alt_24635_stored_24681 = glam_nnz(__frontier_24560_alt_24635, ___frontier_24560_alt_24635_nnz_count_24639, 1)
                    ___frontier_24560_alt_24635_size_24682 = glam_size(__frontier_24560_alt_24635, 0)
                    ___frontier_24560_alt_24635_size_24683 = glam_size(__frontier_24560_alt_24635, 1)
                    __frontier_24560_use_dense_24670 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __frontier_24560_to_sparse_24684 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__frontier_24560_alt_24635, __frontier_24560_to_sparse_24684, __frontier_24560_use_dense_24670, _G_stored_24647, _G_stored_24662, _G_stored_24677, _G_stored_24692, _frontier_24560, _frontier_alt_24571, _unvisited_alt_24587, _unvisited_in_dense_24590, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_2a5ad12cc7894f8d9cad11bf5d2c2fe7(___frontier_24560_alt_24635_stored_24680, ___frontier_24560_alt_24635_stored_24681, ___frontier_24560_alt_24635_size_24682, ___frontier_24560_alt_24635_size_24683, __frontier_24560_alt_24635, _G_stored_24647, _G_stored_24662, _G_stored_24677, _G_stored_24692, _frontier_24560, _frontier_alt_24571, _unvisited_alt_24587, _unvisited_in_dense_24590, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_24560_use_dense_24670, __frontier_24560_to_sparse_24684)
                    ___frontier_24560_alt_24635_size_24682 = glam_release!(___frontier_24560_alt_24635_size_24682, glam_args)
                    ___frontier_24560_alt_24635_size_24683 = glam_release!(___frontier_24560_alt_24635_size_24683, glam_args)
                    ___frontier_24560_alt_24635_stored_24680 = glam_release!(___frontier_24560_alt_24635_stored_24680, glam_args)
                    ___frontier_24560_alt_24635_stored_24681 = glam_release!(___frontier_24560_alt_24635_stored_24681, glam_args)
                    if __frontier_24560_to_sparse_24684[]
                        __frontier_24560_to_sparse_24684 = glam_release!(__frontier_24560_to_sparse_24684, glam_args)
                        _frontier_24560 = glam_release!(_frontier_24560, glam_args)
                        _frontier_24560 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_24560_alt_24635, 0), finch_size(__frontier_24560_alt_24635, 1), ))
                        (__frontier_24560_alt_24635, __frontier_24560_use_dense_24670, _G_stored_24647, _G_stored_24662, _G_stored_24677, _G_stored_24692, _frontier_24560, _frontier_alt_24571, _unvisited_alt_24587, _unvisited_in_dense_24590, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_5eca17589c1948edad48f6edc92b83ef(__frontier_24560_alt_24635, __frontier_24560_use_dense_24670, _G_stored_24647, _G_stored_24662, _G_stored_24677, _G_stored_24692, _frontier_alt_24571, _unvisited_alt_24587, _unvisited_in_dense_24590, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_24560, finch_size(__frontier_24560_alt_24635, 0), finch_size(__frontier_24560_alt_24635, 1))
                    else
                        __frontier_24560_to_sparse_24684 = glam_release!(__frontier_24560_to_sparse_24684, glam_args)
                    end
                else
                    _frontier_24560 = glam_release!(_frontier_24560, glam_args)
                    _frontier_24560 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(frontier, 0), finch_size(G, 1), ))
                    (__frontier_24560_alt_24635, __frontier_24560_use_dense_24670, _G_stored_24647, _G_stored_24662, _G_stored_24677, _G_stored_24692, _frontier_24560, _frontier_alt_24571, _unvisited_alt_24587, _unvisited_in_dense_24590, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_b384327476a849fba3ce545e3c20ba24(frontier, G, unvisited, __frontier_24560_alt_24635, __frontier_24560_use_dense_24670, _G_stored_24647, _G_stored_24662, _G_stored_24677, _G_stored_24692, _frontier_alt_24571, _unvisited_alt_24587, _unvisited_in_dense_24590, H, W, bc_update, d, nS0, paths, upd, _frontier_24560, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(G, 1))
                end
                __frontier_24560_in_dense_24638 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_24560_alt_24635, __frontier_24560_in_dense_24638, _G_stored_24647, _G_stored_24662, _G_stored_24677, _G_stored_24692, _frontier_24560, _frontier_alt_24571, _unvisited_alt_24587, _unvisited_in_dense_24590, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_fc935bd7d132452ba22d6c2670706045(__frontier_24560_use_dense_24670, __frontier_24560_alt_24635, _G_stored_24647, _G_stored_24662, _G_stored_24677, _G_stored_24692, _frontier_24560, _frontier_alt_24571, _unvisited_alt_24587, _unvisited_in_dense_24590, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_24560_in_dense_24638)
                __frontier_24560_use_dense_24670 = glam_release!(__frontier_24560_use_dense_24670, glam_args)
            else
                _unvisited_use_dense_24613 = glam_release!(_unvisited_use_dense_24613, glam_args)
                ___frontier_24560_alt_24635_size_24686 = glam_size(__frontier_24560_alt_24635, 0)
                ___frontier_24560_alt_24635_size_24687 = glam_size(__frontier_24560_alt_24635, 1)
                _frontier_stored_24688 = glam_dimension_size(frontier, 0)
                __unvisited_alt_24587_size_24689 = glam_size(_unvisited_alt_24587, 0)
                _frontier_stored_24690 = glam_dimension_size(frontier, 1)
                _G_size_24691 = glam_size(G, 0)
                __unvisited_alt_24587_stored_24693 = glam_dimension_size(_unvisited_alt_24587, 1)
                __frontier_24560_est_24694 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                __frontier_24560_use_dense_24685 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_24560_alt_24635, __frontier_24560_use_dense_24685, _G_stored_24647, _G_stored_24662, _G_stored_24677, _G_stored_24692, _frontier_24560, _frontier_alt_24571, _unvisited_alt_24587, _unvisited_in_dense_24590, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_1f8eeb6527944148b9d6ee64e494f094(_frontier_stored_24688, __unvisited_alt_24587_size_24689, _frontier_stored_24690, _G_size_24691, _G_stored_24692, __unvisited_alt_24587_stored_24693, ___frontier_24560_alt_24635_size_24686, ___frontier_24560_alt_24635_size_24687, __frontier_24560_alt_24635, _G_stored_24647, _G_stored_24662, _G_stored_24677, _frontier_24560, _frontier_alt_24571, _unvisited_alt_24587, _unvisited_in_dense_24590, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_24560_est_24694, __frontier_24560_use_dense_24685)
                ___frontier_24560_alt_24635_size_24686 = glam_release!(___frontier_24560_alt_24635_size_24686, glam_args)
                ___frontier_24560_alt_24635_size_24687 = glam_release!(___frontier_24560_alt_24635_size_24687, glam_args)
                __frontier_24560_est_24694 = glam_release!(__frontier_24560_est_24694, glam_args)
                __unvisited_alt_24587_size_24689 = glam_release!(__unvisited_alt_24587_size_24689, glam_args)
                __unvisited_alt_24587_stored_24693 = glam_release!(__unvisited_alt_24587_stored_24693, glam_args)
                _G_size_24691 = glam_release!(_G_size_24691, glam_args)
                _frontier_stored_24688 = glam_release!(_frontier_stored_24688, glam_args)
                _frontier_stored_24690 = glam_release!(_frontier_stored_24690, glam_args)
                if __frontier_24560_use_dense_24685[]
                    ___frontier_24560_alt_24635_nnz_count_24639 = glam_release!(___frontier_24560_alt_24635_nnz_count_24639, glam_args)
                    __frontier_24560_alt_24635 = glam_release!(__frontier_24560_alt_24635, glam_args)
                    __frontier_24560_alt_24635 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(frontier, 0), finch_size(G, 1), ))
                    ___frontier_24560_alt_24635_nnz_count_24639 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__frontier_24560_alt_24635, _G_stored_24647, _G_stored_24662, _G_stored_24677, _G_stored_24692, _frontier_24560, _frontier_alt_24571, _unvisited_alt_24587, _unvisited_in_dense_24590, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ___frontier_24560_alt_24635_nnz_count_24639, ) = kernel_2240fbc68aca4f70892c2662f35fbeeb(frontier, G, _unvisited_alt_24587, _G_stored_24647, _G_stored_24662, _G_stored_24677, _G_stored_24692, _frontier_24560, _frontier_alt_24571, _unvisited_in_dense_24590, H, W, bc_update, d, nS0, paths, unvisited, upd, __frontier_24560_alt_24635, ___frontier_24560_alt_24635_nnz_count_24639, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(G, 1))
                    __frontier_24560_use_dense_24685 = glam_release!(__frontier_24560_use_dense_24685, glam_args)
                    ___frontier_24560_alt_24635_stored_24695 = glam_nnz(__frontier_24560_alt_24635, ___frontier_24560_alt_24635_nnz_count_24639, 0)
                    ___frontier_24560_alt_24635_stored_24696 = glam_nnz(__frontier_24560_alt_24635, ___frontier_24560_alt_24635_nnz_count_24639, 1)
                    ___frontier_24560_alt_24635_size_24697 = glam_size(__frontier_24560_alt_24635, 0)
                    ___frontier_24560_alt_24635_size_24698 = glam_size(__frontier_24560_alt_24635, 1)
                    __frontier_24560_use_dense_24685 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __frontier_24560_to_sparse_24699 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__frontier_24560_alt_24635, __frontier_24560_to_sparse_24699, __frontier_24560_use_dense_24685, _G_stored_24647, _G_stored_24662, _G_stored_24677, _G_stored_24692, _frontier_24560, _frontier_alt_24571, _unvisited_alt_24587, _unvisited_in_dense_24590, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_2a5ad12cc7894f8d9cad11bf5d2c2fe7(___frontier_24560_alt_24635_stored_24695, ___frontier_24560_alt_24635_stored_24696, ___frontier_24560_alt_24635_size_24697, ___frontier_24560_alt_24635_size_24698, __frontier_24560_alt_24635, _G_stored_24647, _G_stored_24662, _G_stored_24677, _G_stored_24692, _frontier_24560, _frontier_alt_24571, _unvisited_alt_24587, _unvisited_in_dense_24590, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_24560_use_dense_24685, __frontier_24560_to_sparse_24699)
                    ___frontier_24560_alt_24635_size_24697 = glam_release!(___frontier_24560_alt_24635_size_24697, glam_args)
                    ___frontier_24560_alt_24635_size_24698 = glam_release!(___frontier_24560_alt_24635_size_24698, glam_args)
                    ___frontier_24560_alt_24635_stored_24695 = glam_release!(___frontier_24560_alt_24635_stored_24695, glam_args)
                    ___frontier_24560_alt_24635_stored_24696 = glam_release!(___frontier_24560_alt_24635_stored_24696, glam_args)
                    if __frontier_24560_to_sparse_24699[]
                        __frontier_24560_to_sparse_24699 = glam_release!(__frontier_24560_to_sparse_24699, glam_args)
                        _frontier_24560 = glam_release!(_frontier_24560, glam_args)
                        _frontier_24560 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_24560_alt_24635, 0), finch_size(__frontier_24560_alt_24635, 1), ))
                        (__frontier_24560_alt_24635, __frontier_24560_use_dense_24685, _G_stored_24647, _G_stored_24662, _G_stored_24677, _G_stored_24692, _frontier_24560, _frontier_alt_24571, _unvisited_alt_24587, _unvisited_in_dense_24590, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_5eca17589c1948edad48f6edc92b83ef(__frontier_24560_alt_24635, __frontier_24560_use_dense_24685, _G_stored_24647, _G_stored_24662, _G_stored_24677, _G_stored_24692, _frontier_alt_24571, _unvisited_alt_24587, _unvisited_in_dense_24590, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_24560, finch_size(__frontier_24560_alt_24635, 0), finch_size(__frontier_24560_alt_24635, 1))
                    else
                        __frontier_24560_to_sparse_24699 = glam_release!(__frontier_24560_to_sparse_24699, glam_args)
                    end
                else
                    _frontier_24560 = glam_release!(_frontier_24560, glam_args)
                    _frontier_24560 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(frontier, 0), finch_size(G, 1), ))
                    (__frontier_24560_alt_24635, __frontier_24560_use_dense_24685, _G_stored_24647, _G_stored_24662, _G_stored_24677, _G_stored_24692, _frontier_24560, _frontier_alt_24571, _unvisited_alt_24587, _unvisited_in_dense_24590, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_1be52e3461594f29b493a076b5f00046(frontier, G, _unvisited_alt_24587, __frontier_24560_alt_24635, __frontier_24560_use_dense_24685, _G_stored_24647, _G_stored_24662, _G_stored_24677, _G_stored_24692, _frontier_alt_24571, _unvisited_in_dense_24590, H, W, bc_update, d, nS0, paths, unvisited, upd, _frontier_24560, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(G, 1))
                end
                __frontier_24560_in_dense_24638 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_24560_alt_24635, __frontier_24560_in_dense_24638, _G_stored_24647, _G_stored_24662, _G_stored_24677, _G_stored_24692, _frontier_24560, _frontier_alt_24571, _unvisited_alt_24587, _unvisited_in_dense_24590, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_fc935bd7d132452ba22d6c2670706045(__frontier_24560_use_dense_24685, __frontier_24560_alt_24635, _G_stored_24647, _G_stored_24662, _G_stored_24677, _G_stored_24692, _frontier_24560, _frontier_alt_24571, _unvisited_alt_24587, _unvisited_in_dense_24590, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_24560_in_dense_24638)
                __frontier_24560_use_dense_24685 = glam_release!(__frontier_24560_use_dense_24685, glam_args)
            end
        end
        __frontier_alt_24571_size_24577 = glam_size(_frontier_alt_24571, 0)
        __frontier_alt_24571_size_24578 = glam_size(_frontier_alt_24571, 1)
        if __frontier_24560_in_dense_24638[]
            __frontier_24560_stored_24579 = glam_nnz(__frontier_24560_alt_24635, ___frontier_24560_alt_24635_nnz_count_24639, 0)
            __frontier_24560_stored_24580 = glam_nnz(__frontier_24560_alt_24635, ___frontier_24560_alt_24635_nnz_count_24639, 1)
            _frontier_est_24581 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _frontier_use_dense_24576 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__frontier_24560_alt_24635, __frontier_24560_in_dense_24638, _G_stored_24647, _G_stored_24662, _G_stored_24677, _G_stored_24692, _frontier_24560, _frontier_alt_24571, _frontier_use_dense_24576, _unvisited_alt_24587, _unvisited_in_dense_24590, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_2b0029ad8afa46b6b7b8ca5104dc821e(__frontier_24560_stored_24579, __frontier_24560_stored_24580, __frontier_alt_24571_size_24577, __frontier_alt_24571_size_24578, __frontier_24560_alt_24635, __frontier_24560_in_dense_24638, _G_stored_24647, _G_stored_24662, _G_stored_24677, _G_stored_24692, _frontier_24560, _frontier_alt_24571, _unvisited_alt_24587, _unvisited_in_dense_24590, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_est_24581, _frontier_use_dense_24576)
            __frontier_24560_stored_24579 = glam_release!(__frontier_24560_stored_24579, glam_args)
            __frontier_24560_stored_24580 = glam_release!(__frontier_24560_stored_24580, glam_args)
            __frontier_alt_24571_size_24577 = glam_release!(__frontier_alt_24571_size_24577, glam_args)
            __frontier_alt_24571_size_24578 = glam_release!(__frontier_alt_24571_size_24578, glam_args)
            _frontier_est_24581 = glam_release!(_frontier_est_24581, glam_args)
            if _frontier_use_dense_24576[]
                _frontier_alt_24571 = glam_release!(_frontier_alt_24571, glam_args)
                _frontier_alt_24571 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__frontier_24560_alt_24635, 0), finch_size(__frontier_24560_alt_24635, 1), ))
                __frontier_alt_24571_nnz_count_24575 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__frontier_24560_alt_24635, __frontier_24560_in_dense_24638, _G_stored_24647, _G_stored_24662, _G_stored_24677, _G_stored_24692, _frontier_24560, _frontier_alt_24571, _unvisited_alt_24587, _unvisited_in_dense_24590, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_alt_24571_nnz_count_24575, ) = kernel_9c4c5a3c1d4b48f4a663113913c2d64a(__frontier_24560_alt_24635, __frontier_24560_in_dense_24638, _G_stored_24647, _G_stored_24662, _G_stored_24677, _G_stored_24692, _frontier_24560, _unvisited_alt_24587, _unvisited_in_dense_24590, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_alt_24571, __frontier_alt_24571_nnz_count_24575, finch_size(__frontier_24560_alt_24635, 0), finch_size(__frontier_24560_alt_24635, 1))
                _frontier_use_dense_24576 = glam_release!(_frontier_use_dense_24576, glam_args)
                __frontier_alt_24571_stored_24582 = glam_nnz(_frontier_alt_24571, __frontier_alt_24571_nnz_count_24575, 0)
                __frontier_alt_24571_stored_24583 = glam_nnz(_frontier_alt_24571, __frontier_alt_24571_nnz_count_24575, 1)
                __frontier_alt_24571_nnz_count_24575 = glam_release!(__frontier_alt_24571_nnz_count_24575, glam_args)
                __frontier_alt_24571_size_24584 = glam_size(_frontier_alt_24571, 0)
                __frontier_alt_24571_size_24585 = glam_size(_frontier_alt_24571, 1)
                _frontier_use_dense_24576 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _frontier_to_sparse_24586 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_24560_alt_24635, __frontier_24560_in_dense_24638, _G_stored_24647, _G_stored_24662, _G_stored_24677, _G_stored_24692, _frontier_24560, _frontier_alt_24571, _frontier_to_sparse_24586, _frontier_use_dense_24576, _unvisited_alt_24587, _unvisited_in_dense_24590, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_17dc83eff0f34910b773758edfe2fbbb(__frontier_alt_24571_stored_24582, __frontier_alt_24571_stored_24583, __frontier_alt_24571_size_24584, __frontier_alt_24571_size_24585, __frontier_24560_alt_24635, __frontier_24560_in_dense_24638, _G_stored_24647, _G_stored_24662, _G_stored_24677, _G_stored_24692, _frontier_24560, _frontier_alt_24571, _unvisited_alt_24587, _unvisited_in_dense_24590, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_use_dense_24576, _frontier_to_sparse_24586)
                __frontier_alt_24571_size_24584 = glam_release!(__frontier_alt_24571_size_24584, glam_args)
                __frontier_alt_24571_size_24585 = glam_release!(__frontier_alt_24571_size_24585, glam_args)
                __frontier_alt_24571_stored_24582 = glam_release!(__frontier_alt_24571_stored_24582, glam_args)
                __frontier_alt_24571_stored_24583 = glam_release!(__frontier_alt_24571_stored_24583, glam_args)
                if _frontier_to_sparse_24586[]
                    _frontier_to_sparse_24586 = glam_release!(_frontier_to_sparse_24586, glam_args)
                    frontier = glam_release!(frontier, glam_args)
                    frontier = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_24560_alt_24635, 0), finch_size(__frontier_24560_alt_24635, 1), ))
                    (__frontier_24560_alt_24635, __frontier_24560_in_dense_24638, _G_stored_24647, _G_stored_24662, _G_stored_24677, _G_stored_24692, _frontier_24560, _frontier_alt_24571, _frontier_use_dense_24576, _unvisited_alt_24587, _unvisited_in_dense_24590, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_0dece390ebbc44cb8bd5de9f87731c20(__frontier_24560_alt_24635, __frontier_24560_in_dense_24638, _G_stored_24647, _G_stored_24662, _G_stored_24677, _G_stored_24692, _frontier_24560, _frontier_alt_24571, _frontier_use_dense_24576, _unvisited_alt_24587, _unvisited_in_dense_24590, G, H, W, bc_update, d, nS0, paths, unvisited, upd, frontier, finch_size(__frontier_24560_alt_24635, 0), finch_size(__frontier_24560_alt_24635, 1))
                else
                    _frontier_to_sparse_24586 = glam_release!(_frontier_to_sparse_24586, glam_args)
                end
            else
                frontier = glam_release!(frontier, glam_args)
                frontier = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_24560_alt_24635, 0), finch_size(__frontier_24560_alt_24635, 1), ))
                (__frontier_24560_alt_24635, __frontier_24560_in_dense_24638, _G_stored_24647, _G_stored_24662, _G_stored_24677, _G_stored_24692, _frontier_24560, _frontier_alt_24571, _frontier_use_dense_24576, _unvisited_alt_24587, _unvisited_in_dense_24590, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_0dece390ebbc44cb8bd5de9f87731c20(__frontier_24560_alt_24635, __frontier_24560_in_dense_24638, _G_stored_24647, _G_stored_24662, _G_stored_24677, _G_stored_24692, _frontier_24560, _frontier_alt_24571, _frontier_use_dense_24576, _unvisited_alt_24587, _unvisited_in_dense_24590, G, H, W, bc_update, d, nS0, paths, unvisited, upd, frontier, finch_size(__frontier_24560_alt_24635, 0), finch_size(__frontier_24560_alt_24635, 1))
            end
        else
            __frontier_24560_stored_24579 = glam_dimension_size(_frontier_24560, 0)
            __frontier_24560_stored_24580 = glam_dimension_size(_frontier_24560, 1)
            _frontier_est_24581 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _frontier_use_dense_24576 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__frontier_24560_alt_24635, __frontier_24560_in_dense_24638, _G_stored_24647, _G_stored_24662, _G_stored_24677, _G_stored_24692, _frontier_24560, _frontier_alt_24571, _frontier_use_dense_24576, _unvisited_alt_24587, _unvisited_in_dense_24590, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_2b0029ad8afa46b6b7b8ca5104dc821e(__frontier_24560_stored_24579, __frontier_24560_stored_24580, __frontier_alt_24571_size_24577, __frontier_alt_24571_size_24578, __frontier_24560_alt_24635, __frontier_24560_in_dense_24638, _G_stored_24647, _G_stored_24662, _G_stored_24677, _G_stored_24692, _frontier_24560, _frontier_alt_24571, _unvisited_alt_24587, _unvisited_in_dense_24590, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_est_24581, _frontier_use_dense_24576)
            __frontier_24560_stored_24579 = glam_release!(__frontier_24560_stored_24579, glam_args)
            __frontier_24560_stored_24580 = glam_release!(__frontier_24560_stored_24580, glam_args)
            __frontier_alt_24571_size_24577 = glam_release!(__frontier_alt_24571_size_24577, glam_args)
            __frontier_alt_24571_size_24578 = glam_release!(__frontier_alt_24571_size_24578, glam_args)
            _frontier_est_24581 = glam_release!(_frontier_est_24581, glam_args)
            if _frontier_use_dense_24576[]
                _frontier_alt_24571 = glam_release!(_frontier_alt_24571, glam_args)
                _frontier_alt_24571 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_frontier_24560, 0), finch_size(_frontier_24560, 1), ))
                __frontier_alt_24571_nnz_count_24575 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__frontier_24560_alt_24635, __frontier_24560_in_dense_24638, _G_stored_24647, _G_stored_24662, _G_stored_24677, _G_stored_24692, _frontier_24560, _frontier_alt_24571, _unvisited_alt_24587, _unvisited_in_dense_24590, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_alt_24571_nnz_count_24575, ) = kernel_e0ed8431198e4afcbc9a8626b5ee6bd6(_frontier_24560, __frontier_24560_alt_24635, __frontier_24560_in_dense_24638, _G_stored_24647, _G_stored_24662, _G_stored_24677, _G_stored_24692, _unvisited_alt_24587, _unvisited_in_dense_24590, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_alt_24571, __frontier_alt_24571_nnz_count_24575, finch_size(_frontier_24560, 0), finch_size(_frontier_24560, 1))
                _frontier_use_dense_24576 = glam_release!(_frontier_use_dense_24576, glam_args)
                __frontier_alt_24571_stored_24582 = glam_nnz(_frontier_alt_24571, __frontier_alt_24571_nnz_count_24575, 0)
                __frontier_alt_24571_stored_24583 = glam_nnz(_frontier_alt_24571, __frontier_alt_24571_nnz_count_24575, 1)
                __frontier_alt_24571_nnz_count_24575 = glam_release!(__frontier_alt_24571_nnz_count_24575, glam_args)
                __frontier_alt_24571_size_24584 = glam_size(_frontier_alt_24571, 0)
                __frontier_alt_24571_size_24585 = glam_size(_frontier_alt_24571, 1)
                _frontier_use_dense_24576 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _frontier_to_sparse_24586 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_24560_alt_24635, __frontier_24560_in_dense_24638, _G_stored_24647, _G_stored_24662, _G_stored_24677, _G_stored_24692, _frontier_24560, _frontier_alt_24571, _frontier_to_sparse_24586, _frontier_use_dense_24576, _unvisited_alt_24587, _unvisited_in_dense_24590, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_17dc83eff0f34910b773758edfe2fbbb(__frontier_alt_24571_stored_24582, __frontier_alt_24571_stored_24583, __frontier_alt_24571_size_24584, __frontier_alt_24571_size_24585, __frontier_24560_alt_24635, __frontier_24560_in_dense_24638, _G_stored_24647, _G_stored_24662, _G_stored_24677, _G_stored_24692, _frontier_24560, _frontier_alt_24571, _unvisited_alt_24587, _unvisited_in_dense_24590, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_use_dense_24576, _frontier_to_sparse_24586)
                __frontier_alt_24571_size_24584 = glam_release!(__frontier_alt_24571_size_24584, glam_args)
                __frontier_alt_24571_size_24585 = glam_release!(__frontier_alt_24571_size_24585, glam_args)
                __frontier_alt_24571_stored_24582 = glam_release!(__frontier_alt_24571_stored_24582, glam_args)
                __frontier_alt_24571_stored_24583 = glam_release!(__frontier_alt_24571_stored_24583, glam_args)
                if _frontier_to_sparse_24586[]
                    _frontier_to_sparse_24586 = glam_release!(_frontier_to_sparse_24586, glam_args)
                    frontier = glam_release!(frontier, glam_args)
                    frontier = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_frontier_alt_24571, 0), finch_size(_frontier_alt_24571, 1), ))
                    (__frontier_24560_alt_24635, __frontier_24560_in_dense_24638, _G_stored_24647, _G_stored_24662, _G_stored_24677, _G_stored_24692, _frontier_24560, _frontier_alt_24571, _frontier_use_dense_24576, _unvisited_alt_24587, _unvisited_in_dense_24590, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_975f65b3f69143a294ff7b536ccbea22(_frontier_alt_24571, __frontier_24560_alt_24635, __frontier_24560_in_dense_24638, _G_stored_24647, _G_stored_24662, _G_stored_24677, _G_stored_24692, _frontier_24560, _frontier_use_dense_24576, _unvisited_alt_24587, _unvisited_in_dense_24590, G, H, W, bc_update, d, nS0, paths, unvisited, upd, frontier, finch_size(_frontier_alt_24571, 0), finch_size(_frontier_alt_24571, 1))
                else
                    _frontier_to_sparse_24586 = glam_release!(_frontier_to_sparse_24586, glam_args)
                end
            else
                frontier = glam_release!(frontier, glam_args)
                frontier = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_frontier_24560, 0), finch_size(_frontier_24560, 1), ))
                (__frontier_24560_alt_24635, __frontier_24560_in_dense_24638, _G_stored_24647, _G_stored_24662, _G_stored_24677, _G_stored_24692, _frontier_24560, _frontier_alt_24571, _frontier_use_dense_24576, _unvisited_alt_24587, _unvisited_in_dense_24590, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_0ac4509dd5ae48d9a59b91cc436fbbab(_frontier_24560, __frontier_24560_alt_24635, __frontier_24560_in_dense_24638, _G_stored_24647, _G_stored_24662, _G_stored_24677, _G_stored_24692, _frontier_alt_24571, _frontier_use_dense_24576, _unvisited_alt_24587, _unvisited_in_dense_24590, G, H, W, bc_update, d, nS0, paths, unvisited, upd, frontier, finch_size(_frontier_24560, 0), finch_size(_frontier_24560, 1))
            end
        end
        _frontier_in_dense_24574 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (__frontier_24560_alt_24635, __frontier_24560_in_dense_24638, _G_stored_24647, _G_stored_24662, _G_stored_24677, _G_stored_24692, _frontier_24560, _frontier_alt_24571, _frontier_in_dense_24574, _frontier_use_dense_24576, _unvisited_alt_24587, _unvisited_in_dense_24590, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_cb650de536874230a3c1d2cf03819d23(_frontier_use_dense_24576, __frontier_24560_alt_24635, __frontier_24560_in_dense_24638, _G_stored_24647, _G_stored_24662, _G_stored_24677, _G_stored_24692, _frontier_24560, _frontier_alt_24571, _unvisited_alt_24587, _unvisited_in_dense_24590, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_in_dense_24574)
        if _frontier_use_dense_24576[]
            _frontier_use_dense_24576 = glam_release!(_frontier_use_dense_24576, glam_args)
            nonempty = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__frontier_24560_alt_24635, __frontier_24560_in_dense_24638, _G_stored_24647, _G_stored_24662, _G_stored_24677, _G_stored_24692, _frontier_24560, _frontier_alt_24571, _frontier_in_dense_24574, _unvisited_alt_24587, _unvisited_in_dense_24590, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, ) = kernel_a132374e5a4542e8b83ebfcc3d9b9975(_frontier_alt_24571, __frontier_24560_alt_24635, __frontier_24560_in_dense_24638, _G_stored_24647, _G_stored_24662, _G_stored_24677, _G_stored_24692, _frontier_24560, _frontier_in_dense_24574, _unvisited_alt_24587, _unvisited_in_dense_24590, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, nonempty, finch_size(_frontier_alt_24571, 0), finch_size(_frontier_alt_24571, 1))
        else
            _frontier_use_dense_24576 = glam_release!(_frontier_use_dense_24576, glam_args)
            nonempty = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__frontier_24560_alt_24635, __frontier_24560_in_dense_24638, _G_stored_24647, _G_stored_24662, _G_stored_24677, _G_stored_24692, _frontier_24560, _frontier_alt_24571, _frontier_in_dense_24574, _unvisited_alt_24587, _unvisited_in_dense_24590, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, ) = kernel_7fb6a9ce86f04b94a092e40983eed118(frontier, __frontier_24560_alt_24635, __frontier_24560_in_dense_24638, _G_stored_24647, _G_stored_24662, _G_stored_24677, _G_stored_24692, _frontier_24560, _frontier_alt_24571, _frontier_in_dense_24574, _unvisited_alt_24587, _unvisited_in_dense_24590, G, H, W, bc_update, d, nS0, paths, unvisited, upd, nonempty, finch_size(frontier, 0), finch_size(frontier, 1))
        end
    end
    nonempty = glam_release!(nonempty, glam_args)
    ___frontier_24560_alt_24635_nnz_count_24639 = glam_release!(___frontier_24560_alt_24635_nnz_count_24639, glam_args)
    __frontier_24560_alt_24635 = glam_release!(__frontier_24560_alt_24635, glam_args)
    _G_stored_24647 = glam_release!(_G_stored_24647, glam_args)
    _G_stored_24662 = glam_release!(_G_stored_24662, glam_args)
    _G_stored_24677 = glam_release!(_G_stored_24677, glam_args)
    _G_stored_24692 = glam_release!(_G_stored_24692, glam_args)
    _frontier_24560 = glam_release!(_frontier_24560, glam_args)
    _frontier_alt_24571 = glam_release!(_frontier_alt_24571, glam_args)
    _unvisited_alt_24587 = glam_release!(_unvisited_alt_24587, glam_args)
    _unvisited_nnz_count_24591 = glam_release!(_unvisited_nnz_count_24591, glam_args)
    frontier = glam_release!(frontier, glam_args)
    unvisited = glam_release!(unvisited, glam_args)
    if _frontier_in_dense_24574[]
        _frontier_in_dense_24574 = glam_release!(_frontier_in_dense_24574, glam_args)
    else
        _frontier_in_dense_24574 = glam_release!(_frontier_in_dense_24574, glam_args)
    end
    _unvisited_in_alt_24634 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (__frontier_24560_in_dense_24638, _unvisited_in_alt_24634, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_3903e0a647bf43e597517d46ecc60b17(_unvisited_in_dense_24590, __frontier_24560_in_dense_24638, G, H, W, bc_update, d, nS0, paths, upd, _unvisited_in_alt_24634)
    _unvisited_in_dense_24590 = glam_release!(_unvisited_in_dense_24590, glam_args)
    if _unvisited_in_alt_24634[]
        _unvisited_in_alt_24634 = glam_release!(_unvisited_in_alt_24634, glam_args)
    else
        _unvisited_in_alt_24634 = glam_release!(_unvisited_in_alt_24634, glam_args)
    end
    if __frontier_24560_in_dense_24638[]
        __frontier_24560_in_dense_24638 = glam_release!(__frontier_24560_in_dense_24638, glam_args)
    else
        __frontier_24560_in_dense_24638 = glam_release!(__frontier_24560_in_dense_24638, glam_args)
    end
    _condition_24568 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (_condition_24568, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_f603f749e38f43639abf98bf36224e4e(bc_update, d, G, H, W, nS0, paths, upd, _condition_24568, finch_size(bc_update, 0), finch_size(bc_update, 1))
    _init_arg_24701 = glam_size(W, 0)
    _init_arg_24702 = glam_size(W, 1)
    _W_alt_24700 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(_init_arg_24701[]) * Int(_init_arg_24702[]))), Int(_init_arg_24702[])), Int(_init_arg_24701[])))
    _init_arg_24701 = glam_release!(_init_arg_24701, glam_args)
    _init_arg_24702 = glam_release!(_init_arg_24702, glam_args)
    __W_alt_24700_nnz_count_24704 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
    __W_alt_24700_nnz_count_24704 = glam_release!(__W_alt_24700_nnz_count_24704, glam_args)
    _W_in_dense_24703 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (_W_alt_24700, _W_in_dense_24703, _condition_24568, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_e3fad85b361543119799001294f5263b(_W_alt_24700, _condition_24568, G, H, W, bc_update, d, nS0, paths, upd, _W_in_dense_24703)
    _init_arg_24717 = glam_size(upd, 0)
    _init_arg_24718 = glam_size(upd, 1)
    _upd_alt_24716 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(_init_arg_24717[]) * Int(_init_arg_24718[]))), Int(_init_arg_24718[])), Int(_init_arg_24717[])))
    _init_arg_24717 = glam_release!(_init_arg_24717, glam_args)
    _init_arg_24718 = glam_release!(_init_arg_24718, glam_args)
    __upd_alt_24716_nnz_count_24720 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
    __upd_alt_24716_nnz_count_24720 = glam_release!(__upd_alt_24716_nnz_count_24720, glam_args)
    _upd_in_dense_24719 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (_W_alt_24700, _W_in_dense_24703, _condition_24568, _upd_alt_24716, _upd_in_dense_24719, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_f0d3242bb4574a32b578664a30a25286(_W_alt_24700, _W_in_dense_24703, _condition_24568, _upd_alt_24716, G, H, W, bc_update, d, nS0, paths, upd, _upd_in_dense_24719)
    while _condition_24568[]
        _condition_24568 = glam_release!(_condition_24568, glam_args)
        _H_size_24555 = glam_size(H, 1)
        _W_in_dense_24703 = glam_release!(_W_in_dense_24703, glam_args)
        _upd_in_dense_24719 = glam_release!(_upd_in_dense_24719, glam_args)
        _H_size_24556 = glam_size(H, 2)
        _H_slice_24554 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, fill(Bool(false), 0)), Int(_H_size_24556[]), Finch.PlusOneVector(zeros(Int64, Int(_H_size_24555[]) + 1)), Finch.PlusOneVector(Int64[])), Int(_H_size_24555[])))
        _init_arg_24569 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        (_H_size_24555, _H_size_24556, _H_slice_24554, _W_alt_24700, _upd_alt_24716, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_5b064b4ddc3445b4bb2c047878a5ab18(d, _H_slice_24554, H, _H_size_24555, _H_size_24556, _W_alt_24700, _upd_alt_24716, G, W, bc_update, nS0, paths, upd, _init_arg_24569, finch_size(H, 1), finch_size(H, 2))
        _init_arg_24569 = glam_release!(_init_arg_24569, glam_args)
        __W_alt_24700_size_24706 = glam_size(_W_alt_24700, 0)
        __W_alt_24700_size_24707 = glam_size(_W_alt_24700, 1)
        __H_slice_24554_stored_24708 = glam_dimension_size(_H_slice_24554, 0)
        __H_slice_24554_stored_24709 = glam_dimension_size(_H_slice_24554, 1)
        _W_est_24710 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        _W_use_dense_24705 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (_H_size_24555, _H_size_24556, _H_slice_24554, _W_alt_24700, _W_use_dense_24705, _upd_alt_24716, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_2bae81af249247438dd722c9f0f89c8c(__H_slice_24554_stored_24708, __H_slice_24554_stored_24709, __W_alt_24700_size_24706, __W_alt_24700_size_24707, _H_size_24555, _H_size_24556, _H_slice_24554, _W_alt_24700, _upd_alt_24716, G, H, W, bc_update, d, nS0, paths, upd, _W_est_24710, _W_use_dense_24705)
        __H_slice_24554_stored_24708 = glam_release!(__H_slice_24554_stored_24708, glam_args)
        __H_slice_24554_stored_24709 = glam_release!(__H_slice_24554_stored_24709, glam_args)
        __W_alt_24700_size_24706 = glam_release!(__W_alt_24700_size_24706, glam_args)
        __W_alt_24700_size_24707 = glam_release!(__W_alt_24700_size_24707, glam_args)
        _W_est_24710 = glam_release!(_W_est_24710, glam_args)
        if _W_use_dense_24705[]
            _W_alt_24700 = glam_release!(_W_alt_24700, glam_args)
            _W_alt_24700 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_H_slice_24554, 0), finch_size(_H_slice_24554, 1), ))
            __W_alt_24700_nnz_count_24704 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (_H_size_24555, _H_size_24556, _W_alt_24700, _upd_alt_24716, G, H, W, bc_update, d, nS0, paths, upd, __W_alt_24700_nnz_count_24704, ) = kernel_7899d628b76f406db538b22a45e2e925(_H_slice_24554, bc_update, paths, _H_size_24555, _H_size_24556, _upd_alt_24716, G, H, W, d, nS0, upd, _W_alt_24700, __W_alt_24700_nnz_count_24704, finch_size(_H_slice_24554, 0), finch_size(_H_slice_24554, 1))
            _H_slice_24554 = glam_release!(_H_slice_24554, glam_args)
            _W_use_dense_24705 = glam_release!(_W_use_dense_24705, glam_args)
            __W_alt_24700_stored_24711 = glam_nnz(_W_alt_24700, __W_alt_24700_nnz_count_24704, 0)
            __W_alt_24700_stored_24712 = glam_nnz(_W_alt_24700, __W_alt_24700_nnz_count_24704, 1)
            __W_alt_24700_nnz_count_24704 = glam_release!(__W_alt_24700_nnz_count_24704, glam_args)
            __W_alt_24700_size_24713 = glam_size(_W_alt_24700, 0)
            __W_alt_24700_size_24714 = glam_size(_W_alt_24700, 1)
            _W_use_dense_24705 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            _W_to_sparse_24715 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_H_size_24555, _H_size_24556, _W_alt_24700, _W_to_sparse_24715, _W_use_dense_24705, _upd_alt_24716, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_f7edcb7e0553442cb813ec9b6eb0b00a(__W_alt_24700_stored_24711, __W_alt_24700_stored_24712, __W_alt_24700_size_24713, __W_alt_24700_size_24714, _H_size_24555, _H_size_24556, _W_alt_24700, _upd_alt_24716, G, H, W, bc_update, d, nS0, paths, upd, _W_use_dense_24705, _W_to_sparse_24715)
            __W_alt_24700_size_24713 = glam_release!(__W_alt_24700_size_24713, glam_args)
            __W_alt_24700_size_24714 = glam_release!(__W_alt_24700_size_24714, glam_args)
            __W_alt_24700_stored_24711 = glam_release!(__W_alt_24700_stored_24711, glam_args)
            __W_alt_24700_stored_24712 = glam_release!(__W_alt_24700_stored_24712, glam_args)
            if _W_to_sparse_24715[]
                _W_to_sparse_24715 = glam_release!(_W_to_sparse_24715, glam_args)
                W = glam_release!(W, glam_args)
                W = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_W_alt_24700, 0), finch_size(_W_alt_24700, 1), ))
                (_H_size_24555, _H_size_24556, _W_alt_24700, _W_use_dense_24705, _upd_alt_24716, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_293e07c8c3cb495f8ea2eda9dbb2365e(_W_alt_24700, _H_size_24555, _H_size_24556, _W_use_dense_24705, _upd_alt_24716, G, H, bc_update, d, nS0, paths, upd, W, finch_size(_W_alt_24700, 0), finch_size(_W_alt_24700, 1))
            else
                _W_to_sparse_24715 = glam_release!(_W_to_sparse_24715, glam_args)
            end
        else
            W = glam_release!(W, glam_args)
            W = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_H_slice_24554, 0), finch_size(_H_slice_24554, 1), ))
            (_H_size_24555, _H_size_24556, _W_alt_24700, _W_use_dense_24705, _upd_alt_24716, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_b16cb97044e14433b85eb5e3f6346384(_H_slice_24554, bc_update, paths, _H_size_24555, _H_size_24556, _W_alt_24700, _W_use_dense_24705, _upd_alt_24716, G, H, d, nS0, upd, W, finch_size(_H_slice_24554, 0), finch_size(_H_slice_24554, 1))
            _H_slice_24554 = glam_release!(_H_slice_24554, glam_args)
        end
        _W_in_dense_24703 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (_H_size_24555, _H_size_24556, _W_alt_24700, _W_in_dense_24703, _W_use_dense_24705, _upd_alt_24716, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_0eb08bcf51a849518e6deba013411de0(_W_use_dense_24705, _H_size_24555, _H_size_24556, _W_alt_24700, _upd_alt_24716, G, H, W, bc_update, d, nS0, paths, upd, _W_in_dense_24703)
        _H_slice_24557 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, fill(Bool(false), 0)), Int(_H_size_24556[]), Finch.PlusOneVector(zeros(Int64, Int(_H_size_24555[]) + 1)), Finch.PlusOneVector(Int64[])), Int(_H_size_24555[])))
        _H_size_24555 = glam_release!(_H_size_24555, glam_args)
        _H_size_24556 = glam_release!(_H_size_24556, glam_args)
        _init_arg_24570 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        (_H_slice_24557, _W_alt_24700, _W_in_dense_24703, _W_use_dense_24705, _upd_alt_24716, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_2f4bf1521ba04a10add6ccdf4d6d3869(d, _H_slice_24557, H, _W_alt_24700, _W_in_dense_24703, _W_use_dense_24705, _upd_alt_24716, G, W, bc_update, nS0, paths, upd, _init_arg_24570, finch_size(H, 1), finch_size(H, 2))
        _init_arg_24570 = glam_release!(_init_arg_24570, glam_args)
        if _W_use_dense_24705[]
            _W_use_dense_24705 = glam_release!(_W_use_dense_24705, glam_args)
            __upd_alt_24716_size_24722 = glam_size(_upd_alt_24716, 0)
            __upd_alt_24716_size_24723 = glam_size(_upd_alt_24716, 1)
            __H_slice_24557_stored_24724 = glam_dimension_size(_H_slice_24557, 0)
            __H_slice_24557_stored_24725 = glam_dimension_size(_H_slice_24557, 1)
            _upd_est_24726 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _upd_use_dense_24721 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_H_slice_24557, _W_alt_24700, _W_in_dense_24703, _upd_alt_24716, _upd_use_dense_24721, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_4e339e107f3f4546b5874d893f5baef5(__H_slice_24557_stored_24724, __H_slice_24557_stored_24725, __upd_alt_24716_size_24722, __upd_alt_24716_size_24723, _H_slice_24557, _W_alt_24700, _W_in_dense_24703, _upd_alt_24716, G, H, W, bc_update, d, nS0, paths, upd, _upd_est_24726, _upd_use_dense_24721)
            __H_slice_24557_stored_24724 = glam_release!(__H_slice_24557_stored_24724, glam_args)
            __H_slice_24557_stored_24725 = glam_release!(__H_slice_24557_stored_24725, glam_args)
            __upd_alt_24716_size_24722 = glam_release!(__upd_alt_24716_size_24722, glam_args)
            __upd_alt_24716_size_24723 = glam_release!(__upd_alt_24716_size_24723, glam_args)
            _upd_est_24726 = glam_release!(_upd_est_24726, glam_args)
            if _upd_use_dense_24721[]
                _upd_alt_24716 = glam_release!(_upd_alt_24716, glam_args)
                _upd_alt_24716 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_H_slice_24557, 0), finch_size(_H_slice_24557, 1), ))
                __upd_alt_24716_nnz_count_24720 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (_W_alt_24700, _W_in_dense_24703, _upd_alt_24716, G, H, W, bc_update, d, nS0, paths, upd, __upd_alt_24716_nnz_count_24720, ) = kernel_e892fcd939c0425eb15f2f6bc0c701fd(_H_slice_24557, G, _W_alt_24700, _W_in_dense_24703, H, W, bc_update, d, nS0, paths, upd, _upd_alt_24716, __upd_alt_24716_nnz_count_24720, finch_size(_H_slice_24557, 0), finch_size(_H_slice_24557, 1), finch_size(G, 1))
                _H_slice_24557 = glam_release!(_H_slice_24557, glam_args)
                _upd_use_dense_24721 = glam_release!(_upd_use_dense_24721, glam_args)
                __upd_alt_24716_stored_24727 = glam_nnz(_upd_alt_24716, __upd_alt_24716_nnz_count_24720, 0)
                __upd_alt_24716_stored_24728 = glam_nnz(_upd_alt_24716, __upd_alt_24716_nnz_count_24720, 1)
                __upd_alt_24716_nnz_count_24720 = glam_release!(__upd_alt_24716_nnz_count_24720, glam_args)
                __upd_alt_24716_size_24729 = glam_size(_upd_alt_24716, 0)
                __upd_alt_24716_size_24730 = glam_size(_upd_alt_24716, 1)
                _upd_use_dense_24721 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _upd_to_sparse_24731 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_W_alt_24700, _W_in_dense_24703, _upd_alt_24716, _upd_to_sparse_24731, _upd_use_dense_24721, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_911ed59722de496d8133f73f6cd812e3(__upd_alt_24716_stored_24727, __upd_alt_24716_stored_24728, __upd_alt_24716_size_24729, __upd_alt_24716_size_24730, _W_alt_24700, _W_in_dense_24703, _upd_alt_24716, G, H, W, bc_update, d, nS0, paths, upd, _upd_use_dense_24721, _upd_to_sparse_24731)
                __upd_alt_24716_size_24729 = glam_release!(__upd_alt_24716_size_24729, glam_args)
                __upd_alt_24716_size_24730 = glam_release!(__upd_alt_24716_size_24730, glam_args)
                __upd_alt_24716_stored_24727 = glam_release!(__upd_alt_24716_stored_24727, glam_args)
                __upd_alt_24716_stored_24728 = glam_release!(__upd_alt_24716_stored_24728, glam_args)
                if _upd_to_sparse_24731[]
                    _upd_to_sparse_24731 = glam_release!(_upd_to_sparse_24731, glam_args)
                    upd = glam_release!(upd, glam_args)
                    upd = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_upd_alt_24716, 0), finch_size(_upd_alt_24716, 1), ))
                    (_W_alt_24700, _W_in_dense_24703, _upd_alt_24716, _upd_use_dense_24721, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_06b6622d56d740f6a8c97e536ca658be(_upd_alt_24716, _W_alt_24700, _W_in_dense_24703, _upd_use_dense_24721, G, H, W, bc_update, d, nS0, paths, upd, finch_size(_upd_alt_24716, 0), finch_size(_upd_alt_24716, 1))
                else
                    _upd_to_sparse_24731 = glam_release!(_upd_to_sparse_24731, glam_args)
                end
            else
                upd = glam_release!(upd, glam_args)
                upd = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_H_slice_24557, 0), finch_size(_H_slice_24557, 1), ))
                (_W_alt_24700, _W_in_dense_24703, _upd_alt_24716, _upd_use_dense_24721, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_3ae5c32b384342669abbb668027e753f(_H_slice_24557, G, _W_alt_24700, _W_in_dense_24703, _upd_alt_24716, _upd_use_dense_24721, H, W, bc_update, d, nS0, paths, upd, finch_size(_H_slice_24557, 0), finch_size(_H_slice_24557, 1), finch_size(G, 1))
                _H_slice_24557 = glam_release!(_H_slice_24557, glam_args)
            end
            _upd_in_dense_24719 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_W_alt_24700, _W_in_dense_24703, _upd_alt_24716, _upd_in_dense_24719, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_629e61ced59b4985aca421cf5adff1fa(_upd_use_dense_24721, _W_alt_24700, _W_in_dense_24703, _upd_alt_24716, G, H, W, bc_update, d, nS0, paths, upd, _upd_in_dense_24719)
            _upd_use_dense_24721 = glam_release!(_upd_use_dense_24721, glam_args)
        else
            _W_use_dense_24705 = glam_release!(_W_use_dense_24705, glam_args)
            __upd_alt_24716_size_24733 = glam_size(_upd_alt_24716, 0)
            __upd_alt_24716_size_24734 = glam_size(_upd_alt_24716, 1)
            __H_slice_24557_stored_24735 = glam_dimension_size(_H_slice_24557, 0)
            __H_slice_24557_stored_24736 = glam_dimension_size(_H_slice_24557, 1)
            _upd_est_24737 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _upd_use_dense_24732 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_H_slice_24557, _W_alt_24700, _W_in_dense_24703, _upd_alt_24716, _upd_use_dense_24732, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_4e339e107f3f4546b5874d893f5baef5(__H_slice_24557_stored_24735, __H_slice_24557_stored_24736, __upd_alt_24716_size_24733, __upd_alt_24716_size_24734, _H_slice_24557, _W_alt_24700, _W_in_dense_24703, _upd_alt_24716, G, H, W, bc_update, d, nS0, paths, upd, _upd_est_24737, _upd_use_dense_24732)
            __H_slice_24557_stored_24735 = glam_release!(__H_slice_24557_stored_24735, glam_args)
            __H_slice_24557_stored_24736 = glam_release!(__H_slice_24557_stored_24736, glam_args)
            __upd_alt_24716_size_24733 = glam_release!(__upd_alt_24716_size_24733, glam_args)
            __upd_alt_24716_size_24734 = glam_release!(__upd_alt_24716_size_24734, glam_args)
            _upd_est_24737 = glam_release!(_upd_est_24737, glam_args)
            if _upd_use_dense_24732[]
                _upd_alt_24716 = glam_release!(_upd_alt_24716, glam_args)
                _upd_alt_24716 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_H_slice_24557, 0), finch_size(_H_slice_24557, 1), ))
                __upd_alt_24716_nnz_count_24720 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (_W_alt_24700, _W_in_dense_24703, _upd_alt_24716, G, H, W, bc_update, d, nS0, paths, upd, __upd_alt_24716_nnz_count_24720, ) = kernel_d07eb38a5dd546198370313d4f4e95b2(_H_slice_24557, G, W, _W_alt_24700, _W_in_dense_24703, H, bc_update, d, nS0, paths, upd, _upd_alt_24716, __upd_alt_24716_nnz_count_24720, finch_size(_H_slice_24557, 0), finch_size(_H_slice_24557, 1), finch_size(G, 1))
                _H_slice_24557 = glam_release!(_H_slice_24557, glam_args)
                _upd_use_dense_24732 = glam_release!(_upd_use_dense_24732, glam_args)
                __upd_alt_24716_stored_24738 = glam_nnz(_upd_alt_24716, __upd_alt_24716_nnz_count_24720, 0)
                __upd_alt_24716_stored_24739 = glam_nnz(_upd_alt_24716, __upd_alt_24716_nnz_count_24720, 1)
                __upd_alt_24716_nnz_count_24720 = glam_release!(__upd_alt_24716_nnz_count_24720, glam_args)
                __upd_alt_24716_size_24740 = glam_size(_upd_alt_24716, 0)
                __upd_alt_24716_size_24741 = glam_size(_upd_alt_24716, 1)
                _upd_use_dense_24732 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _upd_to_sparse_24742 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_W_alt_24700, _W_in_dense_24703, _upd_alt_24716, _upd_to_sparse_24742, _upd_use_dense_24732, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_911ed59722de496d8133f73f6cd812e3(__upd_alt_24716_stored_24738, __upd_alt_24716_stored_24739, __upd_alt_24716_size_24740, __upd_alt_24716_size_24741, _W_alt_24700, _W_in_dense_24703, _upd_alt_24716, G, H, W, bc_update, d, nS0, paths, upd, _upd_use_dense_24732, _upd_to_sparse_24742)
                __upd_alt_24716_size_24740 = glam_release!(__upd_alt_24716_size_24740, glam_args)
                __upd_alt_24716_size_24741 = glam_release!(__upd_alt_24716_size_24741, glam_args)
                __upd_alt_24716_stored_24738 = glam_release!(__upd_alt_24716_stored_24738, glam_args)
                __upd_alt_24716_stored_24739 = glam_release!(__upd_alt_24716_stored_24739, glam_args)
                if _upd_to_sparse_24742[]
                    _upd_to_sparse_24742 = glam_release!(_upd_to_sparse_24742, glam_args)
                    upd = glam_release!(upd, glam_args)
                    upd = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_upd_alt_24716, 0), finch_size(_upd_alt_24716, 1), ))
                    (_W_alt_24700, _W_in_dense_24703, _upd_alt_24716, _upd_use_dense_24732, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_06b6622d56d740f6a8c97e536ca658be(_upd_alt_24716, _W_alt_24700, _W_in_dense_24703, _upd_use_dense_24732, G, H, W, bc_update, d, nS0, paths, upd, finch_size(_upd_alt_24716, 0), finch_size(_upd_alt_24716, 1))
                else
                    _upd_to_sparse_24742 = glam_release!(_upd_to_sparse_24742, glam_args)
                end
            else
                upd = glam_release!(upd, glam_args)
                upd = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_H_slice_24557, 0), finch_size(_H_slice_24557, 1), ))
                (_W_alt_24700, _W_in_dense_24703, _upd_alt_24716, _upd_use_dense_24732, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_a2c884e865574525873c895db9ce7072(_H_slice_24557, G, W, _W_alt_24700, _W_in_dense_24703, _upd_alt_24716, _upd_use_dense_24732, H, bc_update, d, nS0, paths, upd, finch_size(_H_slice_24557, 0), finch_size(_H_slice_24557, 1), finch_size(G, 1))
                _H_slice_24557 = glam_release!(_H_slice_24557, glam_args)
            end
            _upd_in_dense_24719 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_W_alt_24700, _W_in_dense_24703, _upd_alt_24716, _upd_in_dense_24719, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_629e61ced59b4985aca421cf5adff1fa(_upd_use_dense_24732, _W_alt_24700, _W_in_dense_24703, _upd_alt_24716, G, H, W, bc_update, d, nS0, paths, upd, _upd_in_dense_24719)
            _upd_use_dense_24732 = glam_release!(_upd_use_dense_24732, glam_args)
        end
        if _upd_in_dense_24719[]
            (_W_alt_24700, _W_in_dense_24703, _upd_alt_24716, _upd_in_dense_24719, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_d23f71e733ee4edda348f9dd9d3b9b9d(bc_update, _upd_alt_24716, paths, _W_alt_24700, _W_in_dense_24703, _upd_in_dense_24719, G, H, W, d, nS0, upd, finch_size(bc_update, 0), finch_size(bc_update, 1))
        else
            (_W_alt_24700, _W_in_dense_24703, _upd_alt_24716, _upd_in_dense_24719, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_dd1cdc6ff58e4e53a154aa0ddb23c39e(bc_update, upd, paths, _W_alt_24700, _W_in_dense_24703, _upd_alt_24716, _upd_in_dense_24719, G, H, W, d, nS0, finch_size(bc_update, 0), finch_size(bc_update, 1))
        end
        _d_24565 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        _condition_24568 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        glam_release!(d, glam_args)
        (_W_alt_24700, _W_in_dense_24703, _condition_24568, _upd_alt_24716, _upd_in_dense_24719, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_0f63d298618b4a558414421e2fbdef8b(d, _W_alt_24700, _W_in_dense_24703, _upd_alt_24716, _upd_in_dense_24719, G, H, W, bc_update, nS0, paths, upd, _d_24565, _condition_24568)
    end
    _condition_24568 = glam_release!(_condition_24568, glam_args)
    _W_alt_24700 = glam_release!(_W_alt_24700, glam_args)
    _upd_alt_24716 = glam_release!(_upd_alt_24716, glam_args)
    H = glam_release!(H, glam_args)
    W = glam_release!(W, glam_args)
    d = glam_release!(d, glam_args)
    paths = glam_release!(paths, glam_args)
    upd = glam_release!(upd, glam_args)
    if _W_in_dense_24703[]
        _W_in_dense_24703 = glam_release!(_W_in_dense_24703, glam_args)
    else
        _W_in_dense_24703 = glam_release!(_W_in_dense_24703, glam_args)
    end
    if _upd_in_dense_24719[]
        _upd_in_dense_24719 = glam_release!(_upd_in_dense_24719, glam_args)
    else
        _upd_in_dense_24719 = glam_release!(_upd_in_dense_24719, glam_args)
    end
    centrality = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(bc_update, 1), ))
    _centrality_24563 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(bc_update, 1), ))
    glam_release!(centrality, glam_args)
    (centrality, ) = kernel_4d150c0928f744a2b2175503eecc30d1(bc_update, nS0, centrality, _centrality_24563, finch_size(bc_update, 0), finch_size(bc_update, 1))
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
