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
# arguments: S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_nnz_count#20739 :: FiberTensorFType(ElementLevelFType(fv=0)), ##unvisited_nnz_count#20739_local#20940 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, #unvisited_nnz_count#20739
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
# arguments: #frontier#20708 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#20719 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_in_dense#20722 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #frontier#20708, #frontier_alt#20719, #frontier_in_dense#20722, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_474d349a96724b09ae148c2ba2934405(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v13[] := false
        return v0,v1,v13,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12
    end
end)

# block kernel 2
# arguments: #frontier#20708 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#20719 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_in_dense#20722 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#20735 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_dense#20738 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #frontier#20708, #frontier_alt#20719, #frontier_in_dense#20722, #unvisited_alt#20735, #unvisited_in_dense#20738, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_986edb21f7614c6fb2d42906e091c4fa(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v15[] := true
        return v0,v1,v2,v3,v15,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 3
# arguments: ##frontier#20708_alt#20783 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier#20708 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#20719 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_in_dense#20722 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#20735 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#20738 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#20708_in_dense#20786 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#20708_alt#20783, ##frontier#20708_in_dense#20786, #frontier#20708, #frontier_alt#20719, #frontier_in_dense#20722, #unvisited_alt#20735, #unvisited_in_dense#20738, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_e2e31631cdad403ab000ecea73c04360(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v17[] := false
        return v0,v17,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16
    end
end)

# block kernel 4
# arguments: d :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#20708_alt#20783 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#20795 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20810 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20825 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20840 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#20708 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#20719 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_in_dense#20722 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#20735 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#20738 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##frontier#20708_alt#20783, #G_stored#20795, #G_stored#20810, #G_stored#20825, #G_stored#20840, #frontier#20708, #frontier_alt#20719, #frontier_in_dense#20722, #unvisited_alt#20735, #unvisited_in_dense#20738, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_55840fad74354c0cadf57e964b4184ce(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v0[] += 1
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v0,v15,v16,v17,v18,v19
    end
end)

# block kernel 5
# arguments: paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#20719 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), ##frontier#20708_alt#20783 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#20795 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20810 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20825 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20840 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#20708 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#20735 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#20738 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #init_arg#20715 :: FiberTensorFType(ElementLevelFType(fv=0)), ##init_arg#20715_local#21242 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##frontier#20708_alt#20783, #G_stored#20795, #G_stored#20810, #G_stored#20825, #G_stored#20840, #frontier#20708, #frontier_alt#20719, #unvisited_alt#20735, #unvisited_in_dense#20738, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_8b66e5c205774f0cb2f9f77c943c9575(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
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
# arguments: #unvisited_stored#20743 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#20744 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#20741 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#20742 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#20708_alt#20783 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#20795 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20810 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20825 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20840 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#20708 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#20719 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#20735 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_est#20745 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_use_dense#20740 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#20708_alt#20783, #G_stored#20795, #G_stored#20810, #G_stored#20825, #G_stored#20840, #frontier#20708, #frontier_alt#20719, #unvisited_alt#20735, #unvisited_use_dense#20740, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_0dca15e019d246c1a9c385ef9670811a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
        v22[] := min((v0[] * v1[]),(v2[] * v3[]))
        v23[] := (v22[] > (0.04 * (v2[] * v3[])))
        return v4,v5,v6,v7,v8,v9,v10,v11,v23,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21
    end
end)

# block kernel 7
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#20719 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#20708_alt#20783 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#20795 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20810 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20825 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20840 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#20708 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#20735 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_nnz_count#20739 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_nnz_delta#21455 :: FiberTensorFType(ElementLevelFType(fv=0)), ##unvisited_nnz_delta#21455_local#21525 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##frontier#20708_alt#20783, #G_stored#20795, #G_stored#20810, #G_stored#20825, #G_stored#20840, #frontier#20708, #frontier_alt#20719, #unvisited_alt#20735, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, #unvisited_nnz_count#20739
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
    Finch.@finch_kernel function kernel_92cbb21f1ab8449c8e71d88d162e528c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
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
# arguments: #unvisited_stored#20746 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#20747 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#20748 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#20749 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#20708_alt#20783 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#20795 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20810 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20825 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20840 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#20708 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#20719 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#20735 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#20740 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_to_sparse#20750 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#20708_alt#20783, #G_stored#20795, #G_stored#20810, #G_stored#20825, #G_stored#20840, #frontier#20708, #frontier_alt#20719, #unvisited_alt#20735, #unvisited_to_sparse#20750, #unvisited_use_dense#20740, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_efd7acd728844af385aff95a4ff80f10(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
        v22[] := ((v0[] * v1[]) > (0.04 * (v2[] * v3[])))
        v23 .= false
        v23[] <<Finch.initwrite(false)>>= !(v22[])
        return v4,v5,v6,v7,v8,v9,v10,v11,v23,v22,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21
    end
end)

# block kernel 9
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#20708_alt#20783 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#20795 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20810 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20825 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20840 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#20708 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#20719 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#20740 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#20735 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#20708_alt#20783, #G_stored#20795, #G_stored#20810, #G_stored#20825, #G_stored#20840, #frontier#20708, #frontier_alt#20719, #unvisited_alt#20735, #unvisited_use_dense#20740, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_5028f45f238c4f0ca561da291f6cba23(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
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
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#20719 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#20708_alt#20783 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#20795 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20810 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20825 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20840 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#20708 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#20740 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#20735 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#20708_alt#20783, #G_stored#20795, #G_stored#20810, #G_stored#20825, #G_stored#20840, #frontier#20708, #frontier_alt#20719, #unvisited_alt#20735, #unvisited_use_dense#20740, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_41749f1ba30e40fcadcac08965f681f0(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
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
# arguments: ##unvisited_alt#20735_stored#20753 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##unvisited_alt#20735_stored#20754 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#20751 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#20752 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#20708_alt#20783 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#20795 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20810 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20825 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20840 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#20708 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#20719 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#20735 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_est#20755 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_use_dense#20740 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#20708_alt#20783, #G_stored#20795, #G_stored#20810, #G_stored#20825, #G_stored#20840, #frontier#20708, #frontier_alt#20719, #unvisited_alt#20735, #unvisited_use_dense#20740, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_0dca15e019d246c1a9c385ef9670811a

# block kernel 12
# arguments: #unvisited_alt#20735 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#20719 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#20708_alt#20783 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#20795 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20810 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20825 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20840 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#20708 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #unvisited_nnz_count#20739 :: FiberTensorFType(ElementLevelFType(fv=0)), ##unvisited_nnz_count#20739_local#21869 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##frontier#20708_alt#20783, #G_stored#20795, #G_stored#20810, #G_stored#20825, #G_stored#20840, #frontier#20708, #frontier_alt#20719, #unvisited_alt#20735, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, #unvisited_nnz_count#20739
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
    Finch.@finch_kernel function kernel_0b851449d2844ba09d42324b5d569aac(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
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
# arguments: #unvisited_stored#20756 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#20757 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#20758 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#20759 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#20708_alt#20783 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#20795 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20810 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20825 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20840 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#20708 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#20719 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#20735 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#20740 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_to_sparse#20760 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#20708_alt#20783, #G_stored#20795, #G_stored#20810, #G_stored#20825, #G_stored#20840, #frontier#20708, #frontier_alt#20719, #unvisited_alt#20735, #unvisited_to_sparse#20760, #unvisited_use_dense#20740, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_efd7acd728844af385aff95a4ff80f10

# block kernel 14
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#20708_alt#20783 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#20795 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20810 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20825 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20840 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#20708 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#20719 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#20740 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#20735 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#20708_alt#20783, #G_stored#20795, #G_stored#20810, #G_stored#20825, #G_stored#20840, #frontier#20708, #frontier_alt#20719, #unvisited_alt#20735, #unvisited_use_dense#20740, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_5028f45f238c4f0ca561da291f6cba23

# block kernel 15
# arguments: #unvisited_alt#20735 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#20719 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#20708_alt#20783 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#20795 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20810 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20825 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20840 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#20708 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#20740 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##frontier#20708_alt#20783, #G_stored#20795, #G_stored#20810, #G_stored#20825, #G_stored#20840, #frontier#20708, #frontier_alt#20719, #unvisited_alt#20735, #unvisited_use_dense#20740, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_cc915c3a4a464a97838ccbd5475bc9bf(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        for v44 = 1:v19
            for v45 = 1:v20
                v0[v45,v44] &= isequal(v1[v45,v44],0.0)
            end
        end
        return v2,v3,v4,v5,v6,v7,v1,v0,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18
    end
end)

# block kernel 16
# arguments: #unvisited_use_dense#20740 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#20708_alt#20783 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#20795 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20810 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20825 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20840 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#20708 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#20719 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#20735 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_dense#20738 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#20708_alt#20783, #G_stored#20795, #G_stored#20810, #G_stored#20825, #G_stored#20840, #frontier#20708, #frontier_alt#20719, #unvisited_alt#20735, #unvisited_in_dense#20738, #unvisited_use_dense#20740, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_a54434a64e2e4097af6c817bd2851aae(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v19 .= false
        v19[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v5,v6,v7,v8,v19,v0,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18
    end
end)

# block kernel 17
# arguments: ##frontier_alt#20719_size#20791 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_stored#20792 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#20719_size#20793 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_size#20794 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#20795 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#20796 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#20708_alt#20783_size#20789 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#20708_alt#20783_size#20790 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#20708_alt#20783 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#20810 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20825 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20840 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#20708 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#20719 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#20735 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#20738 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#20708_est#20797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#20708_use_dense#20788 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#20708_alt#20783, ##frontier#20708_use_dense#20788, #G_stored#20795, #G_stored#20810, #G_stored#20825, #G_stored#20840, #frontier#20708, #frontier_alt#20719, #unvisited_alt#20735, #unvisited_in_dense#20738, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_25e8b2e33c4f4add9b1e46f78942a442(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27)
        v26[] := min(((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)) * max(min(v4[],v5[]),1)),(v6[] * v7[]))
        v27[] := (v26[] > (0.04 * (v6[] * v7[])))
        return v8,v27,v4,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25
    end
end)

# block kernel 18
# arguments: #frontier_alt#20719 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_stored#20795 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20810 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20825 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20840 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#20708 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#20735 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#20738 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#20708_alt#20783 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ###frontier#20708_alt#20783_nnz_count#20787 :: FiberTensorFType(ElementLevelFType(fv=0)), ####frontier#20708_alt#20783_nnz_count#20787_local#22226 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##frontier#20708_alt#20783, #G_stored#20795, #G_stored#20810, #G_stored#20825, #G_stored#20840, #frontier#20708, #frontier_alt#20719, #unvisited_alt#20735, #unvisited_in_dense#20738, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ###frontier#20708_alt#20783_nnz_count#20787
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
    Finch.@finch_kernel function kernel_a6b65fe07294489abcd89020c2e3fbf8(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v24)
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
# arguments: ###frontier#20708_alt#20783_stored#20798 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#20708_alt#20783_stored#20799 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#20708_alt#20783_size#20800 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#20708_alt#20783_size#20801 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#20708_alt#20783 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#20795 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20810 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20825 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20840 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#20708 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#20719 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#20735 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#20738 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#20708_use_dense#20788 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#20708_to_sparse#20802 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#20708_alt#20783, ##frontier#20708_to_sparse#20802, ##frontier#20708_use_dense#20788, #G_stored#20795, #G_stored#20810, #G_stored#20825, #G_stored#20840, #frontier#20708, #frontier_alt#20719, #unvisited_alt#20735, #unvisited_in_dense#20738, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_0fb7d53446e84a8d8bf8415166f2245b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
        v23[] := ((v0[] * v1[]) > (0.04 * (v2[] * v3[])))
        v24 .= false
        v24[] <<Finch.initwrite(false)>>= !(v23[])
        return v4,v24,v23,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22
    end
end)

# block kernel 20
# arguments: ##frontier#20708_alt#20783 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#20708_use_dense#20788 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#20795 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20810 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20825 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20840 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#20719 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#20735 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#20738 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#20708 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##frontier#20708_alt#20783, ##frontier#20708_use_dense#20788, #G_stored#20795, #G_stored#20810, #G_stored#20825, #G_stored#20840, #frontier#20708, #frontier_alt#20719, #unvisited_alt#20735, #unvisited_in_dense#20738, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_1de095b0b75d405db081797eecd72741(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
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
# arguments: #frontier_alt#20719 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#20708_alt#20783 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#20708_use_dense#20788 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#20795 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20810 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20825 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20840 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_alt#20735 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#20738 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#20708 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##frontier#20708_alt#20783, ##frontier#20708_use_dense#20788, #G_stored#20795, #G_stored#20810, #G_stored#20825, #G_stored#20840, #frontier#20708, #frontier_alt#20719, #unvisited_alt#20735, #unvisited_in_dense#20738, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_3f883cef2d24421f9c5e672fd64d2162(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v23)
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
# arguments: ##frontier#20708_use_dense#20788 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#20708_alt#20783 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#20795 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20810 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20825 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20840 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#20708 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#20719 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#20735 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#20738 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#20708_in_dense#20786 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#20708_alt#20783, ##frontier#20708_in_dense#20786, #G_stored#20795, #G_stored#20810, #G_stored#20825, #G_stored#20840, #frontier#20708, #frontier_alt#20719, #unvisited_alt#20735, #unvisited_in_dense#20738, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_69fe5a86658342419728374b422fdc31(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v20 .= false
        v20[] <<Finch.initwrite(false)>>= v0[]
        return v1,v20,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19
    end
end)

# block kernel 23
# arguments: ##frontier_alt#20719_size#20806 :: FiberTensorFType(ElementLevelFType(fv=0)), ##unvisited_alt#20735_size#20807 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier_alt#20719_size#20808 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_size#20809 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#20810 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##unvisited_alt#20735_stored#20811 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#20708_alt#20783_size#20804 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#20708_alt#20783_size#20805 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#20708_alt#20783 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#20795 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20825 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20840 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#20708 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#20719 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#20735 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#20738 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#20708_est#20812 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#20708_use_dense#20803 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#20708_alt#20783, ##frontier#20708_use_dense#20803, #G_stored#20795, #G_stored#20810, #G_stored#20825, #G_stored#20840, #frontier#20708, #frontier_alt#20719, #unvisited_alt#20735, #unvisited_in_dense#20738, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_8be0284bcd9842469609a19e7d5cc71b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27)
        v26[] := min(((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)) * max(min(v4[],v5[]),1)),(v6[] * v7[]))
        v27[] := (v26[] > (0.04 * (v6[] * v7[])))
        return v8,v27,v9,v4,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25
    end
end)

# block kernel 24
# arguments: #frontier_alt#20719 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#20735 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #G_stored#20795 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20810 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20825 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20840 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#20708 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_dense#20738 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#20708_alt#20783 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ###frontier#20708_alt#20783_nnz_count#20787 :: FiberTensorFType(ElementLevelFType(fv=0)), ####frontier#20708_alt#20783_nnz_count#20787_local#22657 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##frontier#20708_alt#20783, #G_stored#20795, #G_stored#20810, #G_stored#20825, #G_stored#20840, #frontier#20708, #frontier_alt#20719, #unvisited_alt#20735, #unvisited_in_dense#20738, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ###frontier#20708_alt#20783_nnz_count#20787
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
    Finch.@finch_kernel function kernel_8c6831b7f8af4352a1c75c73e4bea22d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v24)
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
# arguments: ###frontier#20708_alt#20783_stored#20813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#20708_alt#20783_stored#20814 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#20708_alt#20783_size#20815 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#20708_alt#20783_size#20816 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#20708_alt#20783 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#20795 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20810 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20825 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20840 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#20708 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#20719 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#20735 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#20738 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#20708_use_dense#20803 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#20708_to_sparse#20817 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#20708_alt#20783, ##frontier#20708_to_sparse#20817, ##frontier#20708_use_dense#20803, #G_stored#20795, #G_stored#20810, #G_stored#20825, #G_stored#20840, #frontier#20708, #frontier_alt#20719, #unvisited_alt#20735, #unvisited_in_dense#20738, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_0fb7d53446e84a8d8bf8415166f2245b

# block kernel 26
# arguments: ##frontier#20708_alt#20783 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#20708_use_dense#20803 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#20795 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20810 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20825 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20840 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#20719 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#20735 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#20738 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#20708 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##frontier#20708_alt#20783, ##frontier#20708_use_dense#20803, #G_stored#20795, #G_stored#20810, #G_stored#20825, #G_stored#20840, #frontier#20708, #frontier_alt#20719, #unvisited_alt#20735, #unvisited_in_dense#20738, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_1de095b0b75d405db081797eecd72741

# block kernel 27
# arguments: #frontier_alt#20719 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#20735 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#20708_alt#20783 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#20708_use_dense#20803 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#20795 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20810 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20825 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20840 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_in_dense#20738 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#20708 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##frontier#20708_alt#20783, ##frontier#20708_use_dense#20803, #G_stored#20795, #G_stored#20810, #G_stored#20825, #G_stored#20840, #frontier#20708, #frontier_alt#20719, #unvisited_alt#20735, #unvisited_in_dense#20738, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_2c0762cf3b384cabbc1ca11ebf253ec2(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v23)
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
# arguments: ##frontier#20708_use_dense#20803 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#20708_alt#20783 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#20795 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20810 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20825 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20840 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#20708 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#20719 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#20735 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#20738 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#20708_in_dense#20786 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#20708_alt#20783, ##frontier#20708_in_dense#20786, #G_stored#20795, #G_stored#20810, #G_stored#20825, #G_stored#20840, #frontier#20708, #frontier_alt#20719, #unvisited_alt#20735, #unvisited_in_dense#20738, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_69fe5a86658342419728374b422fdc31

# block kernel 29
# arguments: paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), ##frontier#20708_alt#20783 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#20795 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20810 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20825 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20840 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#20708 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#20719 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#20735 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#20738 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #init_arg#20715 :: FiberTensorFType(ElementLevelFType(fv=0)), ##init_arg#20715_local#21314 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##frontier#20708_alt#20783, #G_stored#20795, #G_stored#20810, #G_stored#20825, #G_stored#20840, #frontier#20708, #frontier_alt#20719, #unvisited_alt#20735, #unvisited_in_dense#20738, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_2e3089e6d5db4b37a5176e222948c4c0(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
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
# arguments: #unvisited_stored#20764 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#20765 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#20762 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#20763 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#20708_alt#20783 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#20795 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20810 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20825 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20840 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#20708 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#20719 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#20735 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_est#20766 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_use_dense#20761 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#20708_alt#20783, #G_stored#20795, #G_stored#20810, #G_stored#20825, #G_stored#20840, #frontier#20708, #frontier_alt#20719, #unvisited_alt#20735, #unvisited_use_dense#20761, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_0dca15e019d246c1a9c385ef9670811a

# block kernel 31
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#20708_alt#20783 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#20795 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20810 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20825 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20840 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#20708 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#20719 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#20735 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_nnz_count#20739 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_nnz_delta#23075 :: FiberTensorFType(ElementLevelFType(fv=0)), ##unvisited_nnz_delta#23075_local#23145 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##frontier#20708_alt#20783, #G_stored#20795, #G_stored#20810, #G_stored#20825, #G_stored#20840, #frontier#20708, #frontier_alt#20719, #unvisited_alt#20735, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, #unvisited_nnz_count#20739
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
    Finch.@finch_kernel function kernel_f257e1ca3d68402f9fb50c57c68d6304(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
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
# arguments: #unvisited_stored#20767 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#20768 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#20769 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#20770 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#20708_alt#20783 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#20795 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20810 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20825 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20840 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#20708 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#20719 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#20735 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#20761 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_to_sparse#20771 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#20708_alt#20783, #G_stored#20795, #G_stored#20810, #G_stored#20825, #G_stored#20840, #frontier#20708, #frontier_alt#20719, #unvisited_alt#20735, #unvisited_to_sparse#20771, #unvisited_use_dense#20761, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_efd7acd728844af385aff95a4ff80f10

# block kernel 33
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#20708_alt#20783 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#20795 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20810 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20825 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20840 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#20708 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#20719 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#20761 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#20735 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#20708_alt#20783, #G_stored#20795, #G_stored#20810, #G_stored#20825, #G_stored#20840, #frontier#20708, #frontier_alt#20719, #unvisited_alt#20735, #unvisited_use_dense#20761, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_5028f45f238c4f0ca561da291f6cba23

# block kernel 34
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#20708_alt#20783 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#20795 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20810 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20825 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20840 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#20708 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#20719 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#20761 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#20735 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#20708_alt#20783, #G_stored#20795, #G_stored#20810, #G_stored#20825, #G_stored#20840, #frontier#20708, #frontier_alt#20719, #unvisited_alt#20735, #unvisited_use_dense#20761, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_8a2009320db840d9b6d996f1159e4b23(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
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
# arguments: ##unvisited_alt#20735_stored#20774 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##unvisited_alt#20735_stored#20775 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#20772 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#20773 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#20708_alt#20783 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#20795 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20810 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20825 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20840 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#20708 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#20719 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#20735 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_est#20776 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_use_dense#20761 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#20708_alt#20783, #G_stored#20795, #G_stored#20810, #G_stored#20825, #G_stored#20840, #frontier#20708, #frontier_alt#20719, #unvisited_alt#20735, #unvisited_use_dense#20761, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_0dca15e019d246c1a9c385ef9670811a

# block kernel 36
# arguments: #unvisited_alt#20735 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#20708_alt#20783 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#20795 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20810 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20825 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20840 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#20708 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#20719 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #unvisited_nnz_count#20739 :: FiberTensorFType(ElementLevelFType(fv=0)), ##unvisited_nnz_count#20739_local#23489 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##frontier#20708_alt#20783, #G_stored#20795, #G_stored#20810, #G_stored#20825, #G_stored#20840, #frontier#20708, #frontier_alt#20719, #unvisited_alt#20735, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, #unvisited_nnz_count#20739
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
    Finch.@finch_kernel function kernel_d521925360ab4cdca2049ffa4f39a4bb(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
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
# arguments: #unvisited_stored#20777 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#20778 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#20779 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#20780 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#20708_alt#20783 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#20795 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20810 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20825 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20840 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#20708 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#20719 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#20735 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#20761 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_to_sparse#20781 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#20708_alt#20783, #G_stored#20795, #G_stored#20810, #G_stored#20825, #G_stored#20840, #frontier#20708, #frontier_alt#20719, #unvisited_alt#20735, #unvisited_to_sparse#20781, #unvisited_use_dense#20761, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_efd7acd728844af385aff95a4ff80f10

# block kernel 38
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#20708_alt#20783 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#20795 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20810 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20825 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20840 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#20708 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#20719 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#20761 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#20735 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#20708_alt#20783, #G_stored#20795, #G_stored#20810, #G_stored#20825, #G_stored#20840, #frontier#20708, #frontier_alt#20719, #unvisited_alt#20735, #unvisited_use_dense#20761, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_5028f45f238c4f0ca561da291f6cba23

# block kernel 39
# arguments: #unvisited_alt#20735 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#20708_alt#20783 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#20795 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20810 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20825 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20840 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#20708 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#20719 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#20761 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##frontier#20708_alt#20783, #G_stored#20795, #G_stored#20810, #G_stored#20825, #G_stored#20840, #frontier#20708, #frontier_alt#20719, #unvisited_alt#20735, #unvisited_use_dense#20761, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_97aff51fecae4497a4d591bad0f704b0(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        for v44 = 1:v19
            for v45 = 1:v20
                v0[v45,v44] &= isequal(v1[v45,v44],0.0)
            end
        end
        return v2,v3,v4,v5,v6,v7,v8,v0,v9,v10,v11,v12,v13,v14,v1,v15,v16,v17,v18
    end
end)

# block kernel 40
# arguments: #unvisited_use_dense#20761 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#20708_alt#20783 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#20795 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20810 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20825 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20840 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#20708 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#20719 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#20735 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_dense#20738 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#20708_alt#20783, #G_stored#20795, #G_stored#20810, #G_stored#20825, #G_stored#20840, #frontier#20708, #frontier_alt#20719, #unvisited_alt#20735, #unvisited_in_dense#20738, #unvisited_use_dense#20761, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_a54434a64e2e4097af6c817bd2851aae

# block kernel 41
# arguments: #frontier_stored#20821 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#20822 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_stored#20823 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_size#20824 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#20825 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#20826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#20708_alt#20783_size#20819 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#20708_alt#20783_size#20820 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#20708_alt#20783 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#20795 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20810 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20840 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#20708 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#20719 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#20735 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#20738 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#20708_est#20827 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#20708_use_dense#20818 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#20708_alt#20783, ##frontier#20708_use_dense#20818, #G_stored#20795, #G_stored#20810, #G_stored#20825, #G_stored#20840, #frontier#20708, #frontier_alt#20719, #unvisited_alt#20735, #unvisited_in_dense#20738, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_f99ba2eeb77f4e989f6b8175d839bb79(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27)
        v26[] := min(((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)) * max(min(v4[],v5[]),1)),(v6[] * v7[]))
        v27[] := (v26[] > (0.04 * (v6[] * v7[])))
        return v8,v27,v9,v10,v4,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25
    end
end)

# block kernel 42
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_stored#20795 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20810 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20825 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20840 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#20708 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#20719 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#20735 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#20738 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#20708_alt#20783 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ###frontier#20708_alt#20783_nnz_count#20787 :: FiberTensorFType(ElementLevelFType(fv=0)), ####frontier#20708_alt#20783_nnz_count#20787_local#23846 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##frontier#20708_alt#20783, #G_stored#20795, #G_stored#20810, #G_stored#20825, #G_stored#20840, #frontier#20708, #frontier_alt#20719, #unvisited_alt#20735, #unvisited_in_dense#20738, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ###frontier#20708_alt#20783_nnz_count#20787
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
    Finch.@finch_kernel function kernel_62ef7ed6f16e44a2a2cb1b89364314ee(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v24)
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
# arguments: ###frontier#20708_alt#20783_stored#20828 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#20708_alt#20783_stored#20829 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#20708_alt#20783_size#20830 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#20708_alt#20783_size#20831 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#20708_alt#20783 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#20795 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20810 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20825 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20840 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#20708 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#20719 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#20735 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#20738 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#20708_use_dense#20818 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#20708_to_sparse#20832 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#20708_alt#20783, ##frontier#20708_to_sparse#20832, ##frontier#20708_use_dense#20818, #G_stored#20795, #G_stored#20810, #G_stored#20825, #G_stored#20840, #frontier#20708, #frontier_alt#20719, #unvisited_alt#20735, #unvisited_in_dense#20738, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_0fb7d53446e84a8d8bf8415166f2245b

# block kernel 44
# arguments: ##frontier#20708_alt#20783 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#20708_use_dense#20818 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#20795 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20810 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20825 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20840 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#20719 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#20735 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#20738 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#20708 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##frontier#20708_alt#20783, ##frontier#20708_use_dense#20818, #G_stored#20795, #G_stored#20810, #G_stored#20825, #G_stored#20840, #frontier#20708, #frontier_alt#20719, #unvisited_alt#20735, #unvisited_in_dense#20738, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_1de095b0b75d405db081797eecd72741

# block kernel 45
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#20708_alt#20783 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#20708_use_dense#20818 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#20795 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20810 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20825 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20840 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#20719 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#20735 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#20738 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#20708 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##frontier#20708_alt#20783, ##frontier#20708_use_dense#20818, #G_stored#20795, #G_stored#20810, #G_stored#20825, #G_stored#20840, #frontier#20708, #frontier_alt#20719, #unvisited_alt#20735, #unvisited_in_dense#20738, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_8703abf298e1441abf6184c3d03ba7c0(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v23)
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
# arguments: ##frontier#20708_use_dense#20818 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#20708_alt#20783 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#20795 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20810 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20825 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20840 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#20708 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#20719 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#20735 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#20738 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#20708_in_dense#20786 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#20708_alt#20783, ##frontier#20708_in_dense#20786, #G_stored#20795, #G_stored#20810, #G_stored#20825, #G_stored#20840, #frontier#20708, #frontier_alt#20719, #unvisited_alt#20735, #unvisited_in_dense#20738, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_69fe5a86658342419728374b422fdc31

# block kernel 47
# arguments: #frontier_stored#20836 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##unvisited_alt#20735_size#20837 :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_stored#20838 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_size#20839 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#20840 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##unvisited_alt#20735_stored#20841 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#20708_alt#20783_size#20834 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#20708_alt#20783_size#20835 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#20708_alt#20783 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#20795 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20810 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20825 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#20708 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#20719 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#20735 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#20738 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#20708_est#20842 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#20708_use_dense#20833 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#20708_alt#20783, ##frontier#20708_use_dense#20833, #G_stored#20795, #G_stored#20810, #G_stored#20825, #G_stored#20840, #frontier#20708, #frontier_alt#20719, #unvisited_alt#20735, #unvisited_in_dense#20738, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_e1e1a063f8e94ead8ae2d16e6e5e60b5(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27)
        v26[] := min(((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)) * max(min(v4[],v5[]),1)),(v6[] * v7[]))
        v27[] := (v26[] > (0.04 * (v6[] * v7[])))
        return v8,v27,v9,v10,v11,v4,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25
    end
end)

# block kernel 48
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#20735 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #G_stored#20795 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20810 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20825 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20840 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#20708 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#20719 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_dense#20738 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#20708_alt#20783 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ###frontier#20708_alt#20783_nnz_count#20787 :: FiberTensorFType(ElementLevelFType(fv=0)), ####frontier#20708_alt#20783_nnz_count#20787_local#24277 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##frontier#20708_alt#20783, #G_stored#20795, #G_stored#20810, #G_stored#20825, #G_stored#20840, #frontier#20708, #frontier_alt#20719, #unvisited_alt#20735, #unvisited_in_dense#20738, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ###frontier#20708_alt#20783_nnz_count#20787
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
    Finch.@finch_kernel function kernel_7ef9ca2f52d6490488b5e1da7bef0dc7(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v24)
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
# arguments: ###frontier#20708_alt#20783_stored#20843 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#20708_alt#20783_stored#20844 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#20708_alt#20783_size#20845 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#20708_alt#20783_size#20846 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#20708_alt#20783 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#20795 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20810 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20825 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20840 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#20708 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#20719 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#20735 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#20738 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#20708_use_dense#20833 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#20708_to_sparse#20847 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#20708_alt#20783, ##frontier#20708_to_sparse#20847, ##frontier#20708_use_dense#20833, #G_stored#20795, #G_stored#20810, #G_stored#20825, #G_stored#20840, #frontier#20708, #frontier_alt#20719, #unvisited_alt#20735, #unvisited_in_dense#20738, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_0fb7d53446e84a8d8bf8415166f2245b

# block kernel 50
# arguments: ##frontier#20708_alt#20783 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#20708_use_dense#20833 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#20795 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20810 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20825 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20840 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#20719 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#20735 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#20738 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#20708 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##frontier#20708_alt#20783, ##frontier#20708_use_dense#20833, #G_stored#20795, #G_stored#20810, #G_stored#20825, #G_stored#20840, #frontier#20708, #frontier_alt#20719, #unvisited_alt#20735, #unvisited_in_dense#20738, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_1de095b0b75d405db081797eecd72741

# block kernel 51
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#20735 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#20708_alt#20783 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#20708_use_dense#20833 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#20795 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20810 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20825 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20840 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#20719 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_dense#20738 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#20708 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##frontier#20708_alt#20783, ##frontier#20708_use_dense#20833, #G_stored#20795, #G_stored#20810, #G_stored#20825, #G_stored#20840, #frontier#20708, #frontier_alt#20719, #unvisited_alt#20735, #unvisited_in_dense#20738, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_7dde75208f734f4e99c514bb10046072(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v23)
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
# arguments: ##frontier#20708_use_dense#20833 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#20708_alt#20783 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#20795 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20810 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20825 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20840 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#20708 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#20719 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#20735 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#20738 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#20708_in_dense#20786 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#20708_alt#20783, ##frontier#20708_in_dense#20786, #G_stored#20795, #G_stored#20810, #G_stored#20825, #G_stored#20840, #frontier#20708, #frontier_alt#20719, #unvisited_alt#20735, #unvisited_in_dense#20738, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_69fe5a86658342419728374b422fdc31

# block kernel 53
# arguments: ##frontier#20708_stored#20727 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#20708_stored#20728 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#20719_size#20725 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier_alt#20719_size#20726 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#20708_alt#20783 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#20708_in_dense#20786 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#20795 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20810 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20825 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20840 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#20708 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#20719 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#20735 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#20738 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_est#20729 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_use_dense#20724 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#20708_alt#20783, ##frontier#20708_in_dense#20786, #G_stored#20795, #G_stored#20810, #G_stored#20825, #G_stored#20840, #frontier#20708, #frontier_alt#20719, #frontier_use_dense#20724, #unvisited_alt#20735, #unvisited_in_dense#20738, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_02bc1937da79451da65cd9f4caf024a6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25)
        v24[] := min((max(v0[],1) * max(v1[],1)),(v2[] * v3[]))
        v25[] := (v24[] > (0.04 * (v2[] * v3[])))
        return v4,v5,v6,v7,v8,v9,v10,v11,v25,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23
    end
end)

# block kernel 54
# arguments: ##frontier#20708_alt#20783 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#20708_in_dense#20786 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#20795 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20810 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20825 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20840 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#20708 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#20735 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#20738 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#20719 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier_alt#20719_nnz_count#20723 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier_alt#20719_nnz_count#20723_local#24772 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##frontier#20708_alt#20783, ##frontier#20708_in_dense#20786, #G_stored#20795, #G_stored#20810, #G_stored#20825, #G_stored#20840, #frontier#20708, #frontier_alt#20719, #unvisited_alt#20735, #unvisited_in_dense#20738, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ##frontier_alt#20719_nnz_count#20723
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
    Finch.@finch_kernel function kernel_8252189844ff4181a72c636b1c9c5d54(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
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
# arguments: ##frontier_alt#20719_stored#20730 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#20719_stored#20731 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#20719_size#20732 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier_alt#20719_size#20733 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#20708_alt#20783 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#20708_in_dense#20786 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#20795 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20810 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20825 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20840 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#20708 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#20719 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#20735 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#20738 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_use_dense#20724 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_to_sparse#20734 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#20708_alt#20783, ##frontier#20708_in_dense#20786, #G_stored#20795, #G_stored#20810, #G_stored#20825, #G_stored#20840, #frontier#20708, #frontier_alt#20719, #frontier_to_sparse#20734, #frontier_use_dense#20724, #unvisited_alt#20735, #unvisited_in_dense#20738, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_44f60d3339554003aef7874be804da4c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25)
        v24[] := ((v0[] * v1[]) > (0.04 * (v2[] * v3[])))
        v25 .= false
        v25[] <<Finch.initwrite(false)>>= !(v24[])
        return v4,v5,v6,v7,v8,v9,v10,v11,v25,v24,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23
    end
end)

# block kernel 56
# arguments: ##frontier#20708_alt#20783 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#20708_in_dense#20786 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#20795 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20810 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20825 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20840 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#20708 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#20719 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_use_dense#20724 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#20735 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#20738 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##frontier#20708_alt#20783, ##frontier#20708_in_dense#20786, #G_stored#20795, #G_stored#20810, #G_stored#20825, #G_stored#20840, #frontier#20708, #frontier_alt#20719, #frontier_use_dense#20724, #unvisited_alt#20735, #unvisited_in_dense#20738, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_77371483a69b4cd49d1fe81dac9f930b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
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
# arguments: ##frontier#20708_alt#20783 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#20708_in_dense#20786 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#20795 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20810 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20825 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20840 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#20708 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#20719 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_use_dense#20724 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#20735 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#20738 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##frontier#20708_alt#20783, ##frontier#20708_in_dense#20786, #G_stored#20795, #G_stored#20810, #G_stored#20825, #G_stored#20840, #frontier#20708, #frontier_alt#20719, #frontier_use_dense#20724, #unvisited_alt#20735, #unvisited_in_dense#20738, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_77371483a69b4cd49d1fe81dac9f930b

# block kernel 58
# arguments: ##frontier#20708_stored#20727 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#20708_stored#20728 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#20719_size#20725 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier_alt#20719_size#20726 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#20708_alt#20783 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#20708_in_dense#20786 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#20795 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20810 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20825 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20840 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#20708 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#20719 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#20735 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#20738 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_est#20729 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_use_dense#20724 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#20708_alt#20783, ##frontier#20708_in_dense#20786, #G_stored#20795, #G_stored#20810, #G_stored#20825, #G_stored#20840, #frontier#20708, #frontier_alt#20719, #frontier_use_dense#20724, #unvisited_alt#20735, #unvisited_in_dense#20738, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_02bc1937da79451da65cd9f4caf024a6

# block kernel 59
# arguments: #frontier#20708 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#20708_alt#20783 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#20708_in_dense#20786 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#20795 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20810 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20825 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20840 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_alt#20735 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#20738 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#20719 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier_alt#20719_nnz_count#20723 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier_alt#20719_nnz_count#20723_local#25136 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##frontier#20708_alt#20783, ##frontier#20708_in_dense#20786, #G_stored#20795, #G_stored#20810, #G_stored#20825, #G_stored#20840, #frontier#20708, #frontier_alt#20719, #unvisited_alt#20735, #unvisited_in_dense#20738, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ##frontier_alt#20719_nnz_count#20723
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
    Finch.@finch_kernel function kernel_3ccbd243489a49b4b619d6cd15f4df76(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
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
# arguments: ##frontier_alt#20719_stored#20730 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#20719_stored#20731 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#20719_size#20732 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier_alt#20719_size#20733 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#20708_alt#20783 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#20708_in_dense#20786 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#20795 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20810 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20825 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20840 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#20708 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#20719 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#20735 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#20738 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_use_dense#20724 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_to_sparse#20734 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#20708_alt#20783, ##frontier#20708_in_dense#20786, #G_stored#20795, #G_stored#20810, #G_stored#20825, #G_stored#20840, #frontier#20708, #frontier_alt#20719, #frontier_to_sparse#20734, #frontier_use_dense#20724, #unvisited_alt#20735, #unvisited_in_dense#20738, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_44f60d3339554003aef7874be804da4c

# block kernel 61
# arguments: #frontier_alt#20719 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#20708_alt#20783 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#20708_in_dense#20786 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#20795 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20810 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20825 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20840 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#20708 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_use_dense#20724 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#20735 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#20738 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##frontier#20708_alt#20783, ##frontier#20708_in_dense#20786, #G_stored#20795, #G_stored#20810, #G_stored#20825, #G_stored#20840, #frontier#20708, #frontier_alt#20719, #frontier_use_dense#20724, #unvisited_alt#20735, #unvisited_in_dense#20738, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_74c5ccc2dd2a4f618a08f3a8a59d8365(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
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
# arguments: #frontier#20708 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#20708_alt#20783 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#20708_in_dense#20786 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#20795 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20810 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20825 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20840 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#20719 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_use_dense#20724 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#20735 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#20738 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##frontier#20708_alt#20783, ##frontier#20708_in_dense#20786, #G_stored#20795, #G_stored#20810, #G_stored#20825, #G_stored#20840, #frontier#20708, #frontier_alt#20719, #frontier_use_dense#20724, #unvisited_alt#20735, #unvisited_in_dense#20738, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_e573ab1f9aba4833b6bc689ef9d5b06e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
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
# arguments: #frontier_use_dense#20724 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#20708_alt#20783 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#20708_in_dense#20786 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#20795 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20810 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20825 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20840 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#20708 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#20719 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#20735 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#20738 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_in_dense#20722 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#20708_alt#20783, ##frontier#20708_in_dense#20786, #G_stored#20795, #G_stored#20810, #G_stored#20825, #G_stored#20840, #frontier#20708, #frontier_alt#20719, #frontier_in_dense#20722, #frontier_use_dense#20724, #unvisited_alt#20735, #unvisited_in_dense#20738, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_991d8a03de96468f9b4949c9403d9a77(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        v21 .= false
        v21[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v5,v6,v7,v8,v21,v0,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20
    end
end)

# block kernel 64
# arguments: #frontier_alt#20719 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#20708_alt#20783 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#20708_in_dense#20786 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#20795 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20810 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20825 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20840 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#20708 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_in_dense#20722 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#20735 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#20738 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), #nonempty_local#25425 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool)
# produces: ##frontier#20708_alt#20783, ##frontier#20708_in_dense#20786, #G_stored#20795, #G_stored#20810, #G_stored#20825, #G_stored#20840, #frontier#20708, #frontier_alt#20719, #frontier_in_dense#20722, #unvisited_alt#20735, #unvisited_in_dense#20738, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_8dfe62b515664548bfb9bacb82ebcb12(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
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
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#20708_alt#20783 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#20708_in_dense#20786 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#20795 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20810 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20825 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20840 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#20708 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#20719 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_in_dense#20722 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#20735 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#20738 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), #nonempty_local#25499 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool)
# produces: ##frontier#20708_alt#20783, ##frontier#20708_in_dense#20786, #G_stored#20795, #G_stored#20810, #G_stored#20825, #G_stored#20840, #frontier#20708, #frontier_alt#20719, #frontier_in_dense#20722, #unvisited_alt#20735, #unvisited_in_dense#20738, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_0e3dcfd7ef704681bb7db7faf793618b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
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
# arguments: #unvisited_in_dense#20738 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#20708_in_dense#20786 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_alt#20782 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#20708_in_dense#20786, #unvisited_in_alt#20782, G, H, W, bc_update, d, nS0, paths, upd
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

# block kernel 67
# arguments: bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #condition#20716 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #condition#20716, G, H, W, bc_update, d, nS0, paths, upd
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

# block kernel 68
# arguments: #W_alt#20848 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #condition#20716 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#20851 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #W_alt#20848, #W_in_dense#20851, #condition#20716, G, H, W, bc_update, d, nS0, paths, upd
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

# block kernel 69
# arguments: #W_alt#20848 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#20851 :: FiberTensorFType(ElementLevelFType(fv=False)), #condition#20716 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#20864 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_in_dense#20867 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #W_alt#20848, #W_in_dense#20851, #condition#20716, #upd_alt#20864, #upd_in_dense#20867, G, H, W, bc_update, d, nS0, paths, upd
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

# block kernel 70
# arguments: d :: FiberTensorFType(ElementLevelFType(fv=0)), #H_slice#20702 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), #H_size#20703 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#20704 :: FiberTensorFType(ElementLevelFType(fv=0)), #W_alt#20848 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_alt#20864 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #init_arg#20717 :: FiberTensorFType(ElementLevelFType(fv=0)), ##init_arg#20717_local#25699 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: #H_size#20703, #H_size#20704, #H_slice#20702, #W_alt#20848, #upd_alt#20864, G, H, W, bc_update, d, nS0, paths, upd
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

# block kernel 71
# arguments: ##H_slice#20702_stored#20856 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##H_slice#20702_stored#20857 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##W_alt#20848_size#20854 :: FiberTensorFType(ElementLevelFType(fv=0)), ##W_alt#20848_size#20855 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#20703 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#20704 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_slice#20702 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #W_alt#20848 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_alt#20864 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #W_est#20858 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #W_use_dense#20853 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #H_size#20703, #H_size#20704, #H_slice#20702, #W_alt#20848, #W_use_dense#20853, #upd_alt#20864, G, H, W, bc_update, d, nS0, paths, upd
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

# block kernel 72
# arguments: #H_slice#20702 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #H_size#20703 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#20704 :: FiberTensorFType(ElementLevelFType(fv=0)), #upd_alt#20864 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #W_alt#20848 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##W_alt#20848_nnz_count#20852 :: FiberTensorFType(ElementLevelFType(fv=0)), ###W_alt#20848_nnz_count#20852_local#25808 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: #H_size#20703, #H_size#20704, #W_alt#20848, #upd_alt#20864, G, H, W, bc_update, d, nS0, paths, upd, ##W_alt#20848_nnz_count#20852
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

# block kernel 73
# arguments: ##W_alt#20848_stored#20859 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##W_alt#20848_stored#20860 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##W_alt#20848_size#20861 :: FiberTensorFType(ElementLevelFType(fv=0)), ##W_alt#20848_size#20862 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#20703 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#20704 :: FiberTensorFType(ElementLevelFType(fv=0)), #W_alt#20848 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_alt#20864 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #W_use_dense#20853 :: FiberTensorFType(ElementLevelFType(fv=False)), #W_to_sparse#20863 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #H_size#20703, #H_size#20704, #W_alt#20848, #W_to_sparse#20863, #W_use_dense#20853, #upd_alt#20864, G, H, W, bc_update, d, nS0, paths, upd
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

# block kernel 74
# arguments: #W_alt#20848 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #H_size#20703 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#20704 :: FiberTensorFType(ElementLevelFType(fv=0)), #W_use_dense#20853 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#20864 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: #H_size#20703, #H_size#20704, #W_alt#20848, #W_use_dense#20853, #upd_alt#20864, G, H, W, bc_update, d, nS0, paths, upd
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

# block kernel 75
# arguments: #H_slice#20702 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #H_size#20703 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#20704 :: FiberTensorFType(ElementLevelFType(fv=0)), #W_alt#20848 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_use_dense#20853 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#20864 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: #H_size#20703, #H_size#20704, #W_alt#20848, #W_use_dense#20853, #upd_alt#20864, G, H, W, bc_update, d, nS0, paths, upd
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

# block kernel 76
# arguments: #W_use_dense#20853 :: FiberTensorFType(ElementLevelFType(fv=False)), #H_size#20703 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#20704 :: FiberTensorFType(ElementLevelFType(fv=0)), #W_alt#20848 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_alt#20864 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#20851 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #H_size#20703, #H_size#20704, #W_alt#20848, #W_in_dense#20851, #W_use_dense#20853, #upd_alt#20864, G, H, W, bc_update, d, nS0, paths, upd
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

# block kernel 77
# arguments: d :: FiberTensorFType(ElementLevelFType(fv=0)), #H_slice#20705 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), #W_alt#20848 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#20851 :: FiberTensorFType(ElementLevelFType(fv=False)), #W_use_dense#20853 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#20864 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #init_arg#20718 :: FiberTensorFType(ElementLevelFType(fv=0)), ##init_arg#20718_local#26052 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: #H_slice#20705, #W_alt#20848, #W_in_dense#20851, #W_use_dense#20853, #upd_alt#20864, G, H, W, bc_update, d, nS0, paths, upd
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

# block kernel 78
# arguments: ##H_slice#20705_stored#20872 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##H_slice#20705_stored#20873 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##upd_alt#20864_size#20870 :: FiberTensorFType(ElementLevelFType(fv=0)), ##upd_alt#20864_size#20871 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_slice#20705 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #W_alt#20848 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#20851 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#20864 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_est#20874 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #upd_use_dense#20869 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #H_slice#20705, #W_alt#20848, #W_in_dense#20851, #upd_alt#20864, #upd_use_dense#20869, G, H, W, bc_update, d, nS0, paths, upd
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

# block kernel 79
# arguments: #H_slice#20705 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #W_alt#20848 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#20851 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_alt#20864 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##upd_alt#20864_nnz_count#20868 :: FiberTensorFType(ElementLevelFType(fv=0)), ###upd_alt#20864_nnz_count#20868_local#26160 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: #W_alt#20848, #W_in_dense#20851, #upd_alt#20864, G, H, W, bc_update, d, nS0, paths, upd, ##upd_alt#20864_nnz_count#20868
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

# block kernel 80
# arguments: ##upd_alt#20864_stored#20875 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##upd_alt#20864_stored#20876 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##upd_alt#20864_size#20877 :: FiberTensorFType(ElementLevelFType(fv=0)), ##upd_alt#20864_size#20878 :: FiberTensorFType(ElementLevelFType(fv=0)), #W_alt#20848 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#20851 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#20864 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_use_dense#20869 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_to_sparse#20879 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #W_alt#20848, #W_in_dense#20851, #upd_alt#20864, #upd_to_sparse#20879, #upd_use_dense#20869, G, H, W, bc_update, d, nS0, paths, upd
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

# block kernel 81
# arguments: #upd_alt#20864 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_alt#20848 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#20851 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_use_dense#20869 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: #W_alt#20848, #W_in_dense#20851, #upd_alt#20864, #upd_use_dense#20869, G, H, W, bc_update, d, nS0, paths, upd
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

# block kernel 82
# arguments: #H_slice#20705 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #W_alt#20848 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#20851 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#20864 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_use_dense#20869 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: #W_alt#20848, #W_in_dense#20851, #upd_alt#20864, #upd_use_dense#20869, G, H, W, bc_update, d, nS0, paths, upd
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

# block kernel 83
# arguments: #upd_use_dense#20869 :: FiberTensorFType(ElementLevelFType(fv=False)), #W_alt#20848 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#20851 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#20864 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_in_dense#20867 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #W_alt#20848, #W_in_dense#20851, #upd_alt#20864, #upd_in_dense#20867, G, H, W, bc_update, d, nS0, paths, upd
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

# block kernel 84
# arguments: ##H_slice#20705_stored#20883 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##H_slice#20705_stored#20884 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##upd_alt#20864_size#20881 :: FiberTensorFType(ElementLevelFType(fv=0)), ##upd_alt#20864_size#20882 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_slice#20705 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #W_alt#20848 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#20851 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#20864 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_est#20885 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #upd_use_dense#20880 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #H_slice#20705, #W_alt#20848, #W_in_dense#20851, #upd_alt#20864, #upd_use_dense#20880, G, H, W, bc_update, d, nS0, paths, upd
# reuses kernel_fb85961553d142eba7215427bc9539e8

# block kernel 85
# arguments: #H_slice#20705 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #W_alt#20848 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#20851 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_alt#20864 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##upd_alt#20864_nnz_count#20868 :: FiberTensorFType(ElementLevelFType(fv=0)), ###upd_alt#20864_nnz_count#20868_local#26453 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: #W_alt#20848, #W_in_dense#20851, #upd_alt#20864, G, H, W, bc_update, d, nS0, paths, upd, ##upd_alt#20864_nnz_count#20868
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

# block kernel 86
# arguments: ##upd_alt#20864_stored#20886 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##upd_alt#20864_stored#20887 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##upd_alt#20864_size#20888 :: FiberTensorFType(ElementLevelFType(fv=0)), ##upd_alt#20864_size#20889 :: FiberTensorFType(ElementLevelFType(fv=0)), #W_alt#20848 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#20851 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#20864 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_use_dense#20880 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_to_sparse#20890 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #W_alt#20848, #W_in_dense#20851, #upd_alt#20864, #upd_to_sparse#20890, #upd_use_dense#20880, G, H, W, bc_update, d, nS0, paths, upd
# reuses kernel_acdc70d584e24667becdc796e57b69ba

# block kernel 87
# arguments: #upd_alt#20864 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_alt#20848 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#20851 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_use_dense#20880 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: #W_alt#20848, #W_in_dense#20851, #upd_alt#20864, #upd_use_dense#20880, G, H, W, bc_update, d, nS0, paths, upd
# reuses kernel_a401cbd015dd46daab7616476d78a1fc

# block kernel 88
# arguments: #H_slice#20705 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #W_alt#20848 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#20851 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#20864 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_use_dense#20880 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: #W_alt#20848, #W_in_dense#20851, #upd_alt#20864, #upd_use_dense#20880, G, H, W, bc_update, d, nS0, paths, upd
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

# block kernel 89
# arguments: #upd_use_dense#20880 :: FiberTensorFType(ElementLevelFType(fv=False)), #W_alt#20848 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#20851 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#20864 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_in_dense#20867 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #W_alt#20848, #W_in_dense#20851, #upd_alt#20864, #upd_in_dense#20867, G, H, W, bc_update, d, nS0, paths, upd
# reuses kernel_c0453a325d8f41e9bdda7938922f6d52

# block kernel 90
# arguments: bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_alt#20864 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_alt#20848 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#20851 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_in_dense#20867 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: #W_alt#20848, #W_in_dense#20851, #upd_alt#20864, #upd_in_dense#20867, G, H, W, bc_update, d, nS0, paths, upd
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

# block kernel 91
# arguments: bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_alt#20848 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#20851 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#20864 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_in_dense#20867 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #W_alt#20848, #W_in_dense#20851, #upd_alt#20864, #upd_in_dense#20867, G, H, W, bc_update, d, nS0, paths, upd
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

# block kernel 92
# arguments: d :: FiberTensorFType(ElementLevelFType(fv=0)), #W_alt#20848 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#20851 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#20864 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_in_dense#20867 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #d#20713 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#20716 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #W_alt#20848, #W_in_dense#20851, #condition#20716, #upd_alt#20864, #upd_in_dense#20867, G, H, W, bc_update, d, nS0, paths, upd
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

# block kernel 93
# arguments: bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), centrality :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #centrality#20711 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #nS0_local#26787 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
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
    local nS0, nG0, paths, H, unvisited, _unvisited_nnz_count_20739, bc_update, W, upd, frontier, d, nonempty, __unvisited_nnz_count_20739_local_20940, _init_arg_20709, _init_arg_20710, _frontier_20708, _init_arg_20720, _init_arg_20721, _frontier_alt_20719, __frontier_alt_20719_nnz_count_20723, _frontier_in_dense_20722, _init_arg_20736, _init_arg_20737, _unvisited_alt_20735, _unvisited_in_dense_20738, _init_arg_20784, _init_arg_20785, __frontier_20708_alt_20783, ___frontier_20708_alt_20783_nnz_count_20787, __frontier_20708_in_dense_20786, _G_stored_20795, _G_stored_20810, _G_stored_20825, _G_stored_20840, _init_arg_20715, __init_arg_20715_local_21242, _unvisited_size_20741, _unvisited_size_20742, _unvisited_stored_20743, _unvisited_stored_20744, _unvisited_est_20745, _unvisited_use_dense_20740, _unvisited_nnz_delta_21455, __unvisited_nnz_delta_21455_local_21525, _unvisited_stored_20746, _unvisited_stored_20747, _unvisited_size_20748, _unvisited_size_20749, _unvisited_to_sparse_20750, _unvisited_size_20751, _unvisited_size_20752, __unvisited_alt_20735_stored_20753, __unvisited_alt_20735_stored_20754, _unvisited_est_20755, __unvisited_nnz_count_20739_local_21869, _unvisited_stored_20756, _unvisited_stored_20757, _unvisited_size_20758, _unvisited_size_20759, _unvisited_to_sparse_20760, ___frontier_20708_alt_20783_size_20789, ___frontier_20708_alt_20783_size_20790, __frontier_alt_20719_size_20791, _unvisited_stored_20792, __frontier_alt_20719_size_20793, _G_size_20794, _unvisited_stored_20796, __frontier_20708_est_20797, __frontier_20708_use_dense_20788, ____frontier_20708_alt_20783_nnz_count_20787_local_22226, ___frontier_20708_alt_20783_stored_20798, ___frontier_20708_alt_20783_stored_20799, ___frontier_20708_alt_20783_size_20800, ___frontier_20708_alt_20783_size_20801, __frontier_20708_to_sparse_20802, ___frontier_20708_alt_20783_size_20804, ___frontier_20708_alt_20783_size_20805, __frontier_alt_20719_size_20806, __unvisited_alt_20735_size_20807, __frontier_alt_20719_size_20808, _G_size_20809, __unvisited_alt_20735_stored_20811, __frontier_20708_est_20812, __frontier_20708_use_dense_20803, ____frontier_20708_alt_20783_nnz_count_20787_local_22657, ___frontier_20708_alt_20783_stored_20813, ___frontier_20708_alt_20783_stored_20814, ___frontier_20708_alt_20783_size_20815, ___frontier_20708_alt_20783_size_20816, __frontier_20708_to_sparse_20817, __init_arg_20715_local_21314, _unvisited_size_20762, _unvisited_size_20763, _unvisited_stored_20764, _unvisited_stored_20765, _unvisited_est_20766, _unvisited_use_dense_20761, _unvisited_nnz_delta_23075, __unvisited_nnz_delta_23075_local_23145, _unvisited_stored_20767, _unvisited_stored_20768, _unvisited_size_20769, _unvisited_size_20770, _unvisited_to_sparse_20771, _unvisited_size_20772, _unvisited_size_20773, __unvisited_alt_20735_stored_20774, __unvisited_alt_20735_stored_20775, _unvisited_est_20776, __unvisited_nnz_count_20739_local_23489, _unvisited_stored_20777, _unvisited_stored_20778, _unvisited_size_20779, _unvisited_size_20780, _unvisited_to_sparse_20781, ___frontier_20708_alt_20783_size_20819, ___frontier_20708_alt_20783_size_20820, _frontier_stored_20821, _unvisited_stored_20822, _frontier_stored_20823, _G_size_20824, _unvisited_stored_20826, __frontier_20708_est_20827, __frontier_20708_use_dense_20818, ____frontier_20708_alt_20783_nnz_count_20787_local_23846, ___frontier_20708_alt_20783_stored_20828, ___frontier_20708_alt_20783_stored_20829, ___frontier_20708_alt_20783_size_20830, ___frontier_20708_alt_20783_size_20831, __frontier_20708_to_sparse_20832, ___frontier_20708_alt_20783_size_20834, ___frontier_20708_alt_20783_size_20835, _frontier_stored_20836, __unvisited_alt_20735_size_20837, _frontier_stored_20838, _G_size_20839, __unvisited_alt_20735_stored_20841, __frontier_20708_est_20842, __frontier_20708_use_dense_20833, ____frontier_20708_alt_20783_nnz_count_20787_local_24277, ___frontier_20708_alt_20783_stored_20843, ___frontier_20708_alt_20783_stored_20844, ___frontier_20708_alt_20783_size_20845, ___frontier_20708_alt_20783_size_20846, __frontier_20708_to_sparse_20847, __frontier_alt_20719_size_20725, __frontier_alt_20719_size_20726, __frontier_20708_stored_20727, __frontier_20708_stored_20728, _frontier_est_20729, _frontier_use_dense_20724, ___frontier_alt_20719_nnz_count_20723_local_24772, __frontier_alt_20719_stored_20730, __frontier_alt_20719_stored_20731, __frontier_alt_20719_size_20732, __frontier_alt_20719_size_20733, _frontier_to_sparse_20734, ___frontier_alt_20719_nnz_count_20723_local_25136, _nonempty_local_25425, _nonempty_local_25499, _unvisited_in_alt_20782, _condition_20716, _init_arg_20849, _init_arg_20850, _W_alt_20848, __W_alt_20848_nnz_count_20852, _W_in_dense_20851, _init_arg_20865, _init_arg_20866, _upd_alt_20864, __upd_alt_20864_nnz_count_20868, _upd_in_dense_20867, _H_size_20703, _H_size_20704, _H_slice_20702, _init_arg_20717, __init_arg_20717_local_25699, __W_alt_20848_size_20854, __W_alt_20848_size_20855, __H_slice_20702_stored_20856, __H_slice_20702_stored_20857, _W_est_20858, _W_use_dense_20853, ___W_alt_20848_nnz_count_20852_local_25808, __W_alt_20848_stored_20859, __W_alt_20848_stored_20860, __W_alt_20848_size_20861, __W_alt_20848_size_20862, _W_to_sparse_20863, _H_slice_20705, _init_arg_20718, __init_arg_20718_local_26052, __upd_alt_20864_size_20870, __upd_alt_20864_size_20871, __H_slice_20705_stored_20872, __H_slice_20705_stored_20873, _upd_est_20874, _upd_use_dense_20869, ___upd_alt_20864_nnz_count_20868_local_26160, __upd_alt_20864_stored_20875, __upd_alt_20864_stored_20876, __upd_alt_20864_size_20877, __upd_alt_20864_size_20878, _upd_to_sparse_20879, __upd_alt_20864_size_20881, __upd_alt_20864_size_20882, __H_slice_20705_stored_20883, __H_slice_20705_stored_20884, _upd_est_20885, _upd_use_dense_20880, ___upd_alt_20864_nnz_count_20868_local_26453, __upd_alt_20864_stored_20886, __upd_alt_20864_stored_20887, __upd_alt_20864_size_20888, __upd_alt_20864_size_20889, _upd_to_sparse_20890, _d_20713, centrality, _centrality_20711, _nS0_local_26787
    glam_args = (G, S, )
    nS0 = glam_size(S, 0)
    nG0 = glam_size(G, 0)
    paths = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(nS0[]) * Int(nG0[]))), Int(nG0[])), Int(nS0[])))
    H = Finch.Tensor(Finch.SparseHashLevel{Int64}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, fill(Bool(false), 0)), Int(nG0[]), Finch.PlusOneVector(zeros(Int64, 0 * Int(nS0[]) + 1)), Finch.PlusOneVector(Int64[])), Int(nS0[])), Int(nG0[]), 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(zeros(Int64, 2)), UInt8[], Int64[], Tuple{Int64,Int64,UInt8}[], Int64[], zeros(Int, 1)))
    unvisited = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(nS0[]) * Int(nG0[]))), Int(nG0[])), Int(nS0[])))
    _unvisited_nnz_count_20739 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
    _unvisited_nnz_count_20739 = glam_release!(_unvisited_nnz_count_20739, glam_args)
    bc_update = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(nS0[]) * Int(nG0[]))), Int(nG0[])), Int(nS0[])))
    W = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(nS0[]) * Int(nG0[]))), Int(nG0[]), Finch.PlusOneVector(zeros(Int64, Int(nS0[]) + 1)), zeros(Bool, Int(nS0[]) * Int(nG0[])), Finch.PlusOneVector(Int64[])), Int(nS0[])))
    upd = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(nS0[]) * Int(nG0[]))), Int(nG0[]), Finch.PlusOneVector(zeros(Int64, Int(nS0[]) + 1)), zeros(Bool, Int(nS0[]) * Int(nG0[])), Finch.PlusOneVector(Int64[])), Int(nS0[])))
    nG0 = glam_release!(nG0, glam_args)
    frontier = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(S, 0), finch_size(S, 1), ))
    d = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    nonempty = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    _unvisited_nnz_count_20739 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    __unvisited_nnz_count_20739_local_20940 = Finch.Scalar{0, Int64}(0)
    (G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, _unvisited_nnz_count_20739, ) = kernel_2aacfdcce4514b62bbd263ace64c87f8(S, paths, unvisited, G, H, W, bc_update, nS0, upd, frontier, d, nonempty, _unvisited_nnz_count_20739, __unvisited_nnz_count_20739_local_20940, finch_size(S, 0), finch_size(S, 1), finch_size(unvisited, 0), finch_size(unvisited, 1))
    __unvisited_nnz_count_20739_local_20940 = glam_release!(__unvisited_nnz_count_20739_local_20940, glam_args)
    _init_arg_20709 = glam_size(frontier, 0)
    _init_arg_20710 = glam_size(frontier, 1)
    _frontier_20708 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(_init_arg_20709[]) * Int(_init_arg_20710[]))), Int(_init_arg_20710[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_20709[]) + 1)), zeros(Bool, Int(_init_arg_20709[]) * Int(_init_arg_20710[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_20709[])))
    _init_arg_20709 = glam_release!(_init_arg_20709, glam_args)
    _init_arg_20710 = glam_release!(_init_arg_20710, glam_args)
    _init_arg_20720 = glam_size(frontier, 0)
    _init_arg_20721 = glam_size(frontier, 1)
    _frontier_alt_20719 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(_init_arg_20720[]) * Int(_init_arg_20721[]))), Int(_init_arg_20721[])), Int(_init_arg_20720[])))
    _init_arg_20720 = glam_release!(_init_arg_20720, glam_args)
    _init_arg_20721 = glam_release!(_init_arg_20721, glam_args)
    __frontier_alt_20719_nnz_count_20723 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
    __frontier_alt_20719_nnz_count_20723 = glam_release!(__frontier_alt_20719_nnz_count_20723, glam_args)
    _frontier_in_dense_20722 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (_frontier_20708, _frontier_alt_20719, _frontier_in_dense_20722, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, ) = kernel_474d349a96724b09ae148c2ba2934405(_frontier_20708, _frontier_alt_20719, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, _frontier_in_dense_20722)
    _init_arg_20736 = glam_size(unvisited, 0)
    _init_arg_20737 = glam_size(unvisited, 1)
    _unvisited_alt_20735 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_20736[]) * Int(_init_arg_20737[]))), Int(_init_arg_20737[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_20736[]) + 1)), zeros(Bool, Int(_init_arg_20736[]) * Int(_init_arg_20737[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_20736[])))
    _init_arg_20736 = glam_release!(_init_arg_20736, glam_args)
    _init_arg_20737 = glam_release!(_init_arg_20737, glam_args)
    _unvisited_in_dense_20738 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (_frontier_20708, _frontier_alt_20719, _frontier_in_dense_20722, _unvisited_alt_20735, _unvisited_in_dense_20738, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, ) = kernel_986edb21f7614c6fb2d42906e091c4fa(_frontier_20708, _frontier_alt_20719, _frontier_in_dense_20722, _unvisited_alt_20735, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, _unvisited_in_dense_20738)
    _init_arg_20784 = glam_size(_frontier_20708, 0)
    _init_arg_20785 = glam_size(_frontier_20708, 1)
    __frontier_20708_alt_20783 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(_init_arg_20784[]) * Int(_init_arg_20785[]))), Int(_init_arg_20785[])), Int(_init_arg_20784[])))
    _init_arg_20784 = glam_release!(_init_arg_20784, glam_args)
    _init_arg_20785 = glam_release!(_init_arg_20785, glam_args)
    ___frontier_20708_alt_20783_nnz_count_20787 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
    __frontier_20708_in_dense_20786 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (__frontier_20708_alt_20783, __frontier_20708_in_dense_20786, _frontier_20708, _frontier_alt_20719, _frontier_in_dense_20722, _unvisited_alt_20735, _unvisited_in_dense_20738, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, ) = kernel_e2e31631cdad403ab000ecea73c04360(__frontier_20708_alt_20783, _frontier_20708, _frontier_alt_20719, _frontier_in_dense_20722, _unvisited_alt_20735, _unvisited_in_dense_20738, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, __frontier_20708_in_dense_20786)
    _G_stored_20795 = glam_dimension_size(G, 1)
    _G_stored_20810 = glam_dimension_size(G, 1)
    _G_stored_20825 = glam_dimension_size(G, 1)
    _G_stored_20840 = glam_dimension_size(G, 1)
    while nonempty[]
        nonempty = glam_release!(nonempty, glam_args)
        (__frontier_20708_alt_20783, _G_stored_20795, _G_stored_20810, _G_stored_20825, _G_stored_20840, _frontier_20708, _frontier_alt_20719, _frontier_in_dense_20722, _unvisited_alt_20735, _unvisited_in_dense_20738, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_55840fad74354c0cadf57e964b4184ce(d, __frontier_20708_alt_20783, _G_stored_20795, _G_stored_20810, _G_stored_20825, _G_stored_20840, _frontier_20708, _frontier_alt_20719, _frontier_in_dense_20722, _unvisited_alt_20735, _unvisited_in_dense_20738, G, H, W, bc_update, frontier, nS0, paths, unvisited, upd)
        __frontier_20708_in_dense_20786 = glam_release!(__frontier_20708_in_dense_20786, glam_args)
        if _frontier_in_dense_20722[]
            _frontier_in_dense_20722 = glam_release!(_frontier_in_dense_20722, glam_args)
            _init_arg_20715 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            __init_arg_20715_local_21242 = Finch.Scalar{0, Int64}(0)
            (__frontier_20708_alt_20783, _G_stored_20795, _G_stored_20810, _G_stored_20825, _G_stored_20840, _frontier_20708, _frontier_alt_20719, _unvisited_alt_20735, _unvisited_in_dense_20738, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_8b66e5c205774f0cb2f9f77c943c9575(paths, _frontier_alt_20719, d, H, __frontier_20708_alt_20783, _G_stored_20795, _G_stored_20810, _G_stored_20825, _G_stored_20840, _frontier_20708, _unvisited_alt_20735, _unvisited_in_dense_20738, G, W, bc_update, frontier, nS0, unvisited, upd, _init_arg_20715, __init_arg_20715_local_21242, finch_size(paths, 0), finch_size(paths, 1))
            __init_arg_20715_local_21242 = glam_release!(__init_arg_20715_local_21242, glam_args)
            _init_arg_20715 = glam_release!(_init_arg_20715, glam_args)
            if _unvisited_in_dense_20738[]
                _unvisited_in_dense_20738 = glam_release!(_unvisited_in_dense_20738, glam_args)
                _unvisited_size_20741 = glam_size(unvisited, 0)
                _unvisited_size_20742 = glam_size(unvisited, 1)
                _unvisited_stored_20743 = glam_nnz(unvisited, _unvisited_nnz_count_20739, 0)
                _unvisited_stored_20744 = glam_nnz(unvisited, _unvisited_nnz_count_20739, 1)
                _unvisited_est_20745 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _unvisited_use_dense_20740 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_20708_alt_20783, _G_stored_20795, _G_stored_20810, _G_stored_20825, _G_stored_20840, _frontier_20708, _frontier_alt_20719, _unvisited_alt_20735, _unvisited_use_dense_20740, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_0dca15e019d246c1a9c385ef9670811a(_unvisited_stored_20743, _unvisited_stored_20744, _unvisited_size_20741, _unvisited_size_20742, __frontier_20708_alt_20783, _G_stored_20795, _G_stored_20810, _G_stored_20825, _G_stored_20840, _frontier_20708, _frontier_alt_20719, _unvisited_alt_20735, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_est_20745, _unvisited_use_dense_20740)
                _unvisited_est_20745 = glam_release!(_unvisited_est_20745, glam_args)
                _unvisited_size_20741 = glam_release!(_unvisited_size_20741, glam_args)
                _unvisited_size_20742 = glam_release!(_unvisited_size_20742, glam_args)
                _unvisited_stored_20743 = glam_release!(_unvisited_stored_20743, glam_args)
                _unvisited_stored_20744 = glam_release!(_unvisited_stored_20744, glam_args)
                if _unvisited_use_dense_20740[]
                    _unvisited_nnz_delta_21455 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    __unvisited_nnz_delta_21455_local_21525 = Finch.Scalar{0, Int64}(0)
                    (__frontier_20708_alt_20783, _G_stored_20795, _G_stored_20810, _G_stored_20825, _G_stored_20840, _frontier_20708, _frontier_alt_20719, _unvisited_alt_20735, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_nnz_count_20739, ) = kernel_92cbb21f1ab8449c8e71d88d162e528c(unvisited, _frontier_alt_20719, __frontier_20708_alt_20783, _G_stored_20795, _G_stored_20810, _G_stored_20825, _G_stored_20840, _frontier_20708, _unvisited_alt_20735, G, H, W, bc_update, d, frontier, nS0, paths, upd, _unvisited_nnz_count_20739, _unvisited_nnz_delta_21455, __unvisited_nnz_delta_21455_local_21525, finch_size(unvisited, 0), finch_size(unvisited, 1))
                    __unvisited_nnz_delta_21455_local_21525 = glam_release!(__unvisited_nnz_delta_21455_local_21525, glam_args)
                    _unvisited_nnz_delta_21455 = glam_release!(_unvisited_nnz_delta_21455, glam_args)
                    _unvisited_use_dense_20740 = glam_release!(_unvisited_use_dense_20740, glam_args)
                    _unvisited_stored_20746 = glam_nnz(unvisited, _unvisited_nnz_count_20739, 0)
                    _unvisited_stored_20747 = glam_nnz(unvisited, _unvisited_nnz_count_20739, 1)
                    _unvisited_size_20748 = glam_size(unvisited, 0)
                    _unvisited_size_20749 = glam_size(unvisited, 1)
                    _unvisited_use_dense_20740 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _unvisited_to_sparse_20750 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__frontier_20708_alt_20783, _G_stored_20795, _G_stored_20810, _G_stored_20825, _G_stored_20840, _frontier_20708, _frontier_alt_20719, _unvisited_alt_20735, _unvisited_to_sparse_20750, _unvisited_use_dense_20740, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_efd7acd728844af385aff95a4ff80f10(_unvisited_stored_20746, _unvisited_stored_20747, _unvisited_size_20748, _unvisited_size_20749, __frontier_20708_alt_20783, _G_stored_20795, _G_stored_20810, _G_stored_20825, _G_stored_20840, _frontier_20708, _frontier_alt_20719, _unvisited_alt_20735, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_use_dense_20740, _unvisited_to_sparse_20750)
                    _unvisited_size_20748 = glam_release!(_unvisited_size_20748, glam_args)
                    _unvisited_size_20749 = glam_release!(_unvisited_size_20749, glam_args)
                    _unvisited_stored_20746 = glam_release!(_unvisited_stored_20746, glam_args)
                    _unvisited_stored_20747 = glam_release!(_unvisited_stored_20747, glam_args)
                    if _unvisited_to_sparse_20750[]
                        _unvisited_to_sparse_20750 = glam_release!(_unvisited_to_sparse_20750, glam_args)
                        _unvisited_alt_20735 = glam_release!(_unvisited_alt_20735, glam_args)
                        _unvisited_alt_20735 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(unvisited, 0), finch_size(unvisited, 1), ))
                        (__frontier_20708_alt_20783, _G_stored_20795, _G_stored_20810, _G_stored_20825, _G_stored_20840, _frontier_20708, _frontier_alt_20719, _unvisited_alt_20735, _unvisited_use_dense_20740, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_5028f45f238c4f0ca561da291f6cba23(unvisited, __frontier_20708_alt_20783, _G_stored_20795, _G_stored_20810, _G_stored_20825, _G_stored_20840, _frontier_20708, _frontier_alt_20719, _unvisited_use_dense_20740, G, H, W, bc_update, d, frontier, nS0, paths, upd, _unvisited_alt_20735, finch_size(unvisited, 0), finch_size(unvisited, 1))
                    else
                        _unvisited_to_sparse_20750 = glam_release!(_unvisited_to_sparse_20750, glam_args)
                    end
                else
                    _unvisited_alt_20735 = glam_release!(_unvisited_alt_20735, glam_args)
                    _unvisited_alt_20735 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(unvisited, 0), finch_size(unvisited, 1), ))
                    (__frontier_20708_alt_20783, _G_stored_20795, _G_stored_20810, _G_stored_20825, _G_stored_20840, _frontier_20708, _frontier_alt_20719, _unvisited_alt_20735, _unvisited_use_dense_20740, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_41749f1ba30e40fcadcac08965f681f0(unvisited, _frontier_alt_20719, __frontier_20708_alt_20783, _G_stored_20795, _G_stored_20810, _G_stored_20825, _G_stored_20840, _frontier_20708, _unvisited_use_dense_20740, G, H, W, bc_update, d, frontier, nS0, paths, upd, _unvisited_alt_20735, finch_size(unvisited, 0), finch_size(unvisited, 1))
                end
            else
                _unvisited_in_dense_20738 = glam_release!(_unvisited_in_dense_20738, glam_args)
                _unvisited_size_20751 = glam_size(unvisited, 0)
                _unvisited_size_20752 = glam_size(unvisited, 1)
                __unvisited_alt_20735_stored_20753 = glam_dimension_size(_unvisited_alt_20735, 0)
                __unvisited_alt_20735_stored_20754 = glam_dimension_size(_unvisited_alt_20735, 1)
                _unvisited_est_20755 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _unvisited_use_dense_20740 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_20708_alt_20783, _G_stored_20795, _G_stored_20810, _G_stored_20825, _G_stored_20840, _frontier_20708, _frontier_alt_20719, _unvisited_alt_20735, _unvisited_use_dense_20740, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_0dca15e019d246c1a9c385ef9670811a(__unvisited_alt_20735_stored_20753, __unvisited_alt_20735_stored_20754, _unvisited_size_20751, _unvisited_size_20752, __frontier_20708_alt_20783, _G_stored_20795, _G_stored_20810, _G_stored_20825, _G_stored_20840, _frontier_20708, _frontier_alt_20719, _unvisited_alt_20735, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_est_20755, _unvisited_use_dense_20740)
                __unvisited_alt_20735_stored_20753 = glam_release!(__unvisited_alt_20735_stored_20753, glam_args)
                __unvisited_alt_20735_stored_20754 = glam_release!(__unvisited_alt_20735_stored_20754, glam_args)
                _unvisited_est_20755 = glam_release!(_unvisited_est_20755, glam_args)
                _unvisited_size_20751 = glam_release!(_unvisited_size_20751, glam_args)
                _unvisited_size_20752 = glam_release!(_unvisited_size_20752, glam_args)
                if _unvisited_use_dense_20740[]
                    _unvisited_nnz_count_20739 = glam_release!(_unvisited_nnz_count_20739, glam_args)
                    unvisited = glam_release!(unvisited, glam_args)
                    unvisited = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_unvisited_alt_20735, 0), finch_size(_unvisited_alt_20735, 1), ))
                    _unvisited_nnz_count_20739 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    __unvisited_nnz_count_20739_local_21869 = Finch.Scalar{0, Int64}(0)
                    (__frontier_20708_alt_20783, _G_stored_20795, _G_stored_20810, _G_stored_20825, _G_stored_20840, _frontier_20708, _frontier_alt_20719, _unvisited_alt_20735, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_nnz_count_20739, ) = kernel_0b851449d2844ba09d42324b5d569aac(_unvisited_alt_20735, _frontier_alt_20719, __frontier_20708_alt_20783, _G_stored_20795, _G_stored_20810, _G_stored_20825, _G_stored_20840, _frontier_20708, G, H, W, bc_update, d, frontier, nS0, paths, upd, unvisited, _unvisited_nnz_count_20739, __unvisited_nnz_count_20739_local_21869, finch_size(_unvisited_alt_20735, 0), finch_size(_unvisited_alt_20735, 1))
                    __unvisited_nnz_count_20739_local_21869 = glam_release!(__unvisited_nnz_count_20739_local_21869, glam_args)
                    _unvisited_use_dense_20740 = glam_release!(_unvisited_use_dense_20740, glam_args)
                    _unvisited_stored_20756 = glam_nnz(unvisited, _unvisited_nnz_count_20739, 0)
                    _unvisited_stored_20757 = glam_nnz(unvisited, _unvisited_nnz_count_20739, 1)
                    _unvisited_size_20758 = glam_size(unvisited, 0)
                    _unvisited_size_20759 = glam_size(unvisited, 1)
                    _unvisited_use_dense_20740 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _unvisited_to_sparse_20760 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__frontier_20708_alt_20783, _G_stored_20795, _G_stored_20810, _G_stored_20825, _G_stored_20840, _frontier_20708, _frontier_alt_20719, _unvisited_alt_20735, _unvisited_to_sparse_20760, _unvisited_use_dense_20740, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_efd7acd728844af385aff95a4ff80f10(_unvisited_stored_20756, _unvisited_stored_20757, _unvisited_size_20758, _unvisited_size_20759, __frontier_20708_alt_20783, _G_stored_20795, _G_stored_20810, _G_stored_20825, _G_stored_20840, _frontier_20708, _frontier_alt_20719, _unvisited_alt_20735, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_use_dense_20740, _unvisited_to_sparse_20760)
                    _unvisited_size_20758 = glam_release!(_unvisited_size_20758, glam_args)
                    _unvisited_size_20759 = glam_release!(_unvisited_size_20759, glam_args)
                    _unvisited_stored_20756 = glam_release!(_unvisited_stored_20756, glam_args)
                    _unvisited_stored_20757 = glam_release!(_unvisited_stored_20757, glam_args)
                    if _unvisited_to_sparse_20760[]
                        _unvisited_to_sparse_20760 = glam_release!(_unvisited_to_sparse_20760, glam_args)
                        _unvisited_alt_20735 = glam_release!(_unvisited_alt_20735, glam_args)
                        _unvisited_alt_20735 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(unvisited, 0), finch_size(unvisited, 1), ))
                        (__frontier_20708_alt_20783, _G_stored_20795, _G_stored_20810, _G_stored_20825, _G_stored_20840, _frontier_20708, _frontier_alt_20719, _unvisited_alt_20735, _unvisited_use_dense_20740, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_5028f45f238c4f0ca561da291f6cba23(unvisited, __frontier_20708_alt_20783, _G_stored_20795, _G_stored_20810, _G_stored_20825, _G_stored_20840, _frontier_20708, _frontier_alt_20719, _unvisited_use_dense_20740, G, H, W, bc_update, d, frontier, nS0, paths, upd, _unvisited_alt_20735, finch_size(unvisited, 0), finch_size(unvisited, 1))
                    else
                        _unvisited_to_sparse_20760 = glam_release!(_unvisited_to_sparse_20760, glam_args)
                    end
                else
                    (__frontier_20708_alt_20783, _G_stored_20795, _G_stored_20810, _G_stored_20825, _G_stored_20840, _frontier_20708, _frontier_alt_20719, _unvisited_alt_20735, _unvisited_use_dense_20740, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_cc915c3a4a464a97838ccbd5475bc9bf(_unvisited_alt_20735, _frontier_alt_20719, __frontier_20708_alt_20783, _G_stored_20795, _G_stored_20810, _G_stored_20825, _G_stored_20840, _frontier_20708, _unvisited_use_dense_20740, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, finch_size(_unvisited_alt_20735, 0), finch_size(_unvisited_alt_20735, 1))
                end
            end
            _unvisited_in_dense_20738 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__frontier_20708_alt_20783, _G_stored_20795, _G_stored_20810, _G_stored_20825, _G_stored_20840, _frontier_20708, _frontier_alt_20719, _unvisited_alt_20735, _unvisited_in_dense_20738, _unvisited_use_dense_20740, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_a54434a64e2e4097af6c817bd2851aae(_unvisited_use_dense_20740, __frontier_20708_alt_20783, _G_stored_20795, _G_stored_20810, _G_stored_20825, _G_stored_20840, _frontier_20708, _frontier_alt_20719, _unvisited_alt_20735, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_in_dense_20738)
            if _unvisited_use_dense_20740[]
                _unvisited_use_dense_20740 = glam_release!(_unvisited_use_dense_20740, glam_args)
                ___frontier_20708_alt_20783_size_20789 = glam_size(__frontier_20708_alt_20783, 0)
                ___frontier_20708_alt_20783_size_20790 = glam_size(__frontier_20708_alt_20783, 1)
                __frontier_alt_20719_size_20791 = glam_size(_frontier_alt_20719, 0)
                _unvisited_stored_20792 = glam_nnz(unvisited, _unvisited_nnz_count_20739, 0)
                __frontier_alt_20719_size_20793 = glam_size(_frontier_alt_20719, 1)
                _G_size_20794 = glam_size(G, 0)
                _unvisited_stored_20796 = glam_nnz(unvisited, _unvisited_nnz_count_20739, 1)
                __frontier_20708_est_20797 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                __frontier_20708_use_dense_20788 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_20708_alt_20783, __frontier_20708_use_dense_20788, _G_stored_20795, _G_stored_20810, _G_stored_20825, _G_stored_20840, _frontier_20708, _frontier_alt_20719, _unvisited_alt_20735, _unvisited_in_dense_20738, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_25e8b2e33c4f4add9b1e46f78942a442(__frontier_alt_20719_size_20791, _unvisited_stored_20792, __frontier_alt_20719_size_20793, _G_size_20794, _G_stored_20795, _unvisited_stored_20796, ___frontier_20708_alt_20783_size_20789, ___frontier_20708_alt_20783_size_20790, __frontier_20708_alt_20783, _G_stored_20810, _G_stored_20825, _G_stored_20840, _frontier_20708, _frontier_alt_20719, _unvisited_alt_20735, _unvisited_in_dense_20738, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_20708_est_20797, __frontier_20708_use_dense_20788)
                ___frontier_20708_alt_20783_size_20789 = glam_release!(___frontier_20708_alt_20783_size_20789, glam_args)
                ___frontier_20708_alt_20783_size_20790 = glam_release!(___frontier_20708_alt_20783_size_20790, glam_args)
                __frontier_20708_est_20797 = glam_release!(__frontier_20708_est_20797, glam_args)
                __frontier_alt_20719_size_20791 = glam_release!(__frontier_alt_20719_size_20791, glam_args)
                __frontier_alt_20719_size_20793 = glam_release!(__frontier_alt_20719_size_20793, glam_args)
                _G_size_20794 = glam_release!(_G_size_20794, glam_args)
                _unvisited_stored_20792 = glam_release!(_unvisited_stored_20792, glam_args)
                _unvisited_stored_20796 = glam_release!(_unvisited_stored_20796, glam_args)
                if __frontier_20708_use_dense_20788[]
                    ___frontier_20708_alt_20783_nnz_count_20787 = glam_release!(___frontier_20708_alt_20783_nnz_count_20787, glam_args)
                    __frontier_20708_alt_20783 = glam_release!(__frontier_20708_alt_20783, glam_args)
                    __frontier_20708_alt_20783 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_frontier_alt_20719, 0), finch_size(G, 1), ))
                    ___frontier_20708_alt_20783_nnz_count_20787 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    ____frontier_20708_alt_20783_nnz_count_20787_local_22226 = Finch.Scalar{0, Int64}(0)
                    (__frontier_20708_alt_20783, _G_stored_20795, _G_stored_20810, _G_stored_20825, _G_stored_20840, _frontier_20708, _frontier_alt_20719, _unvisited_alt_20735, _unvisited_in_dense_20738, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ___frontier_20708_alt_20783_nnz_count_20787, ) = kernel_a6b65fe07294489abcd89020c2e3fbf8(_frontier_alt_20719, G, unvisited, _G_stored_20795, _G_stored_20810, _G_stored_20825, _G_stored_20840, _frontier_20708, _unvisited_alt_20735, _unvisited_in_dense_20738, H, W, bc_update, d, frontier, nS0, paths, upd, __frontier_20708_alt_20783, ___frontier_20708_alt_20783_nnz_count_20787, ____frontier_20708_alt_20783_nnz_count_20787_local_22226, finch_size(_frontier_alt_20719, 0), finch_size(_frontier_alt_20719, 1), finch_size(G, 1))
                    ____frontier_20708_alt_20783_nnz_count_20787_local_22226 = glam_release!(____frontier_20708_alt_20783_nnz_count_20787_local_22226, glam_args)
                    __frontier_20708_use_dense_20788 = glam_release!(__frontier_20708_use_dense_20788, glam_args)
                    ___frontier_20708_alt_20783_stored_20798 = glam_nnz(__frontier_20708_alt_20783, ___frontier_20708_alt_20783_nnz_count_20787, 0)
                    ___frontier_20708_alt_20783_stored_20799 = glam_nnz(__frontier_20708_alt_20783, ___frontier_20708_alt_20783_nnz_count_20787, 1)
                    ___frontier_20708_alt_20783_size_20800 = glam_size(__frontier_20708_alt_20783, 0)
                    ___frontier_20708_alt_20783_size_20801 = glam_size(__frontier_20708_alt_20783, 1)
                    __frontier_20708_use_dense_20788 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __frontier_20708_to_sparse_20802 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__frontier_20708_alt_20783, __frontier_20708_to_sparse_20802, __frontier_20708_use_dense_20788, _G_stored_20795, _G_stored_20810, _G_stored_20825, _G_stored_20840, _frontier_20708, _frontier_alt_20719, _unvisited_alt_20735, _unvisited_in_dense_20738, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_0fb7d53446e84a8d8bf8415166f2245b(___frontier_20708_alt_20783_stored_20798, ___frontier_20708_alt_20783_stored_20799, ___frontier_20708_alt_20783_size_20800, ___frontier_20708_alt_20783_size_20801, __frontier_20708_alt_20783, _G_stored_20795, _G_stored_20810, _G_stored_20825, _G_stored_20840, _frontier_20708, _frontier_alt_20719, _unvisited_alt_20735, _unvisited_in_dense_20738, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_20708_use_dense_20788, __frontier_20708_to_sparse_20802)
                    ___frontier_20708_alt_20783_size_20800 = glam_release!(___frontier_20708_alt_20783_size_20800, glam_args)
                    ___frontier_20708_alt_20783_size_20801 = glam_release!(___frontier_20708_alt_20783_size_20801, glam_args)
                    ___frontier_20708_alt_20783_stored_20798 = glam_release!(___frontier_20708_alt_20783_stored_20798, glam_args)
                    ___frontier_20708_alt_20783_stored_20799 = glam_release!(___frontier_20708_alt_20783_stored_20799, glam_args)
                    if __frontier_20708_to_sparse_20802[]
                        __frontier_20708_to_sparse_20802 = glam_release!(__frontier_20708_to_sparse_20802, glam_args)
                        _frontier_20708 = glam_release!(_frontier_20708, glam_args)
                        _frontier_20708 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_20708_alt_20783, 0), finch_size(__frontier_20708_alt_20783, 1), ))
                        (__frontier_20708_alt_20783, __frontier_20708_use_dense_20788, _G_stored_20795, _G_stored_20810, _G_stored_20825, _G_stored_20840, _frontier_20708, _frontier_alt_20719, _unvisited_alt_20735, _unvisited_in_dense_20738, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_1de095b0b75d405db081797eecd72741(__frontier_20708_alt_20783, __frontier_20708_use_dense_20788, _G_stored_20795, _G_stored_20810, _G_stored_20825, _G_stored_20840, _frontier_alt_20719, _unvisited_alt_20735, _unvisited_in_dense_20738, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_20708, finch_size(__frontier_20708_alt_20783, 0), finch_size(__frontier_20708_alt_20783, 1))
                    else
                        __frontier_20708_to_sparse_20802 = glam_release!(__frontier_20708_to_sparse_20802, glam_args)
                    end
                else
                    _frontier_20708 = glam_release!(_frontier_20708, glam_args)
                    _frontier_20708 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_frontier_alt_20719, 0), finch_size(G, 1), ))
                    (__frontier_20708_alt_20783, __frontier_20708_use_dense_20788, _G_stored_20795, _G_stored_20810, _G_stored_20825, _G_stored_20840, _frontier_20708, _frontier_alt_20719, _unvisited_alt_20735, _unvisited_in_dense_20738, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_3f883cef2d24421f9c5e672fd64d2162(_frontier_alt_20719, G, unvisited, __frontier_20708_alt_20783, __frontier_20708_use_dense_20788, _G_stored_20795, _G_stored_20810, _G_stored_20825, _G_stored_20840, _unvisited_alt_20735, _unvisited_in_dense_20738, H, W, bc_update, d, frontier, nS0, paths, upd, _frontier_20708, finch_size(_frontier_alt_20719, 0), finch_size(_frontier_alt_20719, 1), finch_size(G, 1))
                end
                __frontier_20708_in_dense_20786 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_20708_alt_20783, __frontier_20708_in_dense_20786, _G_stored_20795, _G_stored_20810, _G_stored_20825, _G_stored_20840, _frontier_20708, _frontier_alt_20719, _unvisited_alt_20735, _unvisited_in_dense_20738, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_69fe5a86658342419728374b422fdc31(__frontier_20708_use_dense_20788, __frontier_20708_alt_20783, _G_stored_20795, _G_stored_20810, _G_stored_20825, _G_stored_20840, _frontier_20708, _frontier_alt_20719, _unvisited_alt_20735, _unvisited_in_dense_20738, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_20708_in_dense_20786)
                __frontier_20708_use_dense_20788 = glam_release!(__frontier_20708_use_dense_20788, glam_args)
            else
                _unvisited_use_dense_20740 = glam_release!(_unvisited_use_dense_20740, glam_args)
                ___frontier_20708_alt_20783_size_20804 = glam_size(__frontier_20708_alt_20783, 0)
                ___frontier_20708_alt_20783_size_20805 = glam_size(__frontier_20708_alt_20783, 1)
                __frontier_alt_20719_size_20806 = glam_size(_frontier_alt_20719, 0)
                __unvisited_alt_20735_size_20807 = glam_size(_unvisited_alt_20735, 0)
                __frontier_alt_20719_size_20808 = glam_size(_frontier_alt_20719, 1)
                _G_size_20809 = glam_size(G, 0)
                __unvisited_alt_20735_stored_20811 = glam_dimension_size(_unvisited_alt_20735, 1)
                __frontier_20708_est_20812 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                __frontier_20708_use_dense_20803 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_20708_alt_20783, __frontier_20708_use_dense_20803, _G_stored_20795, _G_stored_20810, _G_stored_20825, _G_stored_20840, _frontier_20708, _frontier_alt_20719, _unvisited_alt_20735, _unvisited_in_dense_20738, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_8be0284bcd9842469609a19e7d5cc71b(__frontier_alt_20719_size_20806, __unvisited_alt_20735_size_20807, __frontier_alt_20719_size_20808, _G_size_20809, _G_stored_20810, __unvisited_alt_20735_stored_20811, ___frontier_20708_alt_20783_size_20804, ___frontier_20708_alt_20783_size_20805, __frontier_20708_alt_20783, _G_stored_20795, _G_stored_20825, _G_stored_20840, _frontier_20708, _frontier_alt_20719, _unvisited_alt_20735, _unvisited_in_dense_20738, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_20708_est_20812, __frontier_20708_use_dense_20803)
                ___frontier_20708_alt_20783_size_20804 = glam_release!(___frontier_20708_alt_20783_size_20804, glam_args)
                ___frontier_20708_alt_20783_size_20805 = glam_release!(___frontier_20708_alt_20783_size_20805, glam_args)
                __frontier_20708_est_20812 = glam_release!(__frontier_20708_est_20812, glam_args)
                __frontier_alt_20719_size_20806 = glam_release!(__frontier_alt_20719_size_20806, glam_args)
                __frontier_alt_20719_size_20808 = glam_release!(__frontier_alt_20719_size_20808, glam_args)
                __unvisited_alt_20735_size_20807 = glam_release!(__unvisited_alt_20735_size_20807, glam_args)
                __unvisited_alt_20735_stored_20811 = glam_release!(__unvisited_alt_20735_stored_20811, glam_args)
                _G_size_20809 = glam_release!(_G_size_20809, glam_args)
                if __frontier_20708_use_dense_20803[]
                    ___frontier_20708_alt_20783_nnz_count_20787 = glam_release!(___frontier_20708_alt_20783_nnz_count_20787, glam_args)
                    __frontier_20708_alt_20783 = glam_release!(__frontier_20708_alt_20783, glam_args)
                    __frontier_20708_alt_20783 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_frontier_alt_20719, 0), finch_size(G, 1), ))
                    ___frontier_20708_alt_20783_nnz_count_20787 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    ____frontier_20708_alt_20783_nnz_count_20787_local_22657 = Finch.Scalar{0, Int64}(0)
                    (__frontier_20708_alt_20783, _G_stored_20795, _G_stored_20810, _G_stored_20825, _G_stored_20840, _frontier_20708, _frontier_alt_20719, _unvisited_alt_20735, _unvisited_in_dense_20738, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ___frontier_20708_alt_20783_nnz_count_20787, ) = kernel_8c6831b7f8af4352a1c75c73e4bea22d(_frontier_alt_20719, G, _unvisited_alt_20735, _G_stored_20795, _G_stored_20810, _G_stored_20825, _G_stored_20840, _frontier_20708, _unvisited_in_dense_20738, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_20708_alt_20783, ___frontier_20708_alt_20783_nnz_count_20787, ____frontier_20708_alt_20783_nnz_count_20787_local_22657, finch_size(_frontier_alt_20719, 0), finch_size(_frontier_alt_20719, 1), finch_size(G, 1))
                    ____frontier_20708_alt_20783_nnz_count_20787_local_22657 = glam_release!(____frontier_20708_alt_20783_nnz_count_20787_local_22657, glam_args)
                    __frontier_20708_use_dense_20803 = glam_release!(__frontier_20708_use_dense_20803, glam_args)
                    ___frontier_20708_alt_20783_stored_20813 = glam_nnz(__frontier_20708_alt_20783, ___frontier_20708_alt_20783_nnz_count_20787, 0)
                    ___frontier_20708_alt_20783_stored_20814 = glam_nnz(__frontier_20708_alt_20783, ___frontier_20708_alt_20783_nnz_count_20787, 1)
                    ___frontier_20708_alt_20783_size_20815 = glam_size(__frontier_20708_alt_20783, 0)
                    ___frontier_20708_alt_20783_size_20816 = glam_size(__frontier_20708_alt_20783, 1)
                    __frontier_20708_use_dense_20803 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __frontier_20708_to_sparse_20817 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__frontier_20708_alt_20783, __frontier_20708_to_sparse_20817, __frontier_20708_use_dense_20803, _G_stored_20795, _G_stored_20810, _G_stored_20825, _G_stored_20840, _frontier_20708, _frontier_alt_20719, _unvisited_alt_20735, _unvisited_in_dense_20738, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_0fb7d53446e84a8d8bf8415166f2245b(___frontier_20708_alt_20783_stored_20813, ___frontier_20708_alt_20783_stored_20814, ___frontier_20708_alt_20783_size_20815, ___frontier_20708_alt_20783_size_20816, __frontier_20708_alt_20783, _G_stored_20795, _G_stored_20810, _G_stored_20825, _G_stored_20840, _frontier_20708, _frontier_alt_20719, _unvisited_alt_20735, _unvisited_in_dense_20738, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_20708_use_dense_20803, __frontier_20708_to_sparse_20817)
                    ___frontier_20708_alt_20783_size_20815 = glam_release!(___frontier_20708_alt_20783_size_20815, glam_args)
                    ___frontier_20708_alt_20783_size_20816 = glam_release!(___frontier_20708_alt_20783_size_20816, glam_args)
                    ___frontier_20708_alt_20783_stored_20813 = glam_release!(___frontier_20708_alt_20783_stored_20813, glam_args)
                    ___frontier_20708_alt_20783_stored_20814 = glam_release!(___frontier_20708_alt_20783_stored_20814, glam_args)
                    if __frontier_20708_to_sparse_20817[]
                        __frontier_20708_to_sparse_20817 = glam_release!(__frontier_20708_to_sparse_20817, glam_args)
                        _frontier_20708 = glam_release!(_frontier_20708, glam_args)
                        _frontier_20708 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_20708_alt_20783, 0), finch_size(__frontier_20708_alt_20783, 1), ))
                        (__frontier_20708_alt_20783, __frontier_20708_use_dense_20803, _G_stored_20795, _G_stored_20810, _G_stored_20825, _G_stored_20840, _frontier_20708, _frontier_alt_20719, _unvisited_alt_20735, _unvisited_in_dense_20738, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_1de095b0b75d405db081797eecd72741(__frontier_20708_alt_20783, __frontier_20708_use_dense_20803, _G_stored_20795, _G_stored_20810, _G_stored_20825, _G_stored_20840, _frontier_alt_20719, _unvisited_alt_20735, _unvisited_in_dense_20738, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_20708, finch_size(__frontier_20708_alt_20783, 0), finch_size(__frontier_20708_alt_20783, 1))
                    else
                        __frontier_20708_to_sparse_20817 = glam_release!(__frontier_20708_to_sparse_20817, glam_args)
                    end
                else
                    _frontier_20708 = glam_release!(_frontier_20708, glam_args)
                    _frontier_20708 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_frontier_alt_20719, 0), finch_size(G, 1), ))
                    (__frontier_20708_alt_20783, __frontier_20708_use_dense_20803, _G_stored_20795, _G_stored_20810, _G_stored_20825, _G_stored_20840, _frontier_20708, _frontier_alt_20719, _unvisited_alt_20735, _unvisited_in_dense_20738, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_2c0762cf3b384cabbc1ca11ebf253ec2(_frontier_alt_20719, G, _unvisited_alt_20735, __frontier_20708_alt_20783, __frontier_20708_use_dense_20803, _G_stored_20795, _G_stored_20810, _G_stored_20825, _G_stored_20840, _unvisited_in_dense_20738, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_20708, finch_size(_frontier_alt_20719, 0), finch_size(_frontier_alt_20719, 1), finch_size(G, 1))
                end
                __frontier_20708_in_dense_20786 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_20708_alt_20783, __frontier_20708_in_dense_20786, _G_stored_20795, _G_stored_20810, _G_stored_20825, _G_stored_20840, _frontier_20708, _frontier_alt_20719, _unvisited_alt_20735, _unvisited_in_dense_20738, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_69fe5a86658342419728374b422fdc31(__frontier_20708_use_dense_20803, __frontier_20708_alt_20783, _G_stored_20795, _G_stored_20810, _G_stored_20825, _G_stored_20840, _frontier_20708, _frontier_alt_20719, _unvisited_alt_20735, _unvisited_in_dense_20738, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_20708_in_dense_20786)
                __frontier_20708_use_dense_20803 = glam_release!(__frontier_20708_use_dense_20803, glam_args)
            end
        else
            _frontier_in_dense_20722 = glam_release!(_frontier_in_dense_20722, glam_args)
            _init_arg_20715 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            __init_arg_20715_local_21314 = Finch.Scalar{0, Int64}(0)
            (__frontier_20708_alt_20783, _G_stored_20795, _G_stored_20810, _G_stored_20825, _G_stored_20840, _frontier_20708, _frontier_alt_20719, _unvisited_alt_20735, _unvisited_in_dense_20738, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_2e3089e6d5db4b37a5176e222948c4c0(paths, frontier, d, H, __frontier_20708_alt_20783, _G_stored_20795, _G_stored_20810, _G_stored_20825, _G_stored_20840, _frontier_20708, _frontier_alt_20719, _unvisited_alt_20735, _unvisited_in_dense_20738, G, W, bc_update, nS0, unvisited, upd, _init_arg_20715, __init_arg_20715_local_21314, finch_size(paths, 0), finch_size(paths, 1))
            __init_arg_20715_local_21314 = glam_release!(__init_arg_20715_local_21314, glam_args)
            _init_arg_20715 = glam_release!(_init_arg_20715, glam_args)
            if _unvisited_in_dense_20738[]
                _unvisited_in_dense_20738 = glam_release!(_unvisited_in_dense_20738, glam_args)
                _unvisited_size_20762 = glam_size(unvisited, 0)
                _unvisited_size_20763 = glam_size(unvisited, 1)
                _unvisited_stored_20764 = glam_nnz(unvisited, _unvisited_nnz_count_20739, 0)
                _unvisited_stored_20765 = glam_nnz(unvisited, _unvisited_nnz_count_20739, 1)
                _unvisited_est_20766 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _unvisited_use_dense_20761 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_20708_alt_20783, _G_stored_20795, _G_stored_20810, _G_stored_20825, _G_stored_20840, _frontier_20708, _frontier_alt_20719, _unvisited_alt_20735, _unvisited_use_dense_20761, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_0dca15e019d246c1a9c385ef9670811a(_unvisited_stored_20764, _unvisited_stored_20765, _unvisited_size_20762, _unvisited_size_20763, __frontier_20708_alt_20783, _G_stored_20795, _G_stored_20810, _G_stored_20825, _G_stored_20840, _frontier_20708, _frontier_alt_20719, _unvisited_alt_20735, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_est_20766, _unvisited_use_dense_20761)
                _unvisited_est_20766 = glam_release!(_unvisited_est_20766, glam_args)
                _unvisited_size_20762 = glam_release!(_unvisited_size_20762, glam_args)
                _unvisited_size_20763 = glam_release!(_unvisited_size_20763, glam_args)
                _unvisited_stored_20764 = glam_release!(_unvisited_stored_20764, glam_args)
                _unvisited_stored_20765 = glam_release!(_unvisited_stored_20765, glam_args)
                if _unvisited_use_dense_20761[]
                    _unvisited_nnz_delta_23075 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    __unvisited_nnz_delta_23075_local_23145 = Finch.Scalar{0, Int64}(0)
                    (__frontier_20708_alt_20783, _G_stored_20795, _G_stored_20810, _G_stored_20825, _G_stored_20840, _frontier_20708, _frontier_alt_20719, _unvisited_alt_20735, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_nnz_count_20739, ) = kernel_f257e1ca3d68402f9fb50c57c68d6304(unvisited, frontier, __frontier_20708_alt_20783, _G_stored_20795, _G_stored_20810, _G_stored_20825, _G_stored_20840, _frontier_20708, _frontier_alt_20719, _unvisited_alt_20735, G, H, W, bc_update, d, nS0, paths, upd, _unvisited_nnz_count_20739, _unvisited_nnz_delta_23075, __unvisited_nnz_delta_23075_local_23145, finch_size(unvisited, 0), finch_size(unvisited, 1))
                    __unvisited_nnz_delta_23075_local_23145 = glam_release!(__unvisited_nnz_delta_23075_local_23145, glam_args)
                    _unvisited_nnz_delta_23075 = glam_release!(_unvisited_nnz_delta_23075, glam_args)
                    _unvisited_use_dense_20761 = glam_release!(_unvisited_use_dense_20761, glam_args)
                    _unvisited_stored_20767 = glam_nnz(unvisited, _unvisited_nnz_count_20739, 0)
                    _unvisited_stored_20768 = glam_nnz(unvisited, _unvisited_nnz_count_20739, 1)
                    _unvisited_size_20769 = glam_size(unvisited, 0)
                    _unvisited_size_20770 = glam_size(unvisited, 1)
                    _unvisited_use_dense_20761 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _unvisited_to_sparse_20771 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__frontier_20708_alt_20783, _G_stored_20795, _G_stored_20810, _G_stored_20825, _G_stored_20840, _frontier_20708, _frontier_alt_20719, _unvisited_alt_20735, _unvisited_to_sparse_20771, _unvisited_use_dense_20761, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_efd7acd728844af385aff95a4ff80f10(_unvisited_stored_20767, _unvisited_stored_20768, _unvisited_size_20769, _unvisited_size_20770, __frontier_20708_alt_20783, _G_stored_20795, _G_stored_20810, _G_stored_20825, _G_stored_20840, _frontier_20708, _frontier_alt_20719, _unvisited_alt_20735, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_use_dense_20761, _unvisited_to_sparse_20771)
                    _unvisited_size_20769 = glam_release!(_unvisited_size_20769, glam_args)
                    _unvisited_size_20770 = glam_release!(_unvisited_size_20770, glam_args)
                    _unvisited_stored_20767 = glam_release!(_unvisited_stored_20767, glam_args)
                    _unvisited_stored_20768 = glam_release!(_unvisited_stored_20768, glam_args)
                    if _unvisited_to_sparse_20771[]
                        _unvisited_to_sparse_20771 = glam_release!(_unvisited_to_sparse_20771, glam_args)
                        _unvisited_alt_20735 = glam_release!(_unvisited_alt_20735, glam_args)
                        _unvisited_alt_20735 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(unvisited, 0), finch_size(unvisited, 1), ))
                        (__frontier_20708_alt_20783, _G_stored_20795, _G_stored_20810, _G_stored_20825, _G_stored_20840, _frontier_20708, _frontier_alt_20719, _unvisited_alt_20735, _unvisited_use_dense_20761, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_5028f45f238c4f0ca561da291f6cba23(unvisited, __frontier_20708_alt_20783, _G_stored_20795, _G_stored_20810, _G_stored_20825, _G_stored_20840, _frontier_20708, _frontier_alt_20719, _unvisited_use_dense_20761, G, H, W, bc_update, d, frontier, nS0, paths, upd, _unvisited_alt_20735, finch_size(unvisited, 0), finch_size(unvisited, 1))
                    else
                        _unvisited_to_sparse_20771 = glam_release!(_unvisited_to_sparse_20771, glam_args)
                    end
                else
                    _unvisited_alt_20735 = glam_release!(_unvisited_alt_20735, glam_args)
                    _unvisited_alt_20735 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(unvisited, 0), finch_size(unvisited, 1), ))
                    (__frontier_20708_alt_20783, _G_stored_20795, _G_stored_20810, _G_stored_20825, _G_stored_20840, _frontier_20708, _frontier_alt_20719, _unvisited_alt_20735, _unvisited_use_dense_20761, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_8a2009320db840d9b6d996f1159e4b23(unvisited, frontier, __frontier_20708_alt_20783, _G_stored_20795, _G_stored_20810, _G_stored_20825, _G_stored_20840, _frontier_20708, _frontier_alt_20719, _unvisited_use_dense_20761, G, H, W, bc_update, d, nS0, paths, upd, _unvisited_alt_20735, finch_size(unvisited, 0), finch_size(unvisited, 1))
                end
            else
                _unvisited_in_dense_20738 = glam_release!(_unvisited_in_dense_20738, glam_args)
                _unvisited_size_20772 = glam_size(unvisited, 0)
                _unvisited_size_20773 = glam_size(unvisited, 1)
                __unvisited_alt_20735_stored_20774 = glam_dimension_size(_unvisited_alt_20735, 0)
                __unvisited_alt_20735_stored_20775 = glam_dimension_size(_unvisited_alt_20735, 1)
                _unvisited_est_20776 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _unvisited_use_dense_20761 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_20708_alt_20783, _G_stored_20795, _G_stored_20810, _G_stored_20825, _G_stored_20840, _frontier_20708, _frontier_alt_20719, _unvisited_alt_20735, _unvisited_use_dense_20761, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_0dca15e019d246c1a9c385ef9670811a(__unvisited_alt_20735_stored_20774, __unvisited_alt_20735_stored_20775, _unvisited_size_20772, _unvisited_size_20773, __frontier_20708_alt_20783, _G_stored_20795, _G_stored_20810, _G_stored_20825, _G_stored_20840, _frontier_20708, _frontier_alt_20719, _unvisited_alt_20735, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_est_20776, _unvisited_use_dense_20761)
                __unvisited_alt_20735_stored_20774 = glam_release!(__unvisited_alt_20735_stored_20774, glam_args)
                __unvisited_alt_20735_stored_20775 = glam_release!(__unvisited_alt_20735_stored_20775, glam_args)
                _unvisited_est_20776 = glam_release!(_unvisited_est_20776, glam_args)
                _unvisited_size_20772 = glam_release!(_unvisited_size_20772, glam_args)
                _unvisited_size_20773 = glam_release!(_unvisited_size_20773, glam_args)
                if _unvisited_use_dense_20761[]
                    _unvisited_nnz_count_20739 = glam_release!(_unvisited_nnz_count_20739, glam_args)
                    unvisited = glam_release!(unvisited, glam_args)
                    unvisited = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_unvisited_alt_20735, 0), finch_size(_unvisited_alt_20735, 1), ))
                    _unvisited_nnz_count_20739 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    __unvisited_nnz_count_20739_local_23489 = Finch.Scalar{0, Int64}(0)
                    (__frontier_20708_alt_20783, _G_stored_20795, _G_stored_20810, _G_stored_20825, _G_stored_20840, _frontier_20708, _frontier_alt_20719, _unvisited_alt_20735, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_nnz_count_20739, ) = kernel_d521925360ab4cdca2049ffa4f39a4bb(_unvisited_alt_20735, frontier, __frontier_20708_alt_20783, _G_stored_20795, _G_stored_20810, _G_stored_20825, _G_stored_20840, _frontier_20708, _frontier_alt_20719, G, H, W, bc_update, d, nS0, paths, upd, unvisited, _unvisited_nnz_count_20739, __unvisited_nnz_count_20739_local_23489, finch_size(_unvisited_alt_20735, 0), finch_size(_unvisited_alt_20735, 1))
                    __unvisited_nnz_count_20739_local_23489 = glam_release!(__unvisited_nnz_count_20739_local_23489, glam_args)
                    _unvisited_use_dense_20761 = glam_release!(_unvisited_use_dense_20761, glam_args)
                    _unvisited_stored_20777 = glam_nnz(unvisited, _unvisited_nnz_count_20739, 0)
                    _unvisited_stored_20778 = glam_nnz(unvisited, _unvisited_nnz_count_20739, 1)
                    _unvisited_size_20779 = glam_size(unvisited, 0)
                    _unvisited_size_20780 = glam_size(unvisited, 1)
                    _unvisited_use_dense_20761 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _unvisited_to_sparse_20781 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__frontier_20708_alt_20783, _G_stored_20795, _G_stored_20810, _G_stored_20825, _G_stored_20840, _frontier_20708, _frontier_alt_20719, _unvisited_alt_20735, _unvisited_to_sparse_20781, _unvisited_use_dense_20761, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_efd7acd728844af385aff95a4ff80f10(_unvisited_stored_20777, _unvisited_stored_20778, _unvisited_size_20779, _unvisited_size_20780, __frontier_20708_alt_20783, _G_stored_20795, _G_stored_20810, _G_stored_20825, _G_stored_20840, _frontier_20708, _frontier_alt_20719, _unvisited_alt_20735, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_use_dense_20761, _unvisited_to_sparse_20781)
                    _unvisited_size_20779 = glam_release!(_unvisited_size_20779, glam_args)
                    _unvisited_size_20780 = glam_release!(_unvisited_size_20780, glam_args)
                    _unvisited_stored_20777 = glam_release!(_unvisited_stored_20777, glam_args)
                    _unvisited_stored_20778 = glam_release!(_unvisited_stored_20778, glam_args)
                    if _unvisited_to_sparse_20781[]
                        _unvisited_to_sparse_20781 = glam_release!(_unvisited_to_sparse_20781, glam_args)
                        _unvisited_alt_20735 = glam_release!(_unvisited_alt_20735, glam_args)
                        _unvisited_alt_20735 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(unvisited, 0), finch_size(unvisited, 1), ))
                        (__frontier_20708_alt_20783, _G_stored_20795, _G_stored_20810, _G_stored_20825, _G_stored_20840, _frontier_20708, _frontier_alt_20719, _unvisited_alt_20735, _unvisited_use_dense_20761, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_5028f45f238c4f0ca561da291f6cba23(unvisited, __frontier_20708_alt_20783, _G_stored_20795, _G_stored_20810, _G_stored_20825, _G_stored_20840, _frontier_20708, _frontier_alt_20719, _unvisited_use_dense_20761, G, H, W, bc_update, d, frontier, nS0, paths, upd, _unvisited_alt_20735, finch_size(unvisited, 0), finch_size(unvisited, 1))
                    else
                        _unvisited_to_sparse_20781 = glam_release!(_unvisited_to_sparse_20781, glam_args)
                    end
                else
                    (__frontier_20708_alt_20783, _G_stored_20795, _G_stored_20810, _G_stored_20825, _G_stored_20840, _frontier_20708, _frontier_alt_20719, _unvisited_alt_20735, _unvisited_use_dense_20761, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_97aff51fecae4497a4d591bad0f704b0(_unvisited_alt_20735, frontier, __frontier_20708_alt_20783, _G_stored_20795, _G_stored_20810, _G_stored_20825, _G_stored_20840, _frontier_20708, _frontier_alt_20719, _unvisited_use_dense_20761, G, H, W, bc_update, d, nS0, paths, unvisited, upd, finch_size(_unvisited_alt_20735, 0), finch_size(_unvisited_alt_20735, 1))
                end
            end
            _unvisited_in_dense_20738 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__frontier_20708_alt_20783, _G_stored_20795, _G_stored_20810, _G_stored_20825, _G_stored_20840, _frontier_20708, _frontier_alt_20719, _unvisited_alt_20735, _unvisited_in_dense_20738, _unvisited_use_dense_20761, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_a54434a64e2e4097af6c817bd2851aae(_unvisited_use_dense_20761, __frontier_20708_alt_20783, _G_stored_20795, _G_stored_20810, _G_stored_20825, _G_stored_20840, _frontier_20708, _frontier_alt_20719, _unvisited_alt_20735, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_in_dense_20738)
            if _unvisited_use_dense_20761[]
                _unvisited_use_dense_20761 = glam_release!(_unvisited_use_dense_20761, glam_args)
                ___frontier_20708_alt_20783_size_20819 = glam_size(__frontier_20708_alt_20783, 0)
                ___frontier_20708_alt_20783_size_20820 = glam_size(__frontier_20708_alt_20783, 1)
                _frontier_stored_20821 = glam_dimension_size(frontier, 0)
                _unvisited_stored_20822 = glam_nnz(unvisited, _unvisited_nnz_count_20739, 0)
                _frontier_stored_20823 = glam_dimension_size(frontier, 1)
                _G_size_20824 = glam_size(G, 0)
                _unvisited_stored_20826 = glam_nnz(unvisited, _unvisited_nnz_count_20739, 1)
                __frontier_20708_est_20827 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                __frontier_20708_use_dense_20818 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_20708_alt_20783, __frontier_20708_use_dense_20818, _G_stored_20795, _G_stored_20810, _G_stored_20825, _G_stored_20840, _frontier_20708, _frontier_alt_20719, _unvisited_alt_20735, _unvisited_in_dense_20738, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_f99ba2eeb77f4e989f6b8175d839bb79(_frontier_stored_20821, _unvisited_stored_20822, _frontier_stored_20823, _G_size_20824, _G_stored_20825, _unvisited_stored_20826, ___frontier_20708_alt_20783_size_20819, ___frontier_20708_alt_20783_size_20820, __frontier_20708_alt_20783, _G_stored_20795, _G_stored_20810, _G_stored_20840, _frontier_20708, _frontier_alt_20719, _unvisited_alt_20735, _unvisited_in_dense_20738, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_20708_est_20827, __frontier_20708_use_dense_20818)
                ___frontier_20708_alt_20783_size_20819 = glam_release!(___frontier_20708_alt_20783_size_20819, glam_args)
                ___frontier_20708_alt_20783_size_20820 = glam_release!(___frontier_20708_alt_20783_size_20820, glam_args)
                __frontier_20708_est_20827 = glam_release!(__frontier_20708_est_20827, glam_args)
                _G_size_20824 = glam_release!(_G_size_20824, glam_args)
                _frontier_stored_20821 = glam_release!(_frontier_stored_20821, glam_args)
                _frontier_stored_20823 = glam_release!(_frontier_stored_20823, glam_args)
                _unvisited_stored_20822 = glam_release!(_unvisited_stored_20822, glam_args)
                _unvisited_stored_20826 = glam_release!(_unvisited_stored_20826, glam_args)
                if __frontier_20708_use_dense_20818[]
                    ___frontier_20708_alt_20783_nnz_count_20787 = glam_release!(___frontier_20708_alt_20783_nnz_count_20787, glam_args)
                    __frontier_20708_alt_20783 = glam_release!(__frontier_20708_alt_20783, glam_args)
                    __frontier_20708_alt_20783 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(frontier, 0), finch_size(G, 1), ))
                    ___frontier_20708_alt_20783_nnz_count_20787 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    ____frontier_20708_alt_20783_nnz_count_20787_local_23846 = Finch.Scalar{0, Int64}(0)
                    (__frontier_20708_alt_20783, _G_stored_20795, _G_stored_20810, _G_stored_20825, _G_stored_20840, _frontier_20708, _frontier_alt_20719, _unvisited_alt_20735, _unvisited_in_dense_20738, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ___frontier_20708_alt_20783_nnz_count_20787, ) = kernel_62ef7ed6f16e44a2a2cb1b89364314ee(frontier, G, unvisited, _G_stored_20795, _G_stored_20810, _G_stored_20825, _G_stored_20840, _frontier_20708, _frontier_alt_20719, _unvisited_alt_20735, _unvisited_in_dense_20738, H, W, bc_update, d, nS0, paths, upd, __frontier_20708_alt_20783, ___frontier_20708_alt_20783_nnz_count_20787, ____frontier_20708_alt_20783_nnz_count_20787_local_23846, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(G, 1))
                    ____frontier_20708_alt_20783_nnz_count_20787_local_23846 = glam_release!(____frontier_20708_alt_20783_nnz_count_20787_local_23846, glam_args)
                    __frontier_20708_use_dense_20818 = glam_release!(__frontier_20708_use_dense_20818, glam_args)
                    ___frontier_20708_alt_20783_stored_20828 = glam_nnz(__frontier_20708_alt_20783, ___frontier_20708_alt_20783_nnz_count_20787, 0)
                    ___frontier_20708_alt_20783_stored_20829 = glam_nnz(__frontier_20708_alt_20783, ___frontier_20708_alt_20783_nnz_count_20787, 1)
                    ___frontier_20708_alt_20783_size_20830 = glam_size(__frontier_20708_alt_20783, 0)
                    ___frontier_20708_alt_20783_size_20831 = glam_size(__frontier_20708_alt_20783, 1)
                    __frontier_20708_use_dense_20818 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __frontier_20708_to_sparse_20832 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__frontier_20708_alt_20783, __frontier_20708_to_sparse_20832, __frontier_20708_use_dense_20818, _G_stored_20795, _G_stored_20810, _G_stored_20825, _G_stored_20840, _frontier_20708, _frontier_alt_20719, _unvisited_alt_20735, _unvisited_in_dense_20738, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_0fb7d53446e84a8d8bf8415166f2245b(___frontier_20708_alt_20783_stored_20828, ___frontier_20708_alt_20783_stored_20829, ___frontier_20708_alt_20783_size_20830, ___frontier_20708_alt_20783_size_20831, __frontier_20708_alt_20783, _G_stored_20795, _G_stored_20810, _G_stored_20825, _G_stored_20840, _frontier_20708, _frontier_alt_20719, _unvisited_alt_20735, _unvisited_in_dense_20738, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_20708_use_dense_20818, __frontier_20708_to_sparse_20832)
                    ___frontier_20708_alt_20783_size_20830 = glam_release!(___frontier_20708_alt_20783_size_20830, glam_args)
                    ___frontier_20708_alt_20783_size_20831 = glam_release!(___frontier_20708_alt_20783_size_20831, glam_args)
                    ___frontier_20708_alt_20783_stored_20828 = glam_release!(___frontier_20708_alt_20783_stored_20828, glam_args)
                    ___frontier_20708_alt_20783_stored_20829 = glam_release!(___frontier_20708_alt_20783_stored_20829, glam_args)
                    if __frontier_20708_to_sparse_20832[]
                        __frontier_20708_to_sparse_20832 = glam_release!(__frontier_20708_to_sparse_20832, glam_args)
                        _frontier_20708 = glam_release!(_frontier_20708, glam_args)
                        _frontier_20708 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_20708_alt_20783, 0), finch_size(__frontier_20708_alt_20783, 1), ))
                        (__frontier_20708_alt_20783, __frontier_20708_use_dense_20818, _G_stored_20795, _G_stored_20810, _G_stored_20825, _G_stored_20840, _frontier_20708, _frontier_alt_20719, _unvisited_alt_20735, _unvisited_in_dense_20738, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_1de095b0b75d405db081797eecd72741(__frontier_20708_alt_20783, __frontier_20708_use_dense_20818, _G_stored_20795, _G_stored_20810, _G_stored_20825, _G_stored_20840, _frontier_alt_20719, _unvisited_alt_20735, _unvisited_in_dense_20738, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_20708, finch_size(__frontier_20708_alt_20783, 0), finch_size(__frontier_20708_alt_20783, 1))
                    else
                        __frontier_20708_to_sparse_20832 = glam_release!(__frontier_20708_to_sparse_20832, glam_args)
                    end
                else
                    _frontier_20708 = glam_release!(_frontier_20708, glam_args)
                    _frontier_20708 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(frontier, 0), finch_size(G, 1), ))
                    (__frontier_20708_alt_20783, __frontier_20708_use_dense_20818, _G_stored_20795, _G_stored_20810, _G_stored_20825, _G_stored_20840, _frontier_20708, _frontier_alt_20719, _unvisited_alt_20735, _unvisited_in_dense_20738, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_8703abf298e1441abf6184c3d03ba7c0(frontier, G, unvisited, __frontier_20708_alt_20783, __frontier_20708_use_dense_20818, _G_stored_20795, _G_stored_20810, _G_stored_20825, _G_stored_20840, _frontier_alt_20719, _unvisited_alt_20735, _unvisited_in_dense_20738, H, W, bc_update, d, nS0, paths, upd, _frontier_20708, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(G, 1))
                end
                __frontier_20708_in_dense_20786 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_20708_alt_20783, __frontier_20708_in_dense_20786, _G_stored_20795, _G_stored_20810, _G_stored_20825, _G_stored_20840, _frontier_20708, _frontier_alt_20719, _unvisited_alt_20735, _unvisited_in_dense_20738, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_69fe5a86658342419728374b422fdc31(__frontier_20708_use_dense_20818, __frontier_20708_alt_20783, _G_stored_20795, _G_stored_20810, _G_stored_20825, _G_stored_20840, _frontier_20708, _frontier_alt_20719, _unvisited_alt_20735, _unvisited_in_dense_20738, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_20708_in_dense_20786)
                __frontier_20708_use_dense_20818 = glam_release!(__frontier_20708_use_dense_20818, glam_args)
            else
                _unvisited_use_dense_20761 = glam_release!(_unvisited_use_dense_20761, glam_args)
                ___frontier_20708_alt_20783_size_20834 = glam_size(__frontier_20708_alt_20783, 0)
                ___frontier_20708_alt_20783_size_20835 = glam_size(__frontier_20708_alt_20783, 1)
                _frontier_stored_20836 = glam_dimension_size(frontier, 0)
                __unvisited_alt_20735_size_20837 = glam_size(_unvisited_alt_20735, 0)
                _frontier_stored_20838 = glam_dimension_size(frontier, 1)
                _G_size_20839 = glam_size(G, 0)
                __unvisited_alt_20735_stored_20841 = glam_dimension_size(_unvisited_alt_20735, 1)
                __frontier_20708_est_20842 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                __frontier_20708_use_dense_20833 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_20708_alt_20783, __frontier_20708_use_dense_20833, _G_stored_20795, _G_stored_20810, _G_stored_20825, _G_stored_20840, _frontier_20708, _frontier_alt_20719, _unvisited_alt_20735, _unvisited_in_dense_20738, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_e1e1a063f8e94ead8ae2d16e6e5e60b5(_frontier_stored_20836, __unvisited_alt_20735_size_20837, _frontier_stored_20838, _G_size_20839, _G_stored_20840, __unvisited_alt_20735_stored_20841, ___frontier_20708_alt_20783_size_20834, ___frontier_20708_alt_20783_size_20835, __frontier_20708_alt_20783, _G_stored_20795, _G_stored_20810, _G_stored_20825, _frontier_20708, _frontier_alt_20719, _unvisited_alt_20735, _unvisited_in_dense_20738, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_20708_est_20842, __frontier_20708_use_dense_20833)
                ___frontier_20708_alt_20783_size_20834 = glam_release!(___frontier_20708_alt_20783_size_20834, glam_args)
                ___frontier_20708_alt_20783_size_20835 = glam_release!(___frontier_20708_alt_20783_size_20835, glam_args)
                __frontier_20708_est_20842 = glam_release!(__frontier_20708_est_20842, glam_args)
                __unvisited_alt_20735_size_20837 = glam_release!(__unvisited_alt_20735_size_20837, glam_args)
                __unvisited_alt_20735_stored_20841 = glam_release!(__unvisited_alt_20735_stored_20841, glam_args)
                _G_size_20839 = glam_release!(_G_size_20839, glam_args)
                _frontier_stored_20836 = glam_release!(_frontier_stored_20836, glam_args)
                _frontier_stored_20838 = glam_release!(_frontier_stored_20838, glam_args)
                if __frontier_20708_use_dense_20833[]
                    ___frontier_20708_alt_20783_nnz_count_20787 = glam_release!(___frontier_20708_alt_20783_nnz_count_20787, glam_args)
                    __frontier_20708_alt_20783 = glam_release!(__frontier_20708_alt_20783, glam_args)
                    __frontier_20708_alt_20783 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(frontier, 0), finch_size(G, 1), ))
                    ___frontier_20708_alt_20783_nnz_count_20787 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    ____frontier_20708_alt_20783_nnz_count_20787_local_24277 = Finch.Scalar{0, Int64}(0)
                    (__frontier_20708_alt_20783, _G_stored_20795, _G_stored_20810, _G_stored_20825, _G_stored_20840, _frontier_20708, _frontier_alt_20719, _unvisited_alt_20735, _unvisited_in_dense_20738, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ___frontier_20708_alt_20783_nnz_count_20787, ) = kernel_7ef9ca2f52d6490488b5e1da7bef0dc7(frontier, G, _unvisited_alt_20735, _G_stored_20795, _G_stored_20810, _G_stored_20825, _G_stored_20840, _frontier_20708, _frontier_alt_20719, _unvisited_in_dense_20738, H, W, bc_update, d, nS0, paths, unvisited, upd, __frontier_20708_alt_20783, ___frontier_20708_alt_20783_nnz_count_20787, ____frontier_20708_alt_20783_nnz_count_20787_local_24277, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(G, 1))
                    ____frontier_20708_alt_20783_nnz_count_20787_local_24277 = glam_release!(____frontier_20708_alt_20783_nnz_count_20787_local_24277, glam_args)
                    __frontier_20708_use_dense_20833 = glam_release!(__frontier_20708_use_dense_20833, glam_args)
                    ___frontier_20708_alt_20783_stored_20843 = glam_nnz(__frontier_20708_alt_20783, ___frontier_20708_alt_20783_nnz_count_20787, 0)
                    ___frontier_20708_alt_20783_stored_20844 = glam_nnz(__frontier_20708_alt_20783, ___frontier_20708_alt_20783_nnz_count_20787, 1)
                    ___frontier_20708_alt_20783_size_20845 = glam_size(__frontier_20708_alt_20783, 0)
                    ___frontier_20708_alt_20783_size_20846 = glam_size(__frontier_20708_alt_20783, 1)
                    __frontier_20708_use_dense_20833 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __frontier_20708_to_sparse_20847 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__frontier_20708_alt_20783, __frontier_20708_to_sparse_20847, __frontier_20708_use_dense_20833, _G_stored_20795, _G_stored_20810, _G_stored_20825, _G_stored_20840, _frontier_20708, _frontier_alt_20719, _unvisited_alt_20735, _unvisited_in_dense_20738, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_0fb7d53446e84a8d8bf8415166f2245b(___frontier_20708_alt_20783_stored_20843, ___frontier_20708_alt_20783_stored_20844, ___frontier_20708_alt_20783_size_20845, ___frontier_20708_alt_20783_size_20846, __frontier_20708_alt_20783, _G_stored_20795, _G_stored_20810, _G_stored_20825, _G_stored_20840, _frontier_20708, _frontier_alt_20719, _unvisited_alt_20735, _unvisited_in_dense_20738, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_20708_use_dense_20833, __frontier_20708_to_sparse_20847)
                    ___frontier_20708_alt_20783_size_20845 = glam_release!(___frontier_20708_alt_20783_size_20845, glam_args)
                    ___frontier_20708_alt_20783_size_20846 = glam_release!(___frontier_20708_alt_20783_size_20846, glam_args)
                    ___frontier_20708_alt_20783_stored_20843 = glam_release!(___frontier_20708_alt_20783_stored_20843, glam_args)
                    ___frontier_20708_alt_20783_stored_20844 = glam_release!(___frontier_20708_alt_20783_stored_20844, glam_args)
                    if __frontier_20708_to_sparse_20847[]
                        __frontier_20708_to_sparse_20847 = glam_release!(__frontier_20708_to_sparse_20847, glam_args)
                        _frontier_20708 = glam_release!(_frontier_20708, glam_args)
                        _frontier_20708 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_20708_alt_20783, 0), finch_size(__frontier_20708_alt_20783, 1), ))
                        (__frontier_20708_alt_20783, __frontier_20708_use_dense_20833, _G_stored_20795, _G_stored_20810, _G_stored_20825, _G_stored_20840, _frontier_20708, _frontier_alt_20719, _unvisited_alt_20735, _unvisited_in_dense_20738, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_1de095b0b75d405db081797eecd72741(__frontier_20708_alt_20783, __frontier_20708_use_dense_20833, _G_stored_20795, _G_stored_20810, _G_stored_20825, _G_stored_20840, _frontier_alt_20719, _unvisited_alt_20735, _unvisited_in_dense_20738, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_20708, finch_size(__frontier_20708_alt_20783, 0), finch_size(__frontier_20708_alt_20783, 1))
                    else
                        __frontier_20708_to_sparse_20847 = glam_release!(__frontier_20708_to_sparse_20847, glam_args)
                    end
                else
                    _frontier_20708 = glam_release!(_frontier_20708, glam_args)
                    _frontier_20708 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(frontier, 0), finch_size(G, 1), ))
                    (__frontier_20708_alt_20783, __frontier_20708_use_dense_20833, _G_stored_20795, _G_stored_20810, _G_stored_20825, _G_stored_20840, _frontier_20708, _frontier_alt_20719, _unvisited_alt_20735, _unvisited_in_dense_20738, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_7dde75208f734f4e99c514bb10046072(frontier, G, _unvisited_alt_20735, __frontier_20708_alt_20783, __frontier_20708_use_dense_20833, _G_stored_20795, _G_stored_20810, _G_stored_20825, _G_stored_20840, _frontier_alt_20719, _unvisited_in_dense_20738, H, W, bc_update, d, nS0, paths, unvisited, upd, _frontier_20708, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(G, 1))
                end
                __frontier_20708_in_dense_20786 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_20708_alt_20783, __frontier_20708_in_dense_20786, _G_stored_20795, _G_stored_20810, _G_stored_20825, _G_stored_20840, _frontier_20708, _frontier_alt_20719, _unvisited_alt_20735, _unvisited_in_dense_20738, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_69fe5a86658342419728374b422fdc31(__frontier_20708_use_dense_20833, __frontier_20708_alt_20783, _G_stored_20795, _G_stored_20810, _G_stored_20825, _G_stored_20840, _frontier_20708, _frontier_alt_20719, _unvisited_alt_20735, _unvisited_in_dense_20738, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_20708_in_dense_20786)
                __frontier_20708_use_dense_20833 = glam_release!(__frontier_20708_use_dense_20833, glam_args)
            end
        end
        __frontier_alt_20719_size_20725 = glam_size(_frontier_alt_20719, 0)
        __frontier_alt_20719_size_20726 = glam_size(_frontier_alt_20719, 1)
        if __frontier_20708_in_dense_20786[]
            __frontier_20708_stored_20727 = glam_nnz(__frontier_20708_alt_20783, ___frontier_20708_alt_20783_nnz_count_20787, 0)
            __frontier_20708_stored_20728 = glam_nnz(__frontier_20708_alt_20783, ___frontier_20708_alt_20783_nnz_count_20787, 1)
            _frontier_est_20729 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _frontier_use_dense_20724 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__frontier_20708_alt_20783, __frontier_20708_in_dense_20786, _G_stored_20795, _G_stored_20810, _G_stored_20825, _G_stored_20840, _frontier_20708, _frontier_alt_20719, _frontier_use_dense_20724, _unvisited_alt_20735, _unvisited_in_dense_20738, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_02bc1937da79451da65cd9f4caf024a6(__frontier_20708_stored_20727, __frontier_20708_stored_20728, __frontier_alt_20719_size_20725, __frontier_alt_20719_size_20726, __frontier_20708_alt_20783, __frontier_20708_in_dense_20786, _G_stored_20795, _G_stored_20810, _G_stored_20825, _G_stored_20840, _frontier_20708, _frontier_alt_20719, _unvisited_alt_20735, _unvisited_in_dense_20738, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_est_20729, _frontier_use_dense_20724)
            __frontier_20708_stored_20727 = glam_release!(__frontier_20708_stored_20727, glam_args)
            __frontier_20708_stored_20728 = glam_release!(__frontier_20708_stored_20728, glam_args)
            __frontier_alt_20719_size_20725 = glam_release!(__frontier_alt_20719_size_20725, glam_args)
            __frontier_alt_20719_size_20726 = glam_release!(__frontier_alt_20719_size_20726, glam_args)
            _frontier_est_20729 = glam_release!(_frontier_est_20729, glam_args)
            if _frontier_use_dense_20724[]
                _frontier_alt_20719 = glam_release!(_frontier_alt_20719, glam_args)
                _frontier_alt_20719 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__frontier_20708_alt_20783, 0), finch_size(__frontier_20708_alt_20783, 1), ))
                __frontier_alt_20719_nnz_count_20723 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                ___frontier_alt_20719_nnz_count_20723_local_24772 = Finch.Scalar{0, Int64}(0)
                (__frontier_20708_alt_20783, __frontier_20708_in_dense_20786, _G_stored_20795, _G_stored_20810, _G_stored_20825, _G_stored_20840, _frontier_20708, _frontier_alt_20719, _unvisited_alt_20735, _unvisited_in_dense_20738, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_alt_20719_nnz_count_20723, ) = kernel_8252189844ff4181a72c636b1c9c5d54(__frontier_20708_alt_20783, __frontier_20708_in_dense_20786, _G_stored_20795, _G_stored_20810, _G_stored_20825, _G_stored_20840, _frontier_20708, _unvisited_alt_20735, _unvisited_in_dense_20738, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_alt_20719, __frontier_alt_20719_nnz_count_20723, ___frontier_alt_20719_nnz_count_20723_local_24772, finch_size(__frontier_20708_alt_20783, 0), finch_size(__frontier_20708_alt_20783, 1))
                ___frontier_alt_20719_nnz_count_20723_local_24772 = glam_release!(___frontier_alt_20719_nnz_count_20723_local_24772, glam_args)
                _frontier_use_dense_20724 = glam_release!(_frontier_use_dense_20724, glam_args)
                __frontier_alt_20719_stored_20730 = glam_nnz(_frontier_alt_20719, __frontier_alt_20719_nnz_count_20723, 0)
                __frontier_alt_20719_stored_20731 = glam_nnz(_frontier_alt_20719, __frontier_alt_20719_nnz_count_20723, 1)
                __frontier_alt_20719_nnz_count_20723 = glam_release!(__frontier_alt_20719_nnz_count_20723, glam_args)
                __frontier_alt_20719_size_20732 = glam_size(_frontier_alt_20719, 0)
                __frontier_alt_20719_size_20733 = glam_size(_frontier_alt_20719, 1)
                _frontier_use_dense_20724 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _frontier_to_sparse_20734 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_20708_alt_20783, __frontier_20708_in_dense_20786, _G_stored_20795, _G_stored_20810, _G_stored_20825, _G_stored_20840, _frontier_20708, _frontier_alt_20719, _frontier_to_sparse_20734, _frontier_use_dense_20724, _unvisited_alt_20735, _unvisited_in_dense_20738, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_44f60d3339554003aef7874be804da4c(__frontier_alt_20719_stored_20730, __frontier_alt_20719_stored_20731, __frontier_alt_20719_size_20732, __frontier_alt_20719_size_20733, __frontier_20708_alt_20783, __frontier_20708_in_dense_20786, _G_stored_20795, _G_stored_20810, _G_stored_20825, _G_stored_20840, _frontier_20708, _frontier_alt_20719, _unvisited_alt_20735, _unvisited_in_dense_20738, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_use_dense_20724, _frontier_to_sparse_20734)
                __frontier_alt_20719_size_20732 = glam_release!(__frontier_alt_20719_size_20732, glam_args)
                __frontier_alt_20719_size_20733 = glam_release!(__frontier_alt_20719_size_20733, glam_args)
                __frontier_alt_20719_stored_20730 = glam_release!(__frontier_alt_20719_stored_20730, glam_args)
                __frontier_alt_20719_stored_20731 = glam_release!(__frontier_alt_20719_stored_20731, glam_args)
                if _frontier_to_sparse_20734[]
                    _frontier_to_sparse_20734 = glam_release!(_frontier_to_sparse_20734, glam_args)
                    frontier = glam_release!(frontier, glam_args)
                    frontier = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_20708_alt_20783, 0), finch_size(__frontier_20708_alt_20783, 1), ))
                    (__frontier_20708_alt_20783, __frontier_20708_in_dense_20786, _G_stored_20795, _G_stored_20810, _G_stored_20825, _G_stored_20840, _frontier_20708, _frontier_alt_20719, _frontier_use_dense_20724, _unvisited_alt_20735, _unvisited_in_dense_20738, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_77371483a69b4cd49d1fe81dac9f930b(__frontier_20708_alt_20783, __frontier_20708_in_dense_20786, _G_stored_20795, _G_stored_20810, _G_stored_20825, _G_stored_20840, _frontier_20708, _frontier_alt_20719, _frontier_use_dense_20724, _unvisited_alt_20735, _unvisited_in_dense_20738, G, H, W, bc_update, d, nS0, paths, unvisited, upd, frontier, finch_size(__frontier_20708_alt_20783, 0), finch_size(__frontier_20708_alt_20783, 1))
                else
                    _frontier_to_sparse_20734 = glam_release!(_frontier_to_sparse_20734, glam_args)
                end
            else
                frontier = glam_release!(frontier, glam_args)
                frontier = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_20708_alt_20783, 0), finch_size(__frontier_20708_alt_20783, 1), ))
                (__frontier_20708_alt_20783, __frontier_20708_in_dense_20786, _G_stored_20795, _G_stored_20810, _G_stored_20825, _G_stored_20840, _frontier_20708, _frontier_alt_20719, _frontier_use_dense_20724, _unvisited_alt_20735, _unvisited_in_dense_20738, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_77371483a69b4cd49d1fe81dac9f930b(__frontier_20708_alt_20783, __frontier_20708_in_dense_20786, _G_stored_20795, _G_stored_20810, _G_stored_20825, _G_stored_20840, _frontier_20708, _frontier_alt_20719, _frontier_use_dense_20724, _unvisited_alt_20735, _unvisited_in_dense_20738, G, H, W, bc_update, d, nS0, paths, unvisited, upd, frontier, finch_size(__frontier_20708_alt_20783, 0), finch_size(__frontier_20708_alt_20783, 1))
            end
        else
            __frontier_20708_stored_20727 = glam_dimension_size(_frontier_20708, 0)
            __frontier_20708_stored_20728 = glam_dimension_size(_frontier_20708, 1)
            _frontier_est_20729 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _frontier_use_dense_20724 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__frontier_20708_alt_20783, __frontier_20708_in_dense_20786, _G_stored_20795, _G_stored_20810, _G_stored_20825, _G_stored_20840, _frontier_20708, _frontier_alt_20719, _frontier_use_dense_20724, _unvisited_alt_20735, _unvisited_in_dense_20738, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_02bc1937da79451da65cd9f4caf024a6(__frontier_20708_stored_20727, __frontier_20708_stored_20728, __frontier_alt_20719_size_20725, __frontier_alt_20719_size_20726, __frontier_20708_alt_20783, __frontier_20708_in_dense_20786, _G_stored_20795, _G_stored_20810, _G_stored_20825, _G_stored_20840, _frontier_20708, _frontier_alt_20719, _unvisited_alt_20735, _unvisited_in_dense_20738, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_est_20729, _frontier_use_dense_20724)
            __frontier_20708_stored_20727 = glam_release!(__frontier_20708_stored_20727, glam_args)
            __frontier_20708_stored_20728 = glam_release!(__frontier_20708_stored_20728, glam_args)
            __frontier_alt_20719_size_20725 = glam_release!(__frontier_alt_20719_size_20725, glam_args)
            __frontier_alt_20719_size_20726 = glam_release!(__frontier_alt_20719_size_20726, glam_args)
            _frontier_est_20729 = glam_release!(_frontier_est_20729, glam_args)
            if _frontier_use_dense_20724[]
                _frontier_alt_20719 = glam_release!(_frontier_alt_20719, glam_args)
                _frontier_alt_20719 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_frontier_20708, 0), finch_size(_frontier_20708, 1), ))
                __frontier_alt_20719_nnz_count_20723 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                ___frontier_alt_20719_nnz_count_20723_local_25136 = Finch.Scalar{0, Int64}(0)
                (__frontier_20708_alt_20783, __frontier_20708_in_dense_20786, _G_stored_20795, _G_stored_20810, _G_stored_20825, _G_stored_20840, _frontier_20708, _frontier_alt_20719, _unvisited_alt_20735, _unvisited_in_dense_20738, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_alt_20719_nnz_count_20723, ) = kernel_3ccbd243489a49b4b619d6cd15f4df76(_frontier_20708, __frontier_20708_alt_20783, __frontier_20708_in_dense_20786, _G_stored_20795, _G_stored_20810, _G_stored_20825, _G_stored_20840, _unvisited_alt_20735, _unvisited_in_dense_20738, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_alt_20719, __frontier_alt_20719_nnz_count_20723, ___frontier_alt_20719_nnz_count_20723_local_25136, finch_size(_frontier_20708, 0), finch_size(_frontier_20708, 1))
                ___frontier_alt_20719_nnz_count_20723_local_25136 = glam_release!(___frontier_alt_20719_nnz_count_20723_local_25136, glam_args)
                _frontier_use_dense_20724 = glam_release!(_frontier_use_dense_20724, glam_args)
                __frontier_alt_20719_stored_20730 = glam_nnz(_frontier_alt_20719, __frontier_alt_20719_nnz_count_20723, 0)
                __frontier_alt_20719_stored_20731 = glam_nnz(_frontier_alt_20719, __frontier_alt_20719_nnz_count_20723, 1)
                __frontier_alt_20719_nnz_count_20723 = glam_release!(__frontier_alt_20719_nnz_count_20723, glam_args)
                __frontier_alt_20719_size_20732 = glam_size(_frontier_alt_20719, 0)
                __frontier_alt_20719_size_20733 = glam_size(_frontier_alt_20719, 1)
                _frontier_use_dense_20724 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _frontier_to_sparse_20734 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_20708_alt_20783, __frontier_20708_in_dense_20786, _G_stored_20795, _G_stored_20810, _G_stored_20825, _G_stored_20840, _frontier_20708, _frontier_alt_20719, _frontier_to_sparse_20734, _frontier_use_dense_20724, _unvisited_alt_20735, _unvisited_in_dense_20738, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_44f60d3339554003aef7874be804da4c(__frontier_alt_20719_stored_20730, __frontier_alt_20719_stored_20731, __frontier_alt_20719_size_20732, __frontier_alt_20719_size_20733, __frontier_20708_alt_20783, __frontier_20708_in_dense_20786, _G_stored_20795, _G_stored_20810, _G_stored_20825, _G_stored_20840, _frontier_20708, _frontier_alt_20719, _unvisited_alt_20735, _unvisited_in_dense_20738, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_use_dense_20724, _frontier_to_sparse_20734)
                __frontier_alt_20719_size_20732 = glam_release!(__frontier_alt_20719_size_20732, glam_args)
                __frontier_alt_20719_size_20733 = glam_release!(__frontier_alt_20719_size_20733, glam_args)
                __frontier_alt_20719_stored_20730 = glam_release!(__frontier_alt_20719_stored_20730, glam_args)
                __frontier_alt_20719_stored_20731 = glam_release!(__frontier_alt_20719_stored_20731, glam_args)
                if _frontier_to_sparse_20734[]
                    _frontier_to_sparse_20734 = glam_release!(_frontier_to_sparse_20734, glam_args)
                    frontier = glam_release!(frontier, glam_args)
                    frontier = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_frontier_alt_20719, 0), finch_size(_frontier_alt_20719, 1), ))
                    (__frontier_20708_alt_20783, __frontier_20708_in_dense_20786, _G_stored_20795, _G_stored_20810, _G_stored_20825, _G_stored_20840, _frontier_20708, _frontier_alt_20719, _frontier_use_dense_20724, _unvisited_alt_20735, _unvisited_in_dense_20738, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_74c5ccc2dd2a4f618a08f3a8a59d8365(_frontier_alt_20719, __frontier_20708_alt_20783, __frontier_20708_in_dense_20786, _G_stored_20795, _G_stored_20810, _G_stored_20825, _G_stored_20840, _frontier_20708, _frontier_use_dense_20724, _unvisited_alt_20735, _unvisited_in_dense_20738, G, H, W, bc_update, d, nS0, paths, unvisited, upd, frontier, finch_size(_frontier_alt_20719, 0), finch_size(_frontier_alt_20719, 1))
                else
                    _frontier_to_sparse_20734 = glam_release!(_frontier_to_sparse_20734, glam_args)
                end
            else
                frontier = glam_release!(frontier, glam_args)
                frontier = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_frontier_20708, 0), finch_size(_frontier_20708, 1), ))
                (__frontier_20708_alt_20783, __frontier_20708_in_dense_20786, _G_stored_20795, _G_stored_20810, _G_stored_20825, _G_stored_20840, _frontier_20708, _frontier_alt_20719, _frontier_use_dense_20724, _unvisited_alt_20735, _unvisited_in_dense_20738, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_e573ab1f9aba4833b6bc689ef9d5b06e(_frontier_20708, __frontier_20708_alt_20783, __frontier_20708_in_dense_20786, _G_stored_20795, _G_stored_20810, _G_stored_20825, _G_stored_20840, _frontier_alt_20719, _frontier_use_dense_20724, _unvisited_alt_20735, _unvisited_in_dense_20738, G, H, W, bc_update, d, nS0, paths, unvisited, upd, frontier, finch_size(_frontier_20708, 0), finch_size(_frontier_20708, 1))
            end
        end
        _frontier_in_dense_20722 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (__frontier_20708_alt_20783, __frontier_20708_in_dense_20786, _G_stored_20795, _G_stored_20810, _G_stored_20825, _G_stored_20840, _frontier_20708, _frontier_alt_20719, _frontier_in_dense_20722, _frontier_use_dense_20724, _unvisited_alt_20735, _unvisited_in_dense_20738, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_991d8a03de96468f9b4949c9403d9a77(_frontier_use_dense_20724, __frontier_20708_alt_20783, __frontier_20708_in_dense_20786, _G_stored_20795, _G_stored_20810, _G_stored_20825, _G_stored_20840, _frontier_20708, _frontier_alt_20719, _unvisited_alt_20735, _unvisited_in_dense_20738, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_in_dense_20722)
        if _frontier_use_dense_20724[]
            _frontier_use_dense_20724 = glam_release!(_frontier_use_dense_20724, glam_args)
            nonempty = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            _nonempty_local_25425 = Finch.Scalar{false, Bool}(false)
            (__frontier_20708_alt_20783, __frontier_20708_in_dense_20786, _G_stored_20795, _G_stored_20810, _G_stored_20825, _G_stored_20840, _frontier_20708, _frontier_alt_20719, _frontier_in_dense_20722, _unvisited_alt_20735, _unvisited_in_dense_20738, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, ) = kernel_8dfe62b515664548bfb9bacb82ebcb12(_frontier_alt_20719, __frontier_20708_alt_20783, __frontier_20708_in_dense_20786, _G_stored_20795, _G_stored_20810, _G_stored_20825, _G_stored_20840, _frontier_20708, _frontier_in_dense_20722, _unvisited_alt_20735, _unvisited_in_dense_20738, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, nonempty, _nonempty_local_25425, finch_size(_frontier_alt_20719, 0), finch_size(_frontier_alt_20719, 1))
            _nonempty_local_25425 = glam_release!(_nonempty_local_25425, glam_args)
        else
            _frontier_use_dense_20724 = glam_release!(_frontier_use_dense_20724, glam_args)
            nonempty = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            _nonempty_local_25499 = Finch.Scalar{false, Bool}(false)
            (__frontier_20708_alt_20783, __frontier_20708_in_dense_20786, _G_stored_20795, _G_stored_20810, _G_stored_20825, _G_stored_20840, _frontier_20708, _frontier_alt_20719, _frontier_in_dense_20722, _unvisited_alt_20735, _unvisited_in_dense_20738, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, ) = kernel_0e3dcfd7ef704681bb7db7faf793618b(frontier, __frontier_20708_alt_20783, __frontier_20708_in_dense_20786, _G_stored_20795, _G_stored_20810, _G_stored_20825, _G_stored_20840, _frontier_20708, _frontier_alt_20719, _frontier_in_dense_20722, _unvisited_alt_20735, _unvisited_in_dense_20738, G, H, W, bc_update, d, nS0, paths, unvisited, upd, nonempty, _nonempty_local_25499, finch_size(frontier, 0), finch_size(frontier, 1))
            _nonempty_local_25499 = glam_release!(_nonempty_local_25499, glam_args)
        end
    end
    nonempty = glam_release!(nonempty, glam_args)
    ___frontier_20708_alt_20783_nnz_count_20787 = glam_release!(___frontier_20708_alt_20783_nnz_count_20787, glam_args)
    __frontier_20708_alt_20783 = glam_release!(__frontier_20708_alt_20783, glam_args)
    _G_stored_20795 = glam_release!(_G_stored_20795, glam_args)
    _G_stored_20810 = glam_release!(_G_stored_20810, glam_args)
    _G_stored_20825 = glam_release!(_G_stored_20825, glam_args)
    _G_stored_20840 = glam_release!(_G_stored_20840, glam_args)
    _frontier_20708 = glam_release!(_frontier_20708, glam_args)
    _frontier_alt_20719 = glam_release!(_frontier_alt_20719, glam_args)
    _unvisited_alt_20735 = glam_release!(_unvisited_alt_20735, glam_args)
    _unvisited_nnz_count_20739 = glam_release!(_unvisited_nnz_count_20739, glam_args)
    frontier = glam_release!(frontier, glam_args)
    unvisited = glam_release!(unvisited, glam_args)
    if _frontier_in_dense_20722[]
        _frontier_in_dense_20722 = glam_release!(_frontier_in_dense_20722, glam_args)
    else
        _frontier_in_dense_20722 = glam_release!(_frontier_in_dense_20722, glam_args)
    end
    _unvisited_in_alt_20782 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (__frontier_20708_in_dense_20786, _unvisited_in_alt_20782, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_1ada8f94e09a485fa6acfebb1cb6cb82(_unvisited_in_dense_20738, __frontier_20708_in_dense_20786, G, H, W, bc_update, d, nS0, paths, upd, _unvisited_in_alt_20782)
    _unvisited_in_dense_20738 = glam_release!(_unvisited_in_dense_20738, glam_args)
    if _unvisited_in_alt_20782[]
        _unvisited_in_alt_20782 = glam_release!(_unvisited_in_alt_20782, glam_args)
    else
        _unvisited_in_alt_20782 = glam_release!(_unvisited_in_alt_20782, glam_args)
    end
    if __frontier_20708_in_dense_20786[]
        __frontier_20708_in_dense_20786 = glam_release!(__frontier_20708_in_dense_20786, glam_args)
    else
        __frontier_20708_in_dense_20786 = glam_release!(__frontier_20708_in_dense_20786, glam_args)
    end
    _condition_20716 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (_condition_20716, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_a76ac3b671e74a728be75af14b4d8c02(bc_update, d, G, H, W, nS0, paths, upd, _condition_20716, finch_size(bc_update, 0), finch_size(bc_update, 1))
    _init_arg_20849 = glam_size(W, 0)
    _init_arg_20850 = glam_size(W, 1)
    _W_alt_20848 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(_init_arg_20849[]) * Int(_init_arg_20850[]))), Int(_init_arg_20850[])), Int(_init_arg_20849[])))
    _init_arg_20849 = glam_release!(_init_arg_20849, glam_args)
    _init_arg_20850 = glam_release!(_init_arg_20850, glam_args)
    __W_alt_20848_nnz_count_20852 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
    __W_alt_20848_nnz_count_20852 = glam_release!(__W_alt_20848_nnz_count_20852, glam_args)
    _W_in_dense_20851 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (_W_alt_20848, _W_in_dense_20851, _condition_20716, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_df8c7878cdb14264b50eaca104417022(_W_alt_20848, _condition_20716, G, H, W, bc_update, d, nS0, paths, upd, _W_in_dense_20851)
    _init_arg_20865 = glam_size(upd, 0)
    _init_arg_20866 = glam_size(upd, 1)
    _upd_alt_20864 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(_init_arg_20865[]) * Int(_init_arg_20866[]))), Int(_init_arg_20866[])), Int(_init_arg_20865[])))
    _init_arg_20865 = glam_release!(_init_arg_20865, glam_args)
    _init_arg_20866 = glam_release!(_init_arg_20866, glam_args)
    __upd_alt_20864_nnz_count_20868 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
    __upd_alt_20864_nnz_count_20868 = glam_release!(__upd_alt_20864_nnz_count_20868, glam_args)
    _upd_in_dense_20867 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (_W_alt_20848, _W_in_dense_20851, _condition_20716, _upd_alt_20864, _upd_in_dense_20867, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_6cb4ff19f67c4b4caf650b972e9c35c4(_W_alt_20848, _W_in_dense_20851, _condition_20716, _upd_alt_20864, G, H, W, bc_update, d, nS0, paths, upd, _upd_in_dense_20867)
    while _condition_20716[]
        _condition_20716 = glam_release!(_condition_20716, glam_args)
        _H_size_20703 = glam_size(H, 1)
        _W_in_dense_20851 = glam_release!(_W_in_dense_20851, glam_args)
        _upd_in_dense_20867 = glam_release!(_upd_in_dense_20867, glam_args)
        _H_size_20704 = glam_size(H, 2)
        _H_slice_20702 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, fill(Bool(false), 0)), Int(_H_size_20704[]), Finch.PlusOneVector(zeros(Int64, Int(_H_size_20703[]) + 1)), Finch.PlusOneVector(Int64[])), Int(_H_size_20703[])))
        _init_arg_20717 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        __init_arg_20717_local_25699 = Finch.Scalar{0, Int64}(0)
        (_H_size_20703, _H_size_20704, _H_slice_20702, _W_alt_20848, _upd_alt_20864, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_322c6cdc0e314c358f652feb24dbcbaf(d, _H_slice_20702, H, _H_size_20703, _H_size_20704, _W_alt_20848, _upd_alt_20864, G, W, bc_update, nS0, paths, upd, _init_arg_20717, __init_arg_20717_local_25699, finch_size(H, 1), finch_size(H, 2))
        __init_arg_20717_local_25699 = glam_release!(__init_arg_20717_local_25699, glam_args)
        _init_arg_20717 = glam_release!(_init_arg_20717, glam_args)
        __W_alt_20848_size_20854 = glam_size(_W_alt_20848, 0)
        __W_alt_20848_size_20855 = glam_size(_W_alt_20848, 1)
        __H_slice_20702_stored_20856 = glam_dimension_size(_H_slice_20702, 0)
        __H_slice_20702_stored_20857 = glam_dimension_size(_H_slice_20702, 1)
        _W_est_20858 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        _W_use_dense_20853 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (_H_size_20703, _H_size_20704, _H_slice_20702, _W_alt_20848, _W_use_dense_20853, _upd_alt_20864, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_8b224c916b0241abb920c0f01f93904b(__H_slice_20702_stored_20856, __H_slice_20702_stored_20857, __W_alt_20848_size_20854, __W_alt_20848_size_20855, _H_size_20703, _H_size_20704, _H_slice_20702, _W_alt_20848, _upd_alt_20864, G, H, W, bc_update, d, nS0, paths, upd, _W_est_20858, _W_use_dense_20853)
        __H_slice_20702_stored_20856 = glam_release!(__H_slice_20702_stored_20856, glam_args)
        __H_slice_20702_stored_20857 = glam_release!(__H_slice_20702_stored_20857, glam_args)
        __W_alt_20848_size_20854 = glam_release!(__W_alt_20848_size_20854, glam_args)
        __W_alt_20848_size_20855 = glam_release!(__W_alt_20848_size_20855, glam_args)
        _W_est_20858 = glam_release!(_W_est_20858, glam_args)
        if _W_use_dense_20853[]
            _W_alt_20848 = glam_release!(_W_alt_20848, glam_args)
            _W_alt_20848 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_H_slice_20702, 0), finch_size(_H_slice_20702, 1), ))
            __W_alt_20848_nnz_count_20852 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            ___W_alt_20848_nnz_count_20852_local_25808 = Finch.Scalar{0, Int64}(0)
            (_H_size_20703, _H_size_20704, _W_alt_20848, _upd_alt_20864, G, H, W, bc_update, d, nS0, paths, upd, __W_alt_20848_nnz_count_20852, ) = kernel_e1ab8425d6a24decaed7b5302152cdc3(_H_slice_20702, bc_update, paths, _H_size_20703, _H_size_20704, _upd_alt_20864, G, H, W, d, nS0, upd, _W_alt_20848, __W_alt_20848_nnz_count_20852, ___W_alt_20848_nnz_count_20852_local_25808, finch_size(_H_slice_20702, 0), finch_size(_H_slice_20702, 1))
            ___W_alt_20848_nnz_count_20852_local_25808 = glam_release!(___W_alt_20848_nnz_count_20852_local_25808, glam_args)
            _H_slice_20702 = glam_release!(_H_slice_20702, glam_args)
            _W_use_dense_20853 = glam_release!(_W_use_dense_20853, glam_args)
            __W_alt_20848_stored_20859 = glam_nnz(_W_alt_20848, __W_alt_20848_nnz_count_20852, 0)
            __W_alt_20848_stored_20860 = glam_nnz(_W_alt_20848, __W_alt_20848_nnz_count_20852, 1)
            __W_alt_20848_nnz_count_20852 = glam_release!(__W_alt_20848_nnz_count_20852, glam_args)
            __W_alt_20848_size_20861 = glam_size(_W_alt_20848, 0)
            __W_alt_20848_size_20862 = glam_size(_W_alt_20848, 1)
            _W_use_dense_20853 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            _W_to_sparse_20863 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_H_size_20703, _H_size_20704, _W_alt_20848, _W_to_sparse_20863, _W_use_dense_20853, _upd_alt_20864, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_06527819e76441d5851e167bdd6be190(__W_alt_20848_stored_20859, __W_alt_20848_stored_20860, __W_alt_20848_size_20861, __W_alt_20848_size_20862, _H_size_20703, _H_size_20704, _W_alt_20848, _upd_alt_20864, G, H, W, bc_update, d, nS0, paths, upd, _W_use_dense_20853, _W_to_sparse_20863)
            __W_alt_20848_size_20861 = glam_release!(__W_alt_20848_size_20861, glam_args)
            __W_alt_20848_size_20862 = glam_release!(__W_alt_20848_size_20862, glam_args)
            __W_alt_20848_stored_20859 = glam_release!(__W_alt_20848_stored_20859, glam_args)
            __W_alt_20848_stored_20860 = glam_release!(__W_alt_20848_stored_20860, glam_args)
            if _W_to_sparse_20863[]
                _W_to_sparse_20863 = glam_release!(_W_to_sparse_20863, glam_args)
                W = glam_release!(W, glam_args)
                W = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_W_alt_20848, 0), finch_size(_W_alt_20848, 1), ))
                (_H_size_20703, _H_size_20704, _W_alt_20848, _W_use_dense_20853, _upd_alt_20864, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_894abe43bc3f4809ae30af710ab69eea(_W_alt_20848, _H_size_20703, _H_size_20704, _W_use_dense_20853, _upd_alt_20864, G, H, bc_update, d, nS0, paths, upd, W, finch_size(_W_alt_20848, 0), finch_size(_W_alt_20848, 1))
            else
                _W_to_sparse_20863 = glam_release!(_W_to_sparse_20863, glam_args)
            end
        else
            W = glam_release!(W, glam_args)
            W = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_H_slice_20702, 0), finch_size(_H_slice_20702, 1), ))
            (_H_size_20703, _H_size_20704, _W_alt_20848, _W_use_dense_20853, _upd_alt_20864, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_f100664fcda248049a53082fd24660ea(_H_slice_20702, bc_update, paths, _H_size_20703, _H_size_20704, _W_alt_20848, _W_use_dense_20853, _upd_alt_20864, G, H, d, nS0, upd, W, finch_size(_H_slice_20702, 0), finch_size(_H_slice_20702, 1))
            _H_slice_20702 = glam_release!(_H_slice_20702, glam_args)
        end
        _W_in_dense_20851 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (_H_size_20703, _H_size_20704, _W_alt_20848, _W_in_dense_20851, _W_use_dense_20853, _upd_alt_20864, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_fb27f0d29c084c7dab6c3faf332a6554(_W_use_dense_20853, _H_size_20703, _H_size_20704, _W_alt_20848, _upd_alt_20864, G, H, W, bc_update, d, nS0, paths, upd, _W_in_dense_20851)
        _H_slice_20705 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, fill(Bool(false), 0)), Int(_H_size_20704[]), Finch.PlusOneVector(zeros(Int64, Int(_H_size_20703[]) + 1)), Finch.PlusOneVector(Int64[])), Int(_H_size_20703[])))
        _H_size_20703 = glam_release!(_H_size_20703, glam_args)
        _H_size_20704 = glam_release!(_H_size_20704, glam_args)
        _init_arg_20718 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        __init_arg_20718_local_26052 = Finch.Scalar{0, Int64}(0)
        (_H_slice_20705, _W_alt_20848, _W_in_dense_20851, _W_use_dense_20853, _upd_alt_20864, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_4e1b899ad2324c19a4f451a978b992e6(d, _H_slice_20705, H, _W_alt_20848, _W_in_dense_20851, _W_use_dense_20853, _upd_alt_20864, G, W, bc_update, nS0, paths, upd, _init_arg_20718, __init_arg_20718_local_26052, finch_size(H, 1), finch_size(H, 2))
        __init_arg_20718_local_26052 = glam_release!(__init_arg_20718_local_26052, glam_args)
        _init_arg_20718 = glam_release!(_init_arg_20718, glam_args)
        if _W_use_dense_20853[]
            _W_use_dense_20853 = glam_release!(_W_use_dense_20853, glam_args)
            __upd_alt_20864_size_20870 = glam_size(_upd_alt_20864, 0)
            __upd_alt_20864_size_20871 = glam_size(_upd_alt_20864, 1)
            __H_slice_20705_stored_20872 = glam_dimension_size(_H_slice_20705, 0)
            __H_slice_20705_stored_20873 = glam_dimension_size(_H_slice_20705, 1)
            _upd_est_20874 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _upd_use_dense_20869 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_H_slice_20705, _W_alt_20848, _W_in_dense_20851, _upd_alt_20864, _upd_use_dense_20869, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_fb85961553d142eba7215427bc9539e8(__H_slice_20705_stored_20872, __H_slice_20705_stored_20873, __upd_alt_20864_size_20870, __upd_alt_20864_size_20871, _H_slice_20705, _W_alt_20848, _W_in_dense_20851, _upd_alt_20864, G, H, W, bc_update, d, nS0, paths, upd, _upd_est_20874, _upd_use_dense_20869)
            __H_slice_20705_stored_20872 = glam_release!(__H_slice_20705_stored_20872, glam_args)
            __H_slice_20705_stored_20873 = glam_release!(__H_slice_20705_stored_20873, glam_args)
            __upd_alt_20864_size_20870 = glam_release!(__upd_alt_20864_size_20870, glam_args)
            __upd_alt_20864_size_20871 = glam_release!(__upd_alt_20864_size_20871, glam_args)
            _upd_est_20874 = glam_release!(_upd_est_20874, glam_args)
            if _upd_use_dense_20869[]
                _upd_alt_20864 = glam_release!(_upd_alt_20864, glam_args)
                _upd_alt_20864 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_H_slice_20705, 0), finch_size(_H_slice_20705, 1), ))
                __upd_alt_20864_nnz_count_20868 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                ___upd_alt_20864_nnz_count_20868_local_26160 = Finch.Scalar{0, Int64}(0)
                (_W_alt_20848, _W_in_dense_20851, _upd_alt_20864, G, H, W, bc_update, d, nS0, paths, upd, __upd_alt_20864_nnz_count_20868, ) = kernel_600b4a3ac6fb4c54b9ea588e2ac7d8f1(_H_slice_20705, G, _W_alt_20848, _W_in_dense_20851, H, W, bc_update, d, nS0, paths, upd, _upd_alt_20864, __upd_alt_20864_nnz_count_20868, ___upd_alt_20864_nnz_count_20868_local_26160, finch_size(_H_slice_20705, 0), finch_size(_H_slice_20705, 1), finch_size(G, 1))
                ___upd_alt_20864_nnz_count_20868_local_26160 = glam_release!(___upd_alt_20864_nnz_count_20868_local_26160, glam_args)
                _H_slice_20705 = glam_release!(_H_slice_20705, glam_args)
                _upd_use_dense_20869 = glam_release!(_upd_use_dense_20869, glam_args)
                __upd_alt_20864_stored_20875 = glam_nnz(_upd_alt_20864, __upd_alt_20864_nnz_count_20868, 0)
                __upd_alt_20864_stored_20876 = glam_nnz(_upd_alt_20864, __upd_alt_20864_nnz_count_20868, 1)
                __upd_alt_20864_nnz_count_20868 = glam_release!(__upd_alt_20864_nnz_count_20868, glam_args)
                __upd_alt_20864_size_20877 = glam_size(_upd_alt_20864, 0)
                __upd_alt_20864_size_20878 = glam_size(_upd_alt_20864, 1)
                _upd_use_dense_20869 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _upd_to_sparse_20879 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_W_alt_20848, _W_in_dense_20851, _upd_alt_20864, _upd_to_sparse_20879, _upd_use_dense_20869, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_acdc70d584e24667becdc796e57b69ba(__upd_alt_20864_stored_20875, __upd_alt_20864_stored_20876, __upd_alt_20864_size_20877, __upd_alt_20864_size_20878, _W_alt_20848, _W_in_dense_20851, _upd_alt_20864, G, H, W, bc_update, d, nS0, paths, upd, _upd_use_dense_20869, _upd_to_sparse_20879)
                __upd_alt_20864_size_20877 = glam_release!(__upd_alt_20864_size_20877, glam_args)
                __upd_alt_20864_size_20878 = glam_release!(__upd_alt_20864_size_20878, glam_args)
                __upd_alt_20864_stored_20875 = glam_release!(__upd_alt_20864_stored_20875, glam_args)
                __upd_alt_20864_stored_20876 = glam_release!(__upd_alt_20864_stored_20876, glam_args)
                if _upd_to_sparse_20879[]
                    _upd_to_sparse_20879 = glam_release!(_upd_to_sparse_20879, glam_args)
                    upd = glam_release!(upd, glam_args)
                    upd = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_upd_alt_20864, 0), finch_size(_upd_alt_20864, 1), ))
                    (_W_alt_20848, _W_in_dense_20851, _upd_alt_20864, _upd_use_dense_20869, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_a401cbd015dd46daab7616476d78a1fc(_upd_alt_20864, _W_alt_20848, _W_in_dense_20851, _upd_use_dense_20869, G, H, W, bc_update, d, nS0, paths, upd, finch_size(_upd_alt_20864, 0), finch_size(_upd_alt_20864, 1))
                else
                    _upd_to_sparse_20879 = glam_release!(_upd_to_sparse_20879, glam_args)
                end
            else
                upd = glam_release!(upd, glam_args)
                upd = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_H_slice_20705, 0), finch_size(_H_slice_20705, 1), ))
                (_W_alt_20848, _W_in_dense_20851, _upd_alt_20864, _upd_use_dense_20869, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_263cc17d978143dea67622d337940043(_H_slice_20705, G, _W_alt_20848, _W_in_dense_20851, _upd_alt_20864, _upd_use_dense_20869, H, W, bc_update, d, nS0, paths, upd, finch_size(_H_slice_20705, 0), finch_size(_H_slice_20705, 1), finch_size(G, 1))
                _H_slice_20705 = glam_release!(_H_slice_20705, glam_args)
            end
            _upd_in_dense_20867 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_W_alt_20848, _W_in_dense_20851, _upd_alt_20864, _upd_in_dense_20867, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_c0453a325d8f41e9bdda7938922f6d52(_upd_use_dense_20869, _W_alt_20848, _W_in_dense_20851, _upd_alt_20864, G, H, W, bc_update, d, nS0, paths, upd, _upd_in_dense_20867)
            _upd_use_dense_20869 = glam_release!(_upd_use_dense_20869, glam_args)
        else
            _W_use_dense_20853 = glam_release!(_W_use_dense_20853, glam_args)
            __upd_alt_20864_size_20881 = glam_size(_upd_alt_20864, 0)
            __upd_alt_20864_size_20882 = glam_size(_upd_alt_20864, 1)
            __H_slice_20705_stored_20883 = glam_dimension_size(_H_slice_20705, 0)
            __H_slice_20705_stored_20884 = glam_dimension_size(_H_slice_20705, 1)
            _upd_est_20885 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _upd_use_dense_20880 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_H_slice_20705, _W_alt_20848, _W_in_dense_20851, _upd_alt_20864, _upd_use_dense_20880, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_fb85961553d142eba7215427bc9539e8(__H_slice_20705_stored_20883, __H_slice_20705_stored_20884, __upd_alt_20864_size_20881, __upd_alt_20864_size_20882, _H_slice_20705, _W_alt_20848, _W_in_dense_20851, _upd_alt_20864, G, H, W, bc_update, d, nS0, paths, upd, _upd_est_20885, _upd_use_dense_20880)
            __H_slice_20705_stored_20883 = glam_release!(__H_slice_20705_stored_20883, glam_args)
            __H_slice_20705_stored_20884 = glam_release!(__H_slice_20705_stored_20884, glam_args)
            __upd_alt_20864_size_20881 = glam_release!(__upd_alt_20864_size_20881, glam_args)
            __upd_alt_20864_size_20882 = glam_release!(__upd_alt_20864_size_20882, glam_args)
            _upd_est_20885 = glam_release!(_upd_est_20885, glam_args)
            if _upd_use_dense_20880[]
                _upd_alt_20864 = glam_release!(_upd_alt_20864, glam_args)
                _upd_alt_20864 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_H_slice_20705, 0), finch_size(_H_slice_20705, 1), ))
                __upd_alt_20864_nnz_count_20868 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                ___upd_alt_20864_nnz_count_20868_local_26453 = Finch.Scalar{0, Int64}(0)
                (_W_alt_20848, _W_in_dense_20851, _upd_alt_20864, G, H, W, bc_update, d, nS0, paths, upd, __upd_alt_20864_nnz_count_20868, ) = kernel_d7db388512dd42a7bdb70013c08c7f41(_H_slice_20705, G, W, _W_alt_20848, _W_in_dense_20851, H, bc_update, d, nS0, paths, upd, _upd_alt_20864, __upd_alt_20864_nnz_count_20868, ___upd_alt_20864_nnz_count_20868_local_26453, finch_size(_H_slice_20705, 0), finch_size(_H_slice_20705, 1), finch_size(G, 1))
                ___upd_alt_20864_nnz_count_20868_local_26453 = glam_release!(___upd_alt_20864_nnz_count_20868_local_26453, glam_args)
                _H_slice_20705 = glam_release!(_H_slice_20705, glam_args)
                _upd_use_dense_20880 = glam_release!(_upd_use_dense_20880, glam_args)
                __upd_alt_20864_stored_20886 = glam_nnz(_upd_alt_20864, __upd_alt_20864_nnz_count_20868, 0)
                __upd_alt_20864_stored_20887 = glam_nnz(_upd_alt_20864, __upd_alt_20864_nnz_count_20868, 1)
                __upd_alt_20864_nnz_count_20868 = glam_release!(__upd_alt_20864_nnz_count_20868, glam_args)
                __upd_alt_20864_size_20888 = glam_size(_upd_alt_20864, 0)
                __upd_alt_20864_size_20889 = glam_size(_upd_alt_20864, 1)
                _upd_use_dense_20880 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _upd_to_sparse_20890 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_W_alt_20848, _W_in_dense_20851, _upd_alt_20864, _upd_to_sparse_20890, _upd_use_dense_20880, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_acdc70d584e24667becdc796e57b69ba(__upd_alt_20864_stored_20886, __upd_alt_20864_stored_20887, __upd_alt_20864_size_20888, __upd_alt_20864_size_20889, _W_alt_20848, _W_in_dense_20851, _upd_alt_20864, G, H, W, bc_update, d, nS0, paths, upd, _upd_use_dense_20880, _upd_to_sparse_20890)
                __upd_alt_20864_size_20888 = glam_release!(__upd_alt_20864_size_20888, glam_args)
                __upd_alt_20864_size_20889 = glam_release!(__upd_alt_20864_size_20889, glam_args)
                __upd_alt_20864_stored_20886 = glam_release!(__upd_alt_20864_stored_20886, glam_args)
                __upd_alt_20864_stored_20887 = glam_release!(__upd_alt_20864_stored_20887, glam_args)
                if _upd_to_sparse_20890[]
                    _upd_to_sparse_20890 = glam_release!(_upd_to_sparse_20890, glam_args)
                    upd = glam_release!(upd, glam_args)
                    upd = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_upd_alt_20864, 0), finch_size(_upd_alt_20864, 1), ))
                    (_W_alt_20848, _W_in_dense_20851, _upd_alt_20864, _upd_use_dense_20880, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_a401cbd015dd46daab7616476d78a1fc(_upd_alt_20864, _W_alt_20848, _W_in_dense_20851, _upd_use_dense_20880, G, H, W, bc_update, d, nS0, paths, upd, finch_size(_upd_alt_20864, 0), finch_size(_upd_alt_20864, 1))
                else
                    _upd_to_sparse_20890 = glam_release!(_upd_to_sparse_20890, glam_args)
                end
            else
                upd = glam_release!(upd, glam_args)
                upd = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_H_slice_20705, 0), finch_size(_H_slice_20705, 1), ))
                (_W_alt_20848, _W_in_dense_20851, _upd_alt_20864, _upd_use_dense_20880, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_466eac7156f347dfa379de5279ecf948(_H_slice_20705, G, W, _W_alt_20848, _W_in_dense_20851, _upd_alt_20864, _upd_use_dense_20880, H, bc_update, d, nS0, paths, upd, finch_size(_H_slice_20705, 0), finch_size(_H_slice_20705, 1), finch_size(G, 1))
                _H_slice_20705 = glam_release!(_H_slice_20705, glam_args)
            end
            _upd_in_dense_20867 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_W_alt_20848, _W_in_dense_20851, _upd_alt_20864, _upd_in_dense_20867, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_c0453a325d8f41e9bdda7938922f6d52(_upd_use_dense_20880, _W_alt_20848, _W_in_dense_20851, _upd_alt_20864, G, H, W, bc_update, d, nS0, paths, upd, _upd_in_dense_20867)
            _upd_use_dense_20880 = glam_release!(_upd_use_dense_20880, glam_args)
        end
        if _upd_in_dense_20867[]
            (_W_alt_20848, _W_in_dense_20851, _upd_alt_20864, _upd_in_dense_20867, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_b67cc600af24415f8540c553ee83bdef(bc_update, _upd_alt_20864, paths, _W_alt_20848, _W_in_dense_20851, _upd_in_dense_20867, G, H, W, d, nS0, upd, finch_size(bc_update, 0), finch_size(bc_update, 1))
        else
            (_W_alt_20848, _W_in_dense_20851, _upd_alt_20864, _upd_in_dense_20867, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_54ebcd9793304a6fbafade0339ea10bb(bc_update, upd, paths, _W_alt_20848, _W_in_dense_20851, _upd_alt_20864, _upd_in_dense_20867, G, H, W, d, nS0, finch_size(bc_update, 0), finch_size(bc_update, 1))
        end
        _d_20713 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        _condition_20716 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        glam_release!(d, glam_args)
        (_W_alt_20848, _W_in_dense_20851, _condition_20716, _upd_alt_20864, _upd_in_dense_20867, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_01a288696ea14a949c2b83d9f0cb7bce(d, _W_alt_20848, _W_in_dense_20851, _upd_alt_20864, _upd_in_dense_20867, G, H, W, bc_update, nS0, paths, upd, _d_20713, _condition_20716)
    end
    _condition_20716 = glam_release!(_condition_20716, glam_args)
    _W_alt_20848 = glam_release!(_W_alt_20848, glam_args)
    _upd_alt_20864 = glam_release!(_upd_alt_20864, glam_args)
    H = glam_release!(H, glam_args)
    W = glam_release!(W, glam_args)
    d = glam_release!(d, glam_args)
    paths = glam_release!(paths, glam_args)
    upd = glam_release!(upd, glam_args)
    if _W_in_dense_20851[]
        _W_in_dense_20851 = glam_release!(_W_in_dense_20851, glam_args)
    else
        _W_in_dense_20851 = glam_release!(_W_in_dense_20851, glam_args)
    end
    if _upd_in_dense_20867[]
        _upd_in_dense_20867 = glam_release!(_upd_in_dense_20867, glam_args)
    else
        _upd_in_dense_20867 = glam_release!(_upd_in_dense_20867, glam_args)
    end
    centrality = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(bc_update, 1), ))
    _centrality_20711 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(bc_update, 1), ))
    _nS0_local_26787 = Finch.Scalar{0, Int64}(0)
    glam_release!(centrality, glam_args)
    (centrality, ) = kernel_87b228e2183544c081fa254db67a7d5f(bc_update, nS0, centrality, _centrality_20711, _nS0_local_26787, finch_size(bc_update, 0), finch_size(bc_update, 1))
    _nS0_local_26787 = glam_release!(_nS0_local_26787, glam_args)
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
