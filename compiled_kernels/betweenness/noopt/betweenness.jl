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
# arguments: S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_nnz_count#25438 :: FiberTensorFType(ElementLevelFType(fv=0)), ##unvisited_nnz_count#25438_local#25639 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, #unvisited_nnz_count#25438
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
    Finch.@finch_kernel function kernel_a27ceba2b6b941fd94ba247bce13547f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v18,v19)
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
# arguments: #frontier#25407 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#25418 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_in_dense#25421 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #frontier#25407, #frontier_alt#25418, #frontier_in_dense#25421, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_2950f19c6e6e41e5a8feb3befc2e3e0f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v13[] := false
        return v0,v1,v13,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12
    end
end)

# block kernel 2
# arguments: #frontier#25407 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#25418 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_in_dense#25421 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#25434 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_dense#25437 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #frontier#25407, #frontier_alt#25418, #frontier_in_dense#25421, #unvisited_alt#25434, #unvisited_in_dense#25437, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_616dfd87aaa54407b82b70eda0297492(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v15[] := true
        return v0,v1,v2,v3,v15,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 3
# arguments: ##frontier#25407_alt#25482 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier#25407 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#25418 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_in_dense#25421 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#25434 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#25437 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#25407_in_dense#25485 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#25407_alt#25482, ##frontier#25407_in_dense#25485, #frontier#25407, #frontier_alt#25418, #frontier_in_dense#25421, #unvisited_alt#25434, #unvisited_in_dense#25437, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_c2677875b13c4847ab3d06edcfd0a5c4(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v17[] := false
        return v0,v17,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16
    end
end)

# block kernel 4
# arguments: d :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#25407_alt#25482 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#25494 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25509 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25524 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25539 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#25407 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#25418 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_in_dense#25421 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#25434 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#25437 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##frontier#25407_alt#25482, #G_stored#25494, #G_stored#25509, #G_stored#25524, #G_stored#25539, #frontier#25407, #frontier_alt#25418, #frontier_in_dense#25421, #unvisited_alt#25434, #unvisited_in_dense#25437, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_0e94c6318a8142d6b19398a41fb356a0(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v0[] += 1
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v0,v15,v16,v17,v18,v19
    end
end)

# block kernel 5
# arguments: paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#25418 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), ##frontier#25407_alt#25482 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#25494 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25509 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25524 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25539 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#25407 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#25434 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#25437 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #init_arg#25414 :: FiberTensorFType(ElementLevelFType(fv=0)), ##init_arg#25414_local#25941 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##frontier#25407_alt#25482, #G_stored#25494, #G_stored#25509, #G_stored#25524, #G_stored#25539, #frontier#25407, #frontier_alt#25418, #unvisited_alt#25434, #unvisited_in_dense#25437, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_32ca2a16aad3415bac8945e9ce6f08e1(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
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
# arguments: #unvisited_stored#25442 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#25443 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#25440 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#25441 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#25407_alt#25482 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#25494 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25509 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25524 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25539 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#25407 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#25418 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#25434 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_est#25444 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_use_dense#25439 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#25407_alt#25482, #G_stored#25494, #G_stored#25509, #G_stored#25524, #G_stored#25539, #frontier#25407, #frontier_alt#25418, #unvisited_alt#25434, #unvisited_use_dense#25439, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_069e988646ed44b6bd6bb3e543731f0b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
        v22[] := min((v0[] * v1[]),(v2[] * v3[]))
        v23[] := (v22[] > (0.04 * (v2[] * v3[])))
        return v4,v5,v6,v7,v8,v9,v10,v11,v23,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21
    end
end)

# block kernel 7
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#25418 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#25407_alt#25482 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#25494 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25509 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25524 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25539 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#25407 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#25434 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_nnz_count#25438 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_nnz_delta#26154 :: FiberTensorFType(ElementLevelFType(fv=0)), ##unvisited_nnz_delta#26154_local#26224 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##frontier#25407_alt#25482, #G_stored#25494, #G_stored#25509, #G_stored#25524, #G_stored#25539, #frontier#25407, #frontier_alt#25418, #unvisited_alt#25434, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, #unvisited_nnz_count#25438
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
    Finch.@finch_kernel function kernel_59c6b5b9ed9e44d29537706c39b6841c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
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
# arguments: #unvisited_stored#25445 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#25446 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#25447 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#25448 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#25407_alt#25482 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#25494 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25509 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25524 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25539 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#25407 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#25418 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#25434 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#25439 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_to_sparse#25449 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#25407_alt#25482, #G_stored#25494, #G_stored#25509, #G_stored#25524, #G_stored#25539, #frontier#25407, #frontier_alt#25418, #unvisited_alt#25434, #unvisited_to_sparse#25449, #unvisited_use_dense#25439, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_dc40ba8235264e3ea81f9a80cb97f5e2(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
        v22[] := ((v0[] * v1[]) > (0.04 * (v2[] * v3[])))
        v23 .= false
        v23[] <<Finch.initwrite(false)>>= !(v22[])
        return v4,v5,v6,v7,v8,v9,v10,v11,v23,v22,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21
    end
end)

# block kernel 9
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#25407_alt#25482 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#25494 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25509 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25524 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25539 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#25407 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#25418 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#25439 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#25434 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#25407_alt#25482, #G_stored#25494, #G_stored#25509, #G_stored#25524, #G_stored#25539, #frontier#25407, #frontier_alt#25418, #unvisited_alt#25434, #unvisited_use_dense#25439, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_0401df293416444da86c3839e425e6fa(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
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
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#25418 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#25407_alt#25482 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#25494 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25509 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25524 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25539 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#25407 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#25439 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#25434 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#25407_alt#25482, #G_stored#25494, #G_stored#25509, #G_stored#25524, #G_stored#25539, #frontier#25407, #frontier_alt#25418, #unvisited_alt#25434, #unvisited_use_dense#25439, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_320e67201f1f4485beb0323c49577777(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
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
# arguments: ##unvisited_alt#25434_stored#25452 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##unvisited_alt#25434_stored#25453 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#25450 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#25451 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#25407_alt#25482 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#25494 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25509 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25524 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25539 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#25407 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#25418 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#25434 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_est#25454 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_use_dense#25439 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#25407_alt#25482, #G_stored#25494, #G_stored#25509, #G_stored#25524, #G_stored#25539, #frontier#25407, #frontier_alt#25418, #unvisited_alt#25434, #unvisited_use_dense#25439, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_069e988646ed44b6bd6bb3e543731f0b

# block kernel 12
# arguments: #unvisited_alt#25434 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#25418 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#25407_alt#25482 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#25494 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25509 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25524 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25539 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#25407 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #unvisited_nnz_count#25438 :: FiberTensorFType(ElementLevelFType(fv=0)), ##unvisited_nnz_count#25438_local#26568 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##frontier#25407_alt#25482, #G_stored#25494, #G_stored#25509, #G_stored#25524, #G_stored#25539, #frontier#25407, #frontier_alt#25418, #unvisited_alt#25434, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, #unvisited_nnz_count#25438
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
    Finch.@finch_kernel function kernel_beb57833d1b74a37baad5821c966acea(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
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
# arguments: #unvisited_stored#25455 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#25456 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#25457 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#25458 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#25407_alt#25482 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#25494 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25509 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25524 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25539 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#25407 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#25418 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#25434 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#25439 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_to_sparse#25459 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#25407_alt#25482, #G_stored#25494, #G_stored#25509, #G_stored#25524, #G_stored#25539, #frontier#25407, #frontier_alt#25418, #unvisited_alt#25434, #unvisited_to_sparse#25459, #unvisited_use_dense#25439, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_dc40ba8235264e3ea81f9a80cb97f5e2

# block kernel 14
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#25407_alt#25482 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#25494 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25509 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25524 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25539 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#25407 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#25418 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#25439 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#25434 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#25407_alt#25482, #G_stored#25494, #G_stored#25509, #G_stored#25524, #G_stored#25539, #frontier#25407, #frontier_alt#25418, #unvisited_alt#25434, #unvisited_use_dense#25439, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_0401df293416444da86c3839e425e6fa

# block kernel 15
# arguments: #unvisited_alt#25434 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#25418 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#25407_alt#25482 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#25494 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25509 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25524 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25539 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#25407 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#25439 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##frontier#25407_alt#25482, #G_stored#25494, #G_stored#25509, #G_stored#25524, #G_stored#25539, #frontier#25407, #frontier_alt#25418, #unvisited_alt#25434, #unvisited_use_dense#25439, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_ca958e7282394b1bbc0cb39eea0c6585(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        for v44 = 1:v19
            for v45 = 1:v20
                v0[v45,v44] &= isequal(v1[v45,v44],0.0)
            end
        end
        return v2,v3,v4,v5,v6,v7,v1,v0,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18
    end
end)

# block kernel 16
# arguments: #unvisited_use_dense#25439 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#25407_alt#25482 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#25494 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25509 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25524 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25539 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#25407 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#25418 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#25434 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_dense#25437 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#25407_alt#25482, #G_stored#25494, #G_stored#25509, #G_stored#25524, #G_stored#25539, #frontier#25407, #frontier_alt#25418, #unvisited_alt#25434, #unvisited_in_dense#25437, #unvisited_use_dense#25439, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_4b558ae4cdf3471c8c55aca000fa4bed(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v19 .= false
        v19[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v5,v6,v7,v8,v19,v0,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18
    end
end)

# block kernel 17
# arguments: ##frontier_alt#25418_size#25490 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_stored#25491 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#25418_size#25492 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_size#25493 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#25494 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#25495 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#25407_alt#25482_size#25488 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#25407_alt#25482_size#25489 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#25407_alt#25482 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#25509 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25524 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25539 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#25407 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#25418 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#25434 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#25437 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#25407_est#25496 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#25407_use_dense#25487 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#25407_alt#25482, ##frontier#25407_use_dense#25487, #G_stored#25494, #G_stored#25509, #G_stored#25524, #G_stored#25539, #frontier#25407, #frontier_alt#25418, #unvisited_alt#25434, #unvisited_in_dense#25437, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_e189405055d141a292744c123833b1e9(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27)
        v26[] := min(((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)) * max(min(v4[],v5[]),1)),(v6[] * v7[]))
        v27[] := (v26[] > (0.04 * (v6[] * v7[])))
        return v8,v27,v4,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25
    end
end)

# block kernel 18
# arguments: #frontier_alt#25418 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_stored#25494 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25509 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25524 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25539 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#25407 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#25434 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#25437 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#25407_alt#25482 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ###frontier#25407_alt#25482_nnz_count#25486 :: FiberTensorFType(ElementLevelFType(fv=0)), ####frontier#25407_alt#25482_nnz_count#25486_local#26925 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##frontier#25407_alt#25482, #G_stored#25494, #G_stored#25509, #G_stored#25524, #G_stored#25539, #frontier#25407, #frontier_alt#25418, #unvisited_alt#25434, #unvisited_in_dense#25437, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ###frontier#25407_alt#25482_nnz_count#25486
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
    Finch.@finch_kernel function kernel_f77ae10c59194fb4b9eb238aa0a586bc(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v24)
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
# arguments: ###frontier#25407_alt#25482_stored#25497 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#25407_alt#25482_stored#25498 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#25407_alt#25482_size#25499 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#25407_alt#25482_size#25500 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#25407_alt#25482 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#25494 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25509 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25524 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25539 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#25407 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#25418 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#25434 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#25437 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#25407_use_dense#25487 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#25407_to_sparse#25501 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#25407_alt#25482, ##frontier#25407_to_sparse#25501, ##frontier#25407_use_dense#25487, #G_stored#25494, #G_stored#25509, #G_stored#25524, #G_stored#25539, #frontier#25407, #frontier_alt#25418, #unvisited_alt#25434, #unvisited_in_dense#25437, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_81d21c84433b409681b412465027f784(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
        v23[] := ((v0[] * v1[]) > (0.04 * (v2[] * v3[])))
        v24 .= false
        v24[] <<Finch.initwrite(false)>>= !(v23[])
        return v4,v24,v23,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22
    end
end)

# block kernel 20
# arguments: ##frontier#25407_alt#25482 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#25407_use_dense#25487 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#25494 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25509 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25524 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25539 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#25418 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#25434 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#25437 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#25407 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##frontier#25407_alt#25482, ##frontier#25407_use_dense#25487, #G_stored#25494, #G_stored#25509, #G_stored#25524, #G_stored#25539, #frontier#25407, #frontier_alt#25418, #unvisited_alt#25434, #unvisited_in_dense#25437, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_e6acfa9cae764914b3d1b2cf692577d7(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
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
# arguments: #frontier_alt#25418 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#25407_alt#25482 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#25407_use_dense#25487 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#25494 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25509 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25524 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25539 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_alt#25434 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#25437 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#25407 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##frontier#25407_alt#25482, ##frontier#25407_use_dense#25487, #G_stored#25494, #G_stored#25509, #G_stored#25524, #G_stored#25539, #frontier#25407, #frontier_alt#25418, #unvisited_alt#25434, #unvisited_in_dense#25437, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_f42f78874b484348b0e474d69c526e83(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v23)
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
# arguments: ##frontier#25407_use_dense#25487 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#25407_alt#25482 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#25494 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25509 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25524 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25539 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#25407 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#25418 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#25434 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#25437 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#25407_in_dense#25485 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#25407_alt#25482, ##frontier#25407_in_dense#25485, #G_stored#25494, #G_stored#25509, #G_stored#25524, #G_stored#25539, #frontier#25407, #frontier_alt#25418, #unvisited_alt#25434, #unvisited_in_dense#25437, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_23c21d3423ff44d9a9cdecd523124955(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v20 .= false
        v20[] <<Finch.initwrite(false)>>= v0[]
        return v1,v20,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19
    end
end)

# block kernel 23
# arguments: ##frontier_alt#25418_size#25505 :: FiberTensorFType(ElementLevelFType(fv=0)), ##unvisited_alt#25434_size#25506 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier_alt#25418_size#25507 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_size#25508 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#25509 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##unvisited_alt#25434_stored#25510 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#25407_alt#25482_size#25503 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#25407_alt#25482_size#25504 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#25407_alt#25482 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#25494 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25524 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25539 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#25407 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#25418 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#25434 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#25437 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#25407_est#25511 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#25407_use_dense#25502 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#25407_alt#25482, ##frontier#25407_use_dense#25502, #G_stored#25494, #G_stored#25509, #G_stored#25524, #G_stored#25539, #frontier#25407, #frontier_alt#25418, #unvisited_alt#25434, #unvisited_in_dense#25437, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_e5d59061551640bdb2b8086fb60018e3(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27)
        v26[] := min(((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)) * max(min(v4[],v5[]),1)),(v6[] * v7[]))
        v27[] := (v26[] > (0.04 * (v6[] * v7[])))
        return v8,v27,v9,v4,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25
    end
end)

# block kernel 24
# arguments: #frontier_alt#25418 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#25434 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #G_stored#25494 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25509 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25524 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25539 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#25407 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_dense#25437 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#25407_alt#25482 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ###frontier#25407_alt#25482_nnz_count#25486 :: FiberTensorFType(ElementLevelFType(fv=0)), ####frontier#25407_alt#25482_nnz_count#25486_local#27356 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##frontier#25407_alt#25482, #G_stored#25494, #G_stored#25509, #G_stored#25524, #G_stored#25539, #frontier#25407, #frontier_alt#25418, #unvisited_alt#25434, #unvisited_in_dense#25437, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ###frontier#25407_alt#25482_nnz_count#25486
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
    Finch.@finch_kernel function kernel_367a07a1e1b241768bd7fbbae73e367b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v24)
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
# arguments: ###frontier#25407_alt#25482_stored#25512 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#25407_alt#25482_stored#25513 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#25407_alt#25482_size#25514 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#25407_alt#25482_size#25515 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#25407_alt#25482 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#25494 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25509 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25524 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25539 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#25407 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#25418 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#25434 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#25437 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#25407_use_dense#25502 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#25407_to_sparse#25516 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#25407_alt#25482, ##frontier#25407_to_sparse#25516, ##frontier#25407_use_dense#25502, #G_stored#25494, #G_stored#25509, #G_stored#25524, #G_stored#25539, #frontier#25407, #frontier_alt#25418, #unvisited_alt#25434, #unvisited_in_dense#25437, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_81d21c84433b409681b412465027f784

# block kernel 26
# arguments: ##frontier#25407_alt#25482 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#25407_use_dense#25502 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#25494 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25509 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25524 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25539 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#25418 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#25434 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#25437 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#25407 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##frontier#25407_alt#25482, ##frontier#25407_use_dense#25502, #G_stored#25494, #G_stored#25509, #G_stored#25524, #G_stored#25539, #frontier#25407, #frontier_alt#25418, #unvisited_alt#25434, #unvisited_in_dense#25437, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_e6acfa9cae764914b3d1b2cf692577d7

# block kernel 27
# arguments: #frontier_alt#25418 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#25434 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#25407_alt#25482 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#25407_use_dense#25502 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#25494 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25509 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25524 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25539 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_in_dense#25437 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#25407 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##frontier#25407_alt#25482, ##frontier#25407_use_dense#25502, #G_stored#25494, #G_stored#25509, #G_stored#25524, #G_stored#25539, #frontier#25407, #frontier_alt#25418, #unvisited_alt#25434, #unvisited_in_dense#25437, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_6e7d806d4d5d45fc80c824c989c9f138(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v23)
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
# arguments: ##frontier#25407_use_dense#25502 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#25407_alt#25482 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#25494 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25509 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25524 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25539 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#25407 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#25418 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#25434 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#25437 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#25407_in_dense#25485 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#25407_alt#25482, ##frontier#25407_in_dense#25485, #G_stored#25494, #G_stored#25509, #G_stored#25524, #G_stored#25539, #frontier#25407, #frontier_alt#25418, #unvisited_alt#25434, #unvisited_in_dense#25437, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_23c21d3423ff44d9a9cdecd523124955

# block kernel 29
# arguments: paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), ##frontier#25407_alt#25482 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#25494 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25509 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25524 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25539 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#25407 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#25418 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#25434 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#25437 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #init_arg#25414 :: FiberTensorFType(ElementLevelFType(fv=0)), ##init_arg#25414_local#26013 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##frontier#25407_alt#25482, #G_stored#25494, #G_stored#25509, #G_stored#25524, #G_stored#25539, #frontier#25407, #frontier_alt#25418, #unvisited_alt#25434, #unvisited_in_dense#25437, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_343c051d892d48c78467b087942b5326(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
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
# arguments: #unvisited_stored#25463 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#25464 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#25461 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#25462 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#25407_alt#25482 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#25494 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25509 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25524 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25539 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#25407 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#25418 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#25434 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_est#25465 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_use_dense#25460 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#25407_alt#25482, #G_stored#25494, #G_stored#25509, #G_stored#25524, #G_stored#25539, #frontier#25407, #frontier_alt#25418, #unvisited_alt#25434, #unvisited_use_dense#25460, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_069e988646ed44b6bd6bb3e543731f0b

# block kernel 31
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#25407_alt#25482 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#25494 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25509 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25524 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25539 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#25407 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#25418 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#25434 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_nnz_count#25438 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_nnz_delta#27774 :: FiberTensorFType(ElementLevelFType(fv=0)), ##unvisited_nnz_delta#27774_local#27844 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##frontier#25407_alt#25482, #G_stored#25494, #G_stored#25509, #G_stored#25524, #G_stored#25539, #frontier#25407, #frontier_alt#25418, #unvisited_alt#25434, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, #unvisited_nnz_count#25438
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
    Finch.@finch_kernel function kernel_aea8ad164fc5488f8c51747064fa9bd2(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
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
# arguments: #unvisited_stored#25466 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#25467 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#25468 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#25469 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#25407_alt#25482 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#25494 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25509 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25524 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25539 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#25407 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#25418 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#25434 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#25460 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_to_sparse#25470 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#25407_alt#25482, #G_stored#25494, #G_stored#25509, #G_stored#25524, #G_stored#25539, #frontier#25407, #frontier_alt#25418, #unvisited_alt#25434, #unvisited_to_sparse#25470, #unvisited_use_dense#25460, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_dc40ba8235264e3ea81f9a80cb97f5e2

# block kernel 33
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#25407_alt#25482 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#25494 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25509 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25524 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25539 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#25407 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#25418 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#25460 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#25434 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#25407_alt#25482, #G_stored#25494, #G_stored#25509, #G_stored#25524, #G_stored#25539, #frontier#25407, #frontier_alt#25418, #unvisited_alt#25434, #unvisited_use_dense#25460, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_0401df293416444da86c3839e425e6fa

# block kernel 34
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#25407_alt#25482 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#25494 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25509 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25524 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25539 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#25407 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#25418 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#25460 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#25434 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#25407_alt#25482, #G_stored#25494, #G_stored#25509, #G_stored#25524, #G_stored#25539, #frontier#25407, #frontier_alt#25418, #unvisited_alt#25434, #unvisited_use_dense#25460, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_11cca8bd778245b2b8a50be717978fa4(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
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
# arguments: ##unvisited_alt#25434_stored#25473 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##unvisited_alt#25434_stored#25474 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#25471 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#25472 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#25407_alt#25482 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#25494 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25509 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25524 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25539 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#25407 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#25418 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#25434 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_est#25475 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_use_dense#25460 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#25407_alt#25482, #G_stored#25494, #G_stored#25509, #G_stored#25524, #G_stored#25539, #frontier#25407, #frontier_alt#25418, #unvisited_alt#25434, #unvisited_use_dense#25460, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_069e988646ed44b6bd6bb3e543731f0b

# block kernel 36
# arguments: #unvisited_alt#25434 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#25407_alt#25482 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#25494 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25509 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25524 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25539 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#25407 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#25418 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #unvisited_nnz_count#25438 :: FiberTensorFType(ElementLevelFType(fv=0)), ##unvisited_nnz_count#25438_local#28188 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##frontier#25407_alt#25482, #G_stored#25494, #G_stored#25509, #G_stored#25524, #G_stored#25539, #frontier#25407, #frontier_alt#25418, #unvisited_alt#25434, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, #unvisited_nnz_count#25438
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
    Finch.@finch_kernel function kernel_b2425a3fcffa4d09a72244be8fd001d2(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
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
# arguments: #unvisited_stored#25476 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#25477 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#25478 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#25479 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#25407_alt#25482 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#25494 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25509 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25524 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25539 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#25407 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#25418 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#25434 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#25460 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_to_sparse#25480 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#25407_alt#25482, #G_stored#25494, #G_stored#25509, #G_stored#25524, #G_stored#25539, #frontier#25407, #frontier_alt#25418, #unvisited_alt#25434, #unvisited_to_sparse#25480, #unvisited_use_dense#25460, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_dc40ba8235264e3ea81f9a80cb97f5e2

# block kernel 38
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#25407_alt#25482 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#25494 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25509 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25524 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25539 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#25407 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#25418 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#25460 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#25434 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#25407_alt#25482, #G_stored#25494, #G_stored#25509, #G_stored#25524, #G_stored#25539, #frontier#25407, #frontier_alt#25418, #unvisited_alt#25434, #unvisited_use_dense#25460, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_0401df293416444da86c3839e425e6fa

# block kernel 39
# arguments: #unvisited_alt#25434 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#25407_alt#25482 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#25494 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25509 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25524 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25539 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#25407 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#25418 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#25460 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##frontier#25407_alt#25482, #G_stored#25494, #G_stored#25509, #G_stored#25524, #G_stored#25539, #frontier#25407, #frontier_alt#25418, #unvisited_alt#25434, #unvisited_use_dense#25460, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_f6f6d1f252644353a4b8b704f81966aa(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        for v44 = 1:v19
            for v45 = 1:v20
                v0[v45,v44] &= isequal(v1[v45,v44],0.0)
            end
        end
        return v2,v3,v4,v5,v6,v7,v8,v0,v9,v10,v11,v12,v13,v14,v1,v15,v16,v17,v18
    end
end)

# block kernel 40
# arguments: #unvisited_use_dense#25460 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#25407_alt#25482 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#25494 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25509 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25524 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25539 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#25407 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#25418 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#25434 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_dense#25437 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#25407_alt#25482, #G_stored#25494, #G_stored#25509, #G_stored#25524, #G_stored#25539, #frontier#25407, #frontier_alt#25418, #unvisited_alt#25434, #unvisited_in_dense#25437, #unvisited_use_dense#25460, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_4b558ae4cdf3471c8c55aca000fa4bed

# block kernel 41
# arguments: #frontier_stored#25520 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#25521 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_stored#25522 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_size#25523 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#25524 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#25525 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#25407_alt#25482_size#25518 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#25407_alt#25482_size#25519 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#25407_alt#25482 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#25494 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25509 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25539 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#25407 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#25418 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#25434 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#25437 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#25407_est#25526 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#25407_use_dense#25517 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#25407_alt#25482, ##frontier#25407_use_dense#25517, #G_stored#25494, #G_stored#25509, #G_stored#25524, #G_stored#25539, #frontier#25407, #frontier_alt#25418, #unvisited_alt#25434, #unvisited_in_dense#25437, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_7feef5383b9543cca37d294a5514ffa3(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27)
        v26[] := min(((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)) * max(min(v4[],v5[]),1)),(v6[] * v7[]))
        v27[] := (v26[] > (0.04 * (v6[] * v7[])))
        return v8,v27,v9,v10,v4,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25
    end
end)

# block kernel 42
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_stored#25494 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25509 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25524 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25539 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#25407 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#25418 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#25434 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#25437 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#25407_alt#25482 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ###frontier#25407_alt#25482_nnz_count#25486 :: FiberTensorFType(ElementLevelFType(fv=0)), ####frontier#25407_alt#25482_nnz_count#25486_local#28545 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##frontier#25407_alt#25482, #G_stored#25494, #G_stored#25509, #G_stored#25524, #G_stored#25539, #frontier#25407, #frontier_alt#25418, #unvisited_alt#25434, #unvisited_in_dense#25437, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ###frontier#25407_alt#25482_nnz_count#25486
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
    Finch.@finch_kernel function kernel_b2e2b458696843869ecdfeaa1c25efa1(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v24)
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
# arguments: ###frontier#25407_alt#25482_stored#25527 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#25407_alt#25482_stored#25528 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#25407_alt#25482_size#25529 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#25407_alt#25482_size#25530 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#25407_alt#25482 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#25494 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25509 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25524 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25539 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#25407 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#25418 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#25434 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#25437 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#25407_use_dense#25517 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#25407_to_sparse#25531 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#25407_alt#25482, ##frontier#25407_to_sparse#25531, ##frontier#25407_use_dense#25517, #G_stored#25494, #G_stored#25509, #G_stored#25524, #G_stored#25539, #frontier#25407, #frontier_alt#25418, #unvisited_alt#25434, #unvisited_in_dense#25437, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_81d21c84433b409681b412465027f784

# block kernel 44
# arguments: ##frontier#25407_alt#25482 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#25407_use_dense#25517 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#25494 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25509 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25524 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25539 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#25418 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#25434 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#25437 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#25407 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##frontier#25407_alt#25482, ##frontier#25407_use_dense#25517, #G_stored#25494, #G_stored#25509, #G_stored#25524, #G_stored#25539, #frontier#25407, #frontier_alt#25418, #unvisited_alt#25434, #unvisited_in_dense#25437, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_e6acfa9cae764914b3d1b2cf692577d7

# block kernel 45
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#25407_alt#25482 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#25407_use_dense#25517 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#25494 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25509 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25524 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25539 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#25418 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#25434 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#25437 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#25407 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##frontier#25407_alt#25482, ##frontier#25407_use_dense#25517, #G_stored#25494, #G_stored#25509, #G_stored#25524, #G_stored#25539, #frontier#25407, #frontier_alt#25418, #unvisited_alt#25434, #unvisited_in_dense#25437, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_d918525c23114e028b7de18c136c5760(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v23)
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
# arguments: ##frontier#25407_use_dense#25517 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#25407_alt#25482 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#25494 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25509 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25524 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25539 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#25407 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#25418 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#25434 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#25437 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#25407_in_dense#25485 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#25407_alt#25482, ##frontier#25407_in_dense#25485, #G_stored#25494, #G_stored#25509, #G_stored#25524, #G_stored#25539, #frontier#25407, #frontier_alt#25418, #unvisited_alt#25434, #unvisited_in_dense#25437, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_23c21d3423ff44d9a9cdecd523124955

# block kernel 47
# arguments: #frontier_stored#25535 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##unvisited_alt#25434_size#25536 :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_stored#25537 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_size#25538 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#25539 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##unvisited_alt#25434_stored#25540 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#25407_alt#25482_size#25533 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#25407_alt#25482_size#25534 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#25407_alt#25482 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#25494 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25509 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25524 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#25407 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#25418 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#25434 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#25437 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#25407_est#25541 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#25407_use_dense#25532 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#25407_alt#25482, ##frontier#25407_use_dense#25532, #G_stored#25494, #G_stored#25509, #G_stored#25524, #G_stored#25539, #frontier#25407, #frontier_alt#25418, #unvisited_alt#25434, #unvisited_in_dense#25437, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_6360d47300ee4c7aaf6f862c54711f09(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27)
        v26[] := min(((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)) * max(min(v4[],v5[]),1)),(v6[] * v7[]))
        v27[] := (v26[] > (0.04 * (v6[] * v7[])))
        return v8,v27,v9,v10,v11,v4,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25
    end
end)

# block kernel 48
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#25434 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #G_stored#25494 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25509 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25524 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25539 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#25407 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#25418 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_dense#25437 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#25407_alt#25482 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ###frontier#25407_alt#25482_nnz_count#25486 :: FiberTensorFType(ElementLevelFType(fv=0)), ####frontier#25407_alt#25482_nnz_count#25486_local#28976 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##frontier#25407_alt#25482, #G_stored#25494, #G_stored#25509, #G_stored#25524, #G_stored#25539, #frontier#25407, #frontier_alt#25418, #unvisited_alt#25434, #unvisited_in_dense#25437, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ###frontier#25407_alt#25482_nnz_count#25486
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
    Finch.@finch_kernel function kernel_4ce7c4e42e8842ffb0fe4d8186fa28cb(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v24)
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
# arguments: ###frontier#25407_alt#25482_stored#25542 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#25407_alt#25482_stored#25543 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#25407_alt#25482_size#25544 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#25407_alt#25482_size#25545 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#25407_alt#25482 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#25494 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25509 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25524 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25539 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#25407 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#25418 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#25434 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#25437 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#25407_use_dense#25532 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#25407_to_sparse#25546 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#25407_alt#25482, ##frontier#25407_to_sparse#25546, ##frontier#25407_use_dense#25532, #G_stored#25494, #G_stored#25509, #G_stored#25524, #G_stored#25539, #frontier#25407, #frontier_alt#25418, #unvisited_alt#25434, #unvisited_in_dense#25437, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_81d21c84433b409681b412465027f784

# block kernel 50
# arguments: ##frontier#25407_alt#25482 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#25407_use_dense#25532 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#25494 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25509 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25524 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25539 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#25418 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#25434 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#25437 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#25407 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##frontier#25407_alt#25482, ##frontier#25407_use_dense#25532, #G_stored#25494, #G_stored#25509, #G_stored#25524, #G_stored#25539, #frontier#25407, #frontier_alt#25418, #unvisited_alt#25434, #unvisited_in_dense#25437, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_e6acfa9cae764914b3d1b2cf692577d7

# block kernel 51
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#25434 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#25407_alt#25482 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#25407_use_dense#25532 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#25494 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25509 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25524 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25539 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#25418 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_dense#25437 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#25407 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##frontier#25407_alt#25482, ##frontier#25407_use_dense#25532, #G_stored#25494, #G_stored#25509, #G_stored#25524, #G_stored#25539, #frontier#25407, #frontier_alt#25418, #unvisited_alt#25434, #unvisited_in_dense#25437, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_415f933e5e444769b7a814170af916d3(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v23)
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
# arguments: ##frontier#25407_use_dense#25532 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#25407_alt#25482 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#25494 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25509 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25524 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25539 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#25407 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#25418 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#25434 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#25437 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#25407_in_dense#25485 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#25407_alt#25482, ##frontier#25407_in_dense#25485, #G_stored#25494, #G_stored#25509, #G_stored#25524, #G_stored#25539, #frontier#25407, #frontier_alt#25418, #unvisited_alt#25434, #unvisited_in_dense#25437, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_23c21d3423ff44d9a9cdecd523124955

# block kernel 53
# arguments: ##frontier#25407_stored#25426 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#25407_stored#25427 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#25418_size#25424 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier_alt#25418_size#25425 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#25407_alt#25482 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#25407_in_dense#25485 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#25494 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25509 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25524 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25539 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#25407 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#25418 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#25434 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#25437 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_est#25428 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_use_dense#25423 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#25407_alt#25482, ##frontier#25407_in_dense#25485, #G_stored#25494, #G_stored#25509, #G_stored#25524, #G_stored#25539, #frontier#25407, #frontier_alt#25418, #frontier_use_dense#25423, #unvisited_alt#25434, #unvisited_in_dense#25437, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_4e68195e08644d98abd5fc651da4f0a5(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25)
        v24[] := min((max(v0[],1) * max(v1[],1)),(v2[] * v3[]))
        v25[] := (v24[] > (0.04 * (v2[] * v3[])))
        return v4,v5,v6,v7,v8,v9,v10,v11,v25,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23
    end
end)

# block kernel 54
# arguments: ##frontier#25407_alt#25482 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#25407_in_dense#25485 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#25494 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25509 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25524 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25539 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#25407 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#25434 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#25437 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#25418 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier_alt#25418_nnz_count#25422 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier_alt#25418_nnz_count#25422_local#29471 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##frontier#25407_alt#25482, ##frontier#25407_in_dense#25485, #G_stored#25494, #G_stored#25509, #G_stored#25524, #G_stored#25539, #frontier#25407, #frontier_alt#25418, #unvisited_alt#25434, #unvisited_in_dense#25437, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ##frontier_alt#25418_nnz_count#25422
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
    Finch.@finch_kernel function kernel_654e712946f3426e9faaa4c7a84f3320(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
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
# arguments: ##frontier_alt#25418_stored#25429 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#25418_stored#25430 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#25418_size#25431 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier_alt#25418_size#25432 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#25407_alt#25482 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#25407_in_dense#25485 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#25494 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25509 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25524 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25539 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#25407 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#25418 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#25434 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#25437 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_use_dense#25423 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_to_sparse#25433 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#25407_alt#25482, ##frontier#25407_in_dense#25485, #G_stored#25494, #G_stored#25509, #G_stored#25524, #G_stored#25539, #frontier#25407, #frontier_alt#25418, #frontier_to_sparse#25433, #frontier_use_dense#25423, #unvisited_alt#25434, #unvisited_in_dense#25437, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_7e24fc53eaa644d78d5517a1f98297d2(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25)
        v24[] := ((v0[] * v1[]) > (0.04 * (v2[] * v3[])))
        v25 .= false
        v25[] <<Finch.initwrite(false)>>= !(v24[])
        return v4,v5,v6,v7,v8,v9,v10,v11,v25,v24,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23
    end
end)

# block kernel 56
# arguments: ##frontier#25407_alt#25482 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#25407_in_dense#25485 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#25494 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25509 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25524 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25539 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#25407 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#25418 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_use_dense#25423 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#25434 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#25437 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##frontier#25407_alt#25482, ##frontier#25407_in_dense#25485, #G_stored#25494, #G_stored#25509, #G_stored#25524, #G_stored#25539, #frontier#25407, #frontier_alt#25418, #frontier_use_dense#25423, #unvisited_alt#25434, #unvisited_in_dense#25437, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_e5364288eeb249ecb99ff60bcb0bc038(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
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
# arguments: ##frontier#25407_alt#25482 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#25407_in_dense#25485 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#25494 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25509 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25524 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25539 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#25407 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#25418 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_use_dense#25423 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#25434 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#25437 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##frontier#25407_alt#25482, ##frontier#25407_in_dense#25485, #G_stored#25494, #G_stored#25509, #G_stored#25524, #G_stored#25539, #frontier#25407, #frontier_alt#25418, #frontier_use_dense#25423, #unvisited_alt#25434, #unvisited_in_dense#25437, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_e5364288eeb249ecb99ff60bcb0bc038

# block kernel 58
# arguments: ##frontier#25407_stored#25426 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#25407_stored#25427 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#25418_size#25424 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier_alt#25418_size#25425 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#25407_alt#25482 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#25407_in_dense#25485 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#25494 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25509 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25524 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25539 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#25407 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#25418 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#25434 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#25437 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_est#25428 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_use_dense#25423 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#25407_alt#25482, ##frontier#25407_in_dense#25485, #G_stored#25494, #G_stored#25509, #G_stored#25524, #G_stored#25539, #frontier#25407, #frontier_alt#25418, #frontier_use_dense#25423, #unvisited_alt#25434, #unvisited_in_dense#25437, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_4e68195e08644d98abd5fc651da4f0a5

# block kernel 59
# arguments: #frontier#25407 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#25407_alt#25482 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#25407_in_dense#25485 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#25494 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25509 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25524 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25539 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_alt#25434 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#25437 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#25418 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier_alt#25418_nnz_count#25422 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier_alt#25418_nnz_count#25422_local#29835 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##frontier#25407_alt#25482, ##frontier#25407_in_dense#25485, #G_stored#25494, #G_stored#25509, #G_stored#25524, #G_stored#25539, #frontier#25407, #frontier_alt#25418, #unvisited_alt#25434, #unvisited_in_dense#25437, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ##frontier_alt#25418_nnz_count#25422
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
    Finch.@finch_kernel function kernel_00e8fe325f164450afc9ee53b73aa684(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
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
# arguments: ##frontier_alt#25418_stored#25429 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#25418_stored#25430 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#25418_size#25431 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier_alt#25418_size#25432 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#25407_alt#25482 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#25407_in_dense#25485 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#25494 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25509 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25524 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25539 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#25407 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#25418 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#25434 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#25437 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_use_dense#25423 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_to_sparse#25433 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#25407_alt#25482, ##frontier#25407_in_dense#25485, #G_stored#25494, #G_stored#25509, #G_stored#25524, #G_stored#25539, #frontier#25407, #frontier_alt#25418, #frontier_to_sparse#25433, #frontier_use_dense#25423, #unvisited_alt#25434, #unvisited_in_dense#25437, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_7e24fc53eaa644d78d5517a1f98297d2

# block kernel 61
# arguments: #frontier_alt#25418 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#25407_alt#25482 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#25407_in_dense#25485 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#25494 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25509 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25524 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25539 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#25407 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_use_dense#25423 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#25434 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#25437 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##frontier#25407_alt#25482, ##frontier#25407_in_dense#25485, #G_stored#25494, #G_stored#25509, #G_stored#25524, #G_stored#25539, #frontier#25407, #frontier_alt#25418, #frontier_use_dense#25423, #unvisited_alt#25434, #unvisited_in_dense#25437, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_d973c2c4e4bd47eb81f85ce620990f24(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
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
# arguments: #frontier#25407 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#25407_alt#25482 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#25407_in_dense#25485 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#25494 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25509 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25524 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25539 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#25418 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_use_dense#25423 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#25434 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#25437 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##frontier#25407_alt#25482, ##frontier#25407_in_dense#25485, #G_stored#25494, #G_stored#25509, #G_stored#25524, #G_stored#25539, #frontier#25407, #frontier_alt#25418, #frontier_use_dense#25423, #unvisited_alt#25434, #unvisited_in_dense#25437, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_0df5abf26edf42f599ffb778ee0c4e29(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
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
# arguments: #frontier_use_dense#25423 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#25407_alt#25482 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#25407_in_dense#25485 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#25494 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25509 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25524 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25539 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#25407 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#25418 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#25434 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#25437 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_in_dense#25421 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#25407_alt#25482, ##frontier#25407_in_dense#25485, #G_stored#25494, #G_stored#25509, #G_stored#25524, #G_stored#25539, #frontier#25407, #frontier_alt#25418, #frontier_in_dense#25421, #frontier_use_dense#25423, #unvisited_alt#25434, #unvisited_in_dense#25437, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_fbec14001df44ca6b1a4097327232d6f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        v21 .= false
        v21[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v5,v6,v7,v8,v21,v0,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20
    end
end)

# block kernel 64
# arguments: #frontier_alt#25418 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#25407_alt#25482 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#25407_in_dense#25485 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#25494 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25509 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25524 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25539 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#25407 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_in_dense#25421 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#25434 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#25437 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), #nonempty_local#30124 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool)
# produces: ##frontier#25407_alt#25482, ##frontier#25407_in_dense#25485, #G_stored#25494, #G_stored#25509, #G_stored#25524, #G_stored#25539, #frontier#25407, #frontier_alt#25418, #frontier_in_dense#25421, #unvisited_alt#25434, #unvisited_in_dense#25437, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_3b9f8ed786d4498fa1725980c3b885b3(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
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
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#25407_alt#25482 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#25407_in_dense#25485 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#25494 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25509 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25524 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25539 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#25407 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#25418 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_in_dense#25421 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#25434 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#25437 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), #nonempty_local#30198 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool)
# produces: ##frontier#25407_alt#25482, ##frontier#25407_in_dense#25485, #G_stored#25494, #G_stored#25509, #G_stored#25524, #G_stored#25539, #frontier#25407, #frontier_alt#25418, #frontier_in_dense#25421, #unvisited_alt#25434, #unvisited_in_dense#25437, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_e2ee6a3dd51e4019814937f3b36da0dc(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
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
# arguments: #unvisited_in_dense#25437 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#25407_in_dense#25485 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_alt#25481 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#25407_in_dense#25485, #unvisited_in_alt#25481, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_2efa6646b159426696f81cdb0125597f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v10 .= false
        v10[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v10,v2,v3,v4,v5,v6,v7,v8,v9
    end
end)

# block kernel 67
# arguments: bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #condition#25415 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #condition#25415, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_1001c98b76194c9cb122857b8576f59c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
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
# arguments: #W_alt#25547 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #condition#25415 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#25550 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #W_alt#25547, #W_in_dense#25550, #condition#25415, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_1be98e50ac8b4a87b6a1cb2e9d34dc73(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v10[] := false
        return v0,v10,v1,v2,v3,v4,v5,v6,v7,v8,v9
    end
end)

# block kernel 69
# arguments: #W_alt#25547 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#25550 :: FiberTensorFType(ElementLevelFType(fv=False)), #condition#25415 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#25563 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_in_dense#25566 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #W_alt#25547, #W_in_dense#25550, #condition#25415, #upd_alt#25563, #upd_in_dense#25566, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_f7bfa3face624c068a40eb76e07e7ee0(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12[] := false
        return v0,v1,v2,v3,v12,v4,v5,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 70
# arguments: d :: FiberTensorFType(ElementLevelFType(fv=0)), #H_slice#25401 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), #H_size#25402 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#25403 :: FiberTensorFType(ElementLevelFType(fv=0)), #W_alt#25547 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_alt#25563 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #init_arg#25416 :: FiberTensorFType(ElementLevelFType(fv=0)), ##init_arg#25416_local#30398 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: #H_size#25402, #H_size#25403, #H_slice#25401, #W_alt#25547, #upd_alt#25563, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_bde62a78767b4789b773b24871495dcd(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v18,v19)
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
# arguments: ##H_slice#25401_stored#25555 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##H_slice#25401_stored#25556 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##W_alt#25547_size#25553 :: FiberTensorFType(ElementLevelFType(fv=0)), ##W_alt#25547_size#25554 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#25402 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#25403 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_slice#25401 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #W_alt#25547 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_alt#25563 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #W_est#25557 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #W_use_dense#25552 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #H_size#25402, #H_size#25403, #H_slice#25401, #W_alt#25547, #W_use_dense#25552, #upd_alt#25563, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_f802556c00bd451391c5b8b1c011bf59(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v17[] := min((v0[] * v1[]),(v2[] * v3[]))
        v18[] := (v17[] > (0.04 * (v2[] * v3[])))
        return v4,v5,v6,v7,v18,v8,v9,v10,v11,v12,v13,v14,v15,v16
    end
end)

# block kernel 72
# arguments: #H_slice#25401 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #H_size#25402 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#25403 :: FiberTensorFType(ElementLevelFType(fv=0)), #upd_alt#25563 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #W_alt#25547 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##W_alt#25547_nnz_count#25551 :: FiberTensorFType(ElementLevelFType(fv=0)), ###W_alt#25547_nnz_count#25551_local#30507 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: #H_size#25402, #H_size#25403, #W_alt#25547, #upd_alt#25563, G, H, W, bc_update, d, nS0, paths, upd, ##W_alt#25547_nnz_count#25551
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
    Finch.@finch_kernel function kernel_8a9a3c60086d44c89b080f550705ef04(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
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
# arguments: ##W_alt#25547_stored#25558 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##W_alt#25547_stored#25559 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##W_alt#25547_size#25560 :: FiberTensorFType(ElementLevelFType(fv=0)), ##W_alt#25547_size#25561 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#25402 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#25403 :: FiberTensorFType(ElementLevelFType(fv=0)), #W_alt#25547 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_alt#25563 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #W_use_dense#25552 :: FiberTensorFType(ElementLevelFType(fv=False)), #W_to_sparse#25562 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #H_size#25402, #H_size#25403, #W_alt#25547, #W_to_sparse#25562, #W_use_dense#25552, #upd_alt#25563, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_ced3c085bb47408f9af654f3729c04a2(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v16[] := ((v0[] * v1[]) > (0.04 * (v2[] * v3[])))
        v17 .= false
        v17[] <<Finch.initwrite(false)>>= !(v16[])
        return v4,v5,v6,v17,v16,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 74
# arguments: #W_alt#25547 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #H_size#25402 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#25403 :: FiberTensorFType(ElementLevelFType(fv=0)), #W_use_dense#25552 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#25563 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: #H_size#25402, #H_size#25403, #W_alt#25547, #W_use_dense#25552, #upd_alt#25563, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_021a6591398e40e084681934b8fdda20(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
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
# arguments: #H_slice#25401 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #H_size#25402 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#25403 :: FiberTensorFType(ElementLevelFType(fv=0)), #W_alt#25547 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_use_dense#25552 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#25563 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: #H_size#25402, #H_size#25403, #W_alt#25547, #W_use_dense#25552, #upd_alt#25563, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_9ce72cbae5c9473db37572ac29d388fd(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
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
# arguments: #W_use_dense#25552 :: FiberTensorFType(ElementLevelFType(fv=False)), #H_size#25402 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#25403 :: FiberTensorFType(ElementLevelFType(fv=0)), #W_alt#25547 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_alt#25563 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#25550 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #H_size#25402, #H_size#25403, #W_alt#25547, #W_in_dense#25550, #W_use_dense#25552, #upd_alt#25563, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_95d56446dcce44bd9d2b3a8d5d8ddf54(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v13,v0,v4,v5,v6,v7,v8,v9,v10,v11,v12
    end
end)

# block kernel 77
# arguments: d :: FiberTensorFType(ElementLevelFType(fv=0)), #H_slice#25404 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), #W_alt#25547 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#25550 :: FiberTensorFType(ElementLevelFType(fv=False)), #W_use_dense#25552 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#25563 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #init_arg#25417 :: FiberTensorFType(ElementLevelFType(fv=0)), ##init_arg#25417_local#30751 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: #H_slice#25404, #W_alt#25547, #W_in_dense#25550, #W_use_dense#25552, #upd_alt#25563, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_e5a716639aa540c6bf975b5fd1806f36(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v18,v19)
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
# arguments: ##H_slice#25404_stored#25571 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##H_slice#25404_stored#25572 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##upd_alt#25563_size#25569 :: FiberTensorFType(ElementLevelFType(fv=0)), ##upd_alt#25563_size#25570 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_slice#25404 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #W_alt#25547 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#25550 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#25563 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_est#25573 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #upd_use_dense#25568 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #H_slice#25404, #W_alt#25547, #W_in_dense#25550, #upd_alt#25563, #upd_use_dense#25568, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_ecaa25a7390e4a0a8dfee420e287b5f6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v16[] := min((v0[] * v1[]),(v2[] * v3[]))
        v17[] := (v16[] > (0.04 * (v2[] * v3[])))
        return v4,v5,v6,v7,v17,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 79
# arguments: #H_slice#25404 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #W_alt#25547 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#25550 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_alt#25563 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##upd_alt#25563_nnz_count#25567 :: FiberTensorFType(ElementLevelFType(fv=0)), ###upd_alt#25563_nnz_count#25567_local#30859 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: #W_alt#25547, #W_in_dense#25550, #upd_alt#25563, G, H, W, bc_update, d, nS0, paths, upd, ##upd_alt#25563_nnz_count#25567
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
    Finch.@finch_kernel function kernel_8ab2d136b3db4703bbfa1fff3987d4d2(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v17)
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
# arguments: ##upd_alt#25563_stored#25574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##upd_alt#25563_stored#25575 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##upd_alt#25563_size#25576 :: FiberTensorFType(ElementLevelFType(fv=0)), ##upd_alt#25563_size#25577 :: FiberTensorFType(ElementLevelFType(fv=0)), #W_alt#25547 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#25550 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#25563 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_use_dense#25568 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_to_sparse#25578 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #W_alt#25547, #W_in_dense#25550, #upd_alt#25563, #upd_to_sparse#25578, #upd_use_dense#25568, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_db2cd1d64da448f59c88550dca19b510(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v15[] := ((v0[] * v1[]) > (0.04 * (v2[] * v3[])))
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= !(v15[])
        return v4,v5,v6,v16,v15,v7,v8,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 81
# arguments: #upd_alt#25563 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_alt#25547 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#25550 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_use_dense#25568 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: #W_alt#25547, #W_in_dense#25550, #upd_alt#25563, #upd_use_dense#25568, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_0c2d49ad18a64a91ae34da1cb29792d6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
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
# arguments: #H_slice#25404 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #W_alt#25547 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#25550 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#25563 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_use_dense#25568 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: #W_alt#25547, #W_in_dense#25550, #upd_alt#25563, #upd_use_dense#25568, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_d7aea315a1fa4cb1a14ce5c6648bad58(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v16)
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
# arguments: #upd_use_dense#25568 :: FiberTensorFType(ElementLevelFType(fv=False)), #W_alt#25547 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#25550 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#25563 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_in_dense#25566 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #W_alt#25547, #W_in_dense#25550, #upd_alt#25563, #upd_in_dense#25566, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_1ab7ce19417a42939f716621580c4f9d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v12,v4,v5,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 84
# arguments: ##H_slice#25404_stored#25582 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##H_slice#25404_stored#25583 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##upd_alt#25563_size#25580 :: FiberTensorFType(ElementLevelFType(fv=0)), ##upd_alt#25563_size#25581 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_slice#25404 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #W_alt#25547 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#25550 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#25563 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_est#25584 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #upd_use_dense#25579 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #H_slice#25404, #W_alt#25547, #W_in_dense#25550, #upd_alt#25563, #upd_use_dense#25579, G, H, W, bc_update, d, nS0, paths, upd
# reuses kernel_ecaa25a7390e4a0a8dfee420e287b5f6

# block kernel 85
# arguments: #H_slice#25404 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #W_alt#25547 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#25550 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_alt#25563 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##upd_alt#25563_nnz_count#25567 :: FiberTensorFType(ElementLevelFType(fv=0)), ###upd_alt#25563_nnz_count#25567_local#31152 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: #W_alt#25547, #W_in_dense#25550, #upd_alt#25563, G, H, W, bc_update, d, nS0, paths, upd, ##upd_alt#25563_nnz_count#25567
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
    Finch.@finch_kernel function kernel_11a7050687374b6599b190bdba3cb08a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v17)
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
# arguments: ##upd_alt#25563_stored#25585 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##upd_alt#25563_stored#25586 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##upd_alt#25563_size#25587 :: FiberTensorFType(ElementLevelFType(fv=0)), ##upd_alt#25563_size#25588 :: FiberTensorFType(ElementLevelFType(fv=0)), #W_alt#25547 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#25550 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#25563 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_use_dense#25579 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_to_sparse#25589 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #W_alt#25547, #W_in_dense#25550, #upd_alt#25563, #upd_to_sparse#25589, #upd_use_dense#25579, G, H, W, bc_update, d, nS0, paths, upd
# reuses kernel_db2cd1d64da448f59c88550dca19b510

# block kernel 87
# arguments: #upd_alt#25563 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_alt#25547 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#25550 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_use_dense#25579 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: #W_alt#25547, #W_in_dense#25550, #upd_alt#25563, #upd_use_dense#25579, G, H, W, bc_update, d, nS0, paths, upd
# reuses kernel_0c2d49ad18a64a91ae34da1cb29792d6

# block kernel 88
# arguments: #H_slice#25404 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #W_alt#25547 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#25550 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#25563 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_use_dense#25579 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: #W_alt#25547, #W_in_dense#25550, #upd_alt#25563, #upd_use_dense#25579, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_bce629cdcaed4bf393a82f25d1f528ef(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v16)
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
# arguments: #upd_use_dense#25579 :: FiberTensorFType(ElementLevelFType(fv=False)), #W_alt#25547 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#25550 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#25563 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_in_dense#25566 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #W_alt#25547, #W_in_dense#25550, #upd_alt#25563, #upd_in_dense#25566, G, H, W, bc_update, d, nS0, paths, upd
# reuses kernel_1ab7ce19417a42939f716621580c4f9d

# block kernel 90
# arguments: bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_alt#25563 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_alt#25547 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#25550 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_in_dense#25566 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: #W_alt#25547, #W_in_dense#25550, #upd_alt#25563, #upd_in_dense#25566, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_9bf9bf524bfd49ddaf5a5afe3fd12d40(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        for v29 = 1:v12
            for v30 = 1:v13
                v0[v30,v29] += (v1[v30,v29] * v2[v30,v29])
            end
        end
        return v3,v4,v1,v5,v6,v7,v8,v0,v9,v10,v2,v11
    end
end)

# block kernel 91
# arguments: bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_alt#25547 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#25550 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#25563 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_in_dense#25566 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #W_alt#25547, #W_in_dense#25550, #upd_alt#25563, #upd_in_dense#25566, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_78ac94c285af4edb99c5a2ab21a0e51e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        for v29 = 1:v12
            for v30 = 1:v13
                v0[v30,v29] += (v1[v30,v29] * v2[v30,v29])
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v0,v10,v11,v2,v1
    end
end)

# block kernel 92
# arguments: d :: FiberTensorFType(ElementLevelFType(fv=0)), #W_alt#25547 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#25550 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#25563 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_in_dense#25566 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #d#25412 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#25415 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #W_alt#25547, #W_in_dense#25550, #condition#25415, #upd_alt#25563, #upd_in_dense#25566, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_6bd5a287a9fa451db18c1f71928956ff(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v12[] := (v0[] - 1)
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= (v12[] > 2)
        return v1,v2,v13,v3,v4,v5,v6,v7,v8,v12,v9,v10,v11
    end
end)

# block kernel 93
# arguments: bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), centrality :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #centrality#25410 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #nS0_local#31486 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: centrality
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v4 = Finch.Scalar{0, Int64}(0)
        v5 = 1
        v6 = 1
    Finch.@finch_kernel function kernel_77795358fc404b86a4e28bb1c566a8c6(v0,v1,v2,v3,v4,v5,v6)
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
    local nS0, nG0, paths, H, unvisited, _unvisited_nnz_count_25438, bc_update, W, upd, frontier, d, nonempty, __unvisited_nnz_count_25438_local_25639, _init_arg_25408, _init_arg_25409, _frontier_25407, _init_arg_25419, _init_arg_25420, _frontier_alt_25418, __frontier_alt_25418_nnz_count_25422, _frontier_in_dense_25421, _init_arg_25435, _init_arg_25436, _unvisited_alt_25434, _unvisited_in_dense_25437, _init_arg_25483, _init_arg_25484, __frontier_25407_alt_25482, ___frontier_25407_alt_25482_nnz_count_25486, __frontier_25407_in_dense_25485, _G_stored_25494, _G_stored_25509, _G_stored_25524, _G_stored_25539, _init_arg_25414, __init_arg_25414_local_25941, _unvisited_size_25440, _unvisited_size_25441, _unvisited_stored_25442, _unvisited_stored_25443, _unvisited_est_25444, _unvisited_use_dense_25439, _unvisited_nnz_delta_26154, __unvisited_nnz_delta_26154_local_26224, _unvisited_stored_25445, _unvisited_stored_25446, _unvisited_size_25447, _unvisited_size_25448, _unvisited_to_sparse_25449, _unvisited_size_25450, _unvisited_size_25451, __unvisited_alt_25434_stored_25452, __unvisited_alt_25434_stored_25453, _unvisited_est_25454, __unvisited_nnz_count_25438_local_26568, _unvisited_stored_25455, _unvisited_stored_25456, _unvisited_size_25457, _unvisited_size_25458, _unvisited_to_sparse_25459, ___frontier_25407_alt_25482_size_25488, ___frontier_25407_alt_25482_size_25489, __frontier_alt_25418_size_25490, _unvisited_stored_25491, __frontier_alt_25418_size_25492, _G_size_25493, _unvisited_stored_25495, __frontier_25407_est_25496, __frontier_25407_use_dense_25487, ____frontier_25407_alt_25482_nnz_count_25486_local_26925, ___frontier_25407_alt_25482_stored_25497, ___frontier_25407_alt_25482_stored_25498, ___frontier_25407_alt_25482_size_25499, ___frontier_25407_alt_25482_size_25500, __frontier_25407_to_sparse_25501, ___frontier_25407_alt_25482_size_25503, ___frontier_25407_alt_25482_size_25504, __frontier_alt_25418_size_25505, __unvisited_alt_25434_size_25506, __frontier_alt_25418_size_25507, _G_size_25508, __unvisited_alt_25434_stored_25510, __frontier_25407_est_25511, __frontier_25407_use_dense_25502, ____frontier_25407_alt_25482_nnz_count_25486_local_27356, ___frontier_25407_alt_25482_stored_25512, ___frontier_25407_alt_25482_stored_25513, ___frontier_25407_alt_25482_size_25514, ___frontier_25407_alt_25482_size_25515, __frontier_25407_to_sparse_25516, __init_arg_25414_local_26013, _unvisited_size_25461, _unvisited_size_25462, _unvisited_stored_25463, _unvisited_stored_25464, _unvisited_est_25465, _unvisited_use_dense_25460, _unvisited_nnz_delta_27774, __unvisited_nnz_delta_27774_local_27844, _unvisited_stored_25466, _unvisited_stored_25467, _unvisited_size_25468, _unvisited_size_25469, _unvisited_to_sparse_25470, _unvisited_size_25471, _unvisited_size_25472, __unvisited_alt_25434_stored_25473, __unvisited_alt_25434_stored_25474, _unvisited_est_25475, __unvisited_nnz_count_25438_local_28188, _unvisited_stored_25476, _unvisited_stored_25477, _unvisited_size_25478, _unvisited_size_25479, _unvisited_to_sparse_25480, ___frontier_25407_alt_25482_size_25518, ___frontier_25407_alt_25482_size_25519, _frontier_stored_25520, _unvisited_stored_25521, _frontier_stored_25522, _G_size_25523, _unvisited_stored_25525, __frontier_25407_est_25526, __frontier_25407_use_dense_25517, ____frontier_25407_alt_25482_nnz_count_25486_local_28545, ___frontier_25407_alt_25482_stored_25527, ___frontier_25407_alt_25482_stored_25528, ___frontier_25407_alt_25482_size_25529, ___frontier_25407_alt_25482_size_25530, __frontier_25407_to_sparse_25531, ___frontier_25407_alt_25482_size_25533, ___frontier_25407_alt_25482_size_25534, _frontier_stored_25535, __unvisited_alt_25434_size_25536, _frontier_stored_25537, _G_size_25538, __unvisited_alt_25434_stored_25540, __frontier_25407_est_25541, __frontier_25407_use_dense_25532, ____frontier_25407_alt_25482_nnz_count_25486_local_28976, ___frontier_25407_alt_25482_stored_25542, ___frontier_25407_alt_25482_stored_25543, ___frontier_25407_alt_25482_size_25544, ___frontier_25407_alt_25482_size_25545, __frontier_25407_to_sparse_25546, __frontier_alt_25418_size_25424, __frontier_alt_25418_size_25425, __frontier_25407_stored_25426, __frontier_25407_stored_25427, _frontier_est_25428, _frontier_use_dense_25423, ___frontier_alt_25418_nnz_count_25422_local_29471, __frontier_alt_25418_stored_25429, __frontier_alt_25418_stored_25430, __frontier_alt_25418_size_25431, __frontier_alt_25418_size_25432, _frontier_to_sparse_25433, ___frontier_alt_25418_nnz_count_25422_local_29835, _nonempty_local_30124, _nonempty_local_30198, _unvisited_in_alt_25481, _condition_25415, _init_arg_25548, _init_arg_25549, _W_alt_25547, __W_alt_25547_nnz_count_25551, _W_in_dense_25550, _init_arg_25564, _init_arg_25565, _upd_alt_25563, __upd_alt_25563_nnz_count_25567, _upd_in_dense_25566, _H_size_25402, _H_size_25403, _H_slice_25401, _init_arg_25416, __init_arg_25416_local_30398, __W_alt_25547_size_25553, __W_alt_25547_size_25554, __H_slice_25401_stored_25555, __H_slice_25401_stored_25556, _W_est_25557, _W_use_dense_25552, ___W_alt_25547_nnz_count_25551_local_30507, __W_alt_25547_stored_25558, __W_alt_25547_stored_25559, __W_alt_25547_size_25560, __W_alt_25547_size_25561, _W_to_sparse_25562, _H_slice_25404, _init_arg_25417, __init_arg_25417_local_30751, __upd_alt_25563_size_25569, __upd_alt_25563_size_25570, __H_slice_25404_stored_25571, __H_slice_25404_stored_25572, _upd_est_25573, _upd_use_dense_25568, ___upd_alt_25563_nnz_count_25567_local_30859, __upd_alt_25563_stored_25574, __upd_alt_25563_stored_25575, __upd_alt_25563_size_25576, __upd_alt_25563_size_25577, _upd_to_sparse_25578, __upd_alt_25563_size_25580, __upd_alt_25563_size_25581, __H_slice_25404_stored_25582, __H_slice_25404_stored_25583, _upd_est_25584, _upd_use_dense_25579, ___upd_alt_25563_nnz_count_25567_local_31152, __upd_alt_25563_stored_25585, __upd_alt_25563_stored_25586, __upd_alt_25563_size_25587, __upd_alt_25563_size_25588, _upd_to_sparse_25589, _d_25412, centrality, _centrality_25410, _nS0_local_31486
    glam_args = (G, S, )
    nS0 = glam_size(S, 0)
    nG0 = glam_size(G, 0)
    paths = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(nS0[]) * Int(nG0[]))), Int(nG0[])), Int(nS0[])))
    H = Finch.Tensor(Finch.SparseHashLevel{Int64}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, fill(Bool(false), 0)), Int(nG0[]), Finch.PlusOneVector(zeros(Int64, 0 * Int(nS0[]) + 1)), Finch.PlusOneVector(Int64[])), Int(nS0[])), Int(nG0[]), 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(zeros(Int64, 2)), UInt8[], Int64[], Tuple{Int64,Int64,UInt8}[], Int64[], zeros(Int, 1)))
    unvisited = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(nS0[]) * Int(nG0[]))), Int(nG0[])), Int(nS0[])))
    _unvisited_nnz_count_25438 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
    _unvisited_nnz_count_25438 = glam_release!(_unvisited_nnz_count_25438, glam_args)
    bc_update = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(nS0[]) * Int(nG0[]))), Int(nG0[])), Int(nS0[])))
    W = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(nS0[]) * Int(nG0[]))), Int(nG0[]), Finch.PlusOneVector(zeros(Int64, Int(nS0[]) + 1)), zeros(Bool, Int(nS0[]) * Int(nG0[])), Finch.PlusOneVector(Int64[])), Int(nS0[])))
    upd = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(nS0[]) * Int(nG0[]))), Int(nG0[]), Finch.PlusOneVector(zeros(Int64, Int(nS0[]) + 1)), zeros(Bool, Int(nS0[]) * Int(nG0[])), Finch.PlusOneVector(Int64[])), Int(nS0[])))
    nG0 = glam_release!(nG0, glam_args)
    frontier = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(S, 0), finch_size(S, 1), ))
    d = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    nonempty = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    _unvisited_nnz_count_25438 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    __unvisited_nnz_count_25438_local_25639 = Finch.Scalar{0, Int64}(0)
    (G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, _unvisited_nnz_count_25438, ) = kernel_a27ceba2b6b941fd94ba247bce13547f(S, paths, unvisited, G, H, W, bc_update, nS0, upd, frontier, d, nonempty, _unvisited_nnz_count_25438, __unvisited_nnz_count_25438_local_25639, finch_size(S, 0), finch_size(S, 1), finch_size(unvisited, 0), finch_size(unvisited, 1))
    __unvisited_nnz_count_25438_local_25639 = glam_release!(__unvisited_nnz_count_25438_local_25639, glam_args)
    _init_arg_25408 = glam_size(frontier, 0)
    _init_arg_25409 = glam_size(frontier, 1)
    _frontier_25407 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(_init_arg_25408[]) * Int(_init_arg_25409[]))), Int(_init_arg_25409[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_25408[]) + 1)), zeros(Bool, Int(_init_arg_25408[]) * Int(_init_arg_25409[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_25408[])))
    _init_arg_25408 = glam_release!(_init_arg_25408, glam_args)
    _init_arg_25409 = glam_release!(_init_arg_25409, glam_args)
    _init_arg_25419 = glam_size(frontier, 0)
    _init_arg_25420 = glam_size(frontier, 1)
    _frontier_alt_25418 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(_init_arg_25419[]) * Int(_init_arg_25420[]))), Int(_init_arg_25420[])), Int(_init_arg_25419[])))
    _init_arg_25419 = glam_release!(_init_arg_25419, glam_args)
    _init_arg_25420 = glam_release!(_init_arg_25420, glam_args)
    __frontier_alt_25418_nnz_count_25422 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
    __frontier_alt_25418_nnz_count_25422 = glam_release!(__frontier_alt_25418_nnz_count_25422, glam_args)
    _frontier_in_dense_25421 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (_frontier_25407, _frontier_alt_25418, _frontier_in_dense_25421, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, ) = kernel_2950f19c6e6e41e5a8feb3befc2e3e0f(_frontier_25407, _frontier_alt_25418, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, _frontier_in_dense_25421)
    _init_arg_25435 = glam_size(unvisited, 0)
    _init_arg_25436 = glam_size(unvisited, 1)
    _unvisited_alt_25434 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_25435[]) * Int(_init_arg_25436[]))), Int(_init_arg_25436[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_25435[]) + 1)), zeros(Bool, Int(_init_arg_25435[]) * Int(_init_arg_25436[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_25435[])))
    _init_arg_25435 = glam_release!(_init_arg_25435, glam_args)
    _init_arg_25436 = glam_release!(_init_arg_25436, glam_args)
    _unvisited_in_dense_25437 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (_frontier_25407, _frontier_alt_25418, _frontier_in_dense_25421, _unvisited_alt_25434, _unvisited_in_dense_25437, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, ) = kernel_616dfd87aaa54407b82b70eda0297492(_frontier_25407, _frontier_alt_25418, _frontier_in_dense_25421, _unvisited_alt_25434, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, _unvisited_in_dense_25437)
    _init_arg_25483 = glam_size(_frontier_25407, 0)
    _init_arg_25484 = glam_size(_frontier_25407, 1)
    __frontier_25407_alt_25482 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(_init_arg_25483[]) * Int(_init_arg_25484[]))), Int(_init_arg_25484[])), Int(_init_arg_25483[])))
    _init_arg_25483 = glam_release!(_init_arg_25483, glam_args)
    _init_arg_25484 = glam_release!(_init_arg_25484, glam_args)
    ___frontier_25407_alt_25482_nnz_count_25486 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
    __frontier_25407_in_dense_25485 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (__frontier_25407_alt_25482, __frontier_25407_in_dense_25485, _frontier_25407, _frontier_alt_25418, _frontier_in_dense_25421, _unvisited_alt_25434, _unvisited_in_dense_25437, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, ) = kernel_c2677875b13c4847ab3d06edcfd0a5c4(__frontier_25407_alt_25482, _frontier_25407, _frontier_alt_25418, _frontier_in_dense_25421, _unvisited_alt_25434, _unvisited_in_dense_25437, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, __frontier_25407_in_dense_25485)
    _G_stored_25494 = glam_dimension_size(G, 1)
    _G_stored_25509 = glam_dimension_size(G, 1)
    _G_stored_25524 = glam_dimension_size(G, 1)
    _G_stored_25539 = glam_dimension_size(G, 1)
    while nonempty[]
        nonempty = glam_release!(nonempty, glam_args)
        (__frontier_25407_alt_25482, _G_stored_25494, _G_stored_25509, _G_stored_25524, _G_stored_25539, _frontier_25407, _frontier_alt_25418, _frontier_in_dense_25421, _unvisited_alt_25434, _unvisited_in_dense_25437, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_0e94c6318a8142d6b19398a41fb356a0(d, __frontier_25407_alt_25482, _G_stored_25494, _G_stored_25509, _G_stored_25524, _G_stored_25539, _frontier_25407, _frontier_alt_25418, _frontier_in_dense_25421, _unvisited_alt_25434, _unvisited_in_dense_25437, G, H, W, bc_update, frontier, nS0, paths, unvisited, upd)
        __frontier_25407_in_dense_25485 = glam_release!(__frontier_25407_in_dense_25485, glam_args)
        if _frontier_in_dense_25421[]
            _frontier_in_dense_25421 = glam_release!(_frontier_in_dense_25421, glam_args)
            _init_arg_25414 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            __init_arg_25414_local_25941 = Finch.Scalar{0, Int64}(0)
            (__frontier_25407_alt_25482, _G_stored_25494, _G_stored_25509, _G_stored_25524, _G_stored_25539, _frontier_25407, _frontier_alt_25418, _unvisited_alt_25434, _unvisited_in_dense_25437, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_32ca2a16aad3415bac8945e9ce6f08e1(paths, _frontier_alt_25418, d, H, __frontier_25407_alt_25482, _G_stored_25494, _G_stored_25509, _G_stored_25524, _G_stored_25539, _frontier_25407, _unvisited_alt_25434, _unvisited_in_dense_25437, G, W, bc_update, frontier, nS0, unvisited, upd, _init_arg_25414, __init_arg_25414_local_25941, finch_size(paths, 0), finch_size(paths, 1))
            __init_arg_25414_local_25941 = glam_release!(__init_arg_25414_local_25941, glam_args)
            _init_arg_25414 = glam_release!(_init_arg_25414, glam_args)
            if _unvisited_in_dense_25437[]
                _unvisited_in_dense_25437 = glam_release!(_unvisited_in_dense_25437, glam_args)
                _unvisited_size_25440 = glam_size(unvisited, 0)
                _unvisited_size_25441 = glam_size(unvisited, 1)
                _unvisited_stored_25442 = glam_nnz(unvisited, _unvisited_nnz_count_25438, 0)
                _unvisited_stored_25443 = glam_nnz(unvisited, _unvisited_nnz_count_25438, 1)
                _unvisited_est_25444 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _unvisited_use_dense_25439 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_25407_alt_25482, _G_stored_25494, _G_stored_25509, _G_stored_25524, _G_stored_25539, _frontier_25407, _frontier_alt_25418, _unvisited_alt_25434, _unvisited_use_dense_25439, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_069e988646ed44b6bd6bb3e543731f0b(_unvisited_stored_25442, _unvisited_stored_25443, _unvisited_size_25440, _unvisited_size_25441, __frontier_25407_alt_25482, _G_stored_25494, _G_stored_25509, _G_stored_25524, _G_stored_25539, _frontier_25407, _frontier_alt_25418, _unvisited_alt_25434, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_est_25444, _unvisited_use_dense_25439)
                _unvisited_est_25444 = glam_release!(_unvisited_est_25444, glam_args)
                _unvisited_size_25440 = glam_release!(_unvisited_size_25440, glam_args)
                _unvisited_size_25441 = glam_release!(_unvisited_size_25441, glam_args)
                _unvisited_stored_25442 = glam_release!(_unvisited_stored_25442, glam_args)
                _unvisited_stored_25443 = glam_release!(_unvisited_stored_25443, glam_args)
                if _unvisited_use_dense_25439[]
                    _unvisited_nnz_delta_26154 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    __unvisited_nnz_delta_26154_local_26224 = Finch.Scalar{0, Int64}(0)
                    (__frontier_25407_alt_25482, _G_stored_25494, _G_stored_25509, _G_stored_25524, _G_stored_25539, _frontier_25407, _frontier_alt_25418, _unvisited_alt_25434, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_nnz_count_25438, ) = kernel_59c6b5b9ed9e44d29537706c39b6841c(unvisited, _frontier_alt_25418, __frontier_25407_alt_25482, _G_stored_25494, _G_stored_25509, _G_stored_25524, _G_stored_25539, _frontier_25407, _unvisited_alt_25434, G, H, W, bc_update, d, frontier, nS0, paths, upd, _unvisited_nnz_count_25438, _unvisited_nnz_delta_26154, __unvisited_nnz_delta_26154_local_26224, finch_size(unvisited, 0), finch_size(unvisited, 1))
                    __unvisited_nnz_delta_26154_local_26224 = glam_release!(__unvisited_nnz_delta_26154_local_26224, glam_args)
                    _unvisited_nnz_delta_26154 = glam_release!(_unvisited_nnz_delta_26154, glam_args)
                    _unvisited_use_dense_25439 = glam_release!(_unvisited_use_dense_25439, glam_args)
                    _unvisited_stored_25445 = glam_nnz(unvisited, _unvisited_nnz_count_25438, 0)
                    _unvisited_stored_25446 = glam_nnz(unvisited, _unvisited_nnz_count_25438, 1)
                    _unvisited_size_25447 = glam_size(unvisited, 0)
                    _unvisited_size_25448 = glam_size(unvisited, 1)
                    _unvisited_use_dense_25439 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _unvisited_to_sparse_25449 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__frontier_25407_alt_25482, _G_stored_25494, _G_stored_25509, _G_stored_25524, _G_stored_25539, _frontier_25407, _frontier_alt_25418, _unvisited_alt_25434, _unvisited_to_sparse_25449, _unvisited_use_dense_25439, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_dc40ba8235264e3ea81f9a80cb97f5e2(_unvisited_stored_25445, _unvisited_stored_25446, _unvisited_size_25447, _unvisited_size_25448, __frontier_25407_alt_25482, _G_stored_25494, _G_stored_25509, _G_stored_25524, _G_stored_25539, _frontier_25407, _frontier_alt_25418, _unvisited_alt_25434, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_use_dense_25439, _unvisited_to_sparse_25449)
                    _unvisited_size_25447 = glam_release!(_unvisited_size_25447, glam_args)
                    _unvisited_size_25448 = glam_release!(_unvisited_size_25448, glam_args)
                    _unvisited_stored_25445 = glam_release!(_unvisited_stored_25445, glam_args)
                    _unvisited_stored_25446 = glam_release!(_unvisited_stored_25446, glam_args)
                    if _unvisited_to_sparse_25449[]
                        _unvisited_to_sparse_25449 = glam_release!(_unvisited_to_sparse_25449, glam_args)
                        _unvisited_alt_25434 = glam_release!(_unvisited_alt_25434, glam_args)
                        _unvisited_alt_25434 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(unvisited, 0), finch_size(unvisited, 1), ))
                        (__frontier_25407_alt_25482, _G_stored_25494, _G_stored_25509, _G_stored_25524, _G_stored_25539, _frontier_25407, _frontier_alt_25418, _unvisited_alt_25434, _unvisited_use_dense_25439, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_0401df293416444da86c3839e425e6fa(unvisited, __frontier_25407_alt_25482, _G_stored_25494, _G_stored_25509, _G_stored_25524, _G_stored_25539, _frontier_25407, _frontier_alt_25418, _unvisited_use_dense_25439, G, H, W, bc_update, d, frontier, nS0, paths, upd, _unvisited_alt_25434, finch_size(unvisited, 0), finch_size(unvisited, 1))
                    else
                        _unvisited_to_sparse_25449 = glam_release!(_unvisited_to_sparse_25449, glam_args)
                    end
                else
                    _unvisited_alt_25434 = glam_release!(_unvisited_alt_25434, glam_args)
                    _unvisited_alt_25434 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(unvisited, 0), finch_size(unvisited, 1), ))
                    (__frontier_25407_alt_25482, _G_stored_25494, _G_stored_25509, _G_stored_25524, _G_stored_25539, _frontier_25407, _frontier_alt_25418, _unvisited_alt_25434, _unvisited_use_dense_25439, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_320e67201f1f4485beb0323c49577777(unvisited, _frontier_alt_25418, __frontier_25407_alt_25482, _G_stored_25494, _G_stored_25509, _G_stored_25524, _G_stored_25539, _frontier_25407, _unvisited_use_dense_25439, G, H, W, bc_update, d, frontier, nS0, paths, upd, _unvisited_alt_25434, finch_size(unvisited, 0), finch_size(unvisited, 1))
                end
            else
                _unvisited_in_dense_25437 = glam_release!(_unvisited_in_dense_25437, glam_args)
                _unvisited_size_25450 = glam_size(unvisited, 0)
                _unvisited_size_25451 = glam_size(unvisited, 1)
                __unvisited_alt_25434_stored_25452 = glam_dimension_size(_unvisited_alt_25434, 0)
                __unvisited_alt_25434_stored_25453 = glam_dimension_size(_unvisited_alt_25434, 1)
                _unvisited_est_25454 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _unvisited_use_dense_25439 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_25407_alt_25482, _G_stored_25494, _G_stored_25509, _G_stored_25524, _G_stored_25539, _frontier_25407, _frontier_alt_25418, _unvisited_alt_25434, _unvisited_use_dense_25439, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_069e988646ed44b6bd6bb3e543731f0b(__unvisited_alt_25434_stored_25452, __unvisited_alt_25434_stored_25453, _unvisited_size_25450, _unvisited_size_25451, __frontier_25407_alt_25482, _G_stored_25494, _G_stored_25509, _G_stored_25524, _G_stored_25539, _frontier_25407, _frontier_alt_25418, _unvisited_alt_25434, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_est_25454, _unvisited_use_dense_25439)
                __unvisited_alt_25434_stored_25452 = glam_release!(__unvisited_alt_25434_stored_25452, glam_args)
                __unvisited_alt_25434_stored_25453 = glam_release!(__unvisited_alt_25434_stored_25453, glam_args)
                _unvisited_est_25454 = glam_release!(_unvisited_est_25454, glam_args)
                _unvisited_size_25450 = glam_release!(_unvisited_size_25450, glam_args)
                _unvisited_size_25451 = glam_release!(_unvisited_size_25451, glam_args)
                if _unvisited_use_dense_25439[]
                    _unvisited_nnz_count_25438 = glam_release!(_unvisited_nnz_count_25438, glam_args)
                    unvisited = glam_release!(unvisited, glam_args)
                    unvisited = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_unvisited_alt_25434, 0), finch_size(_unvisited_alt_25434, 1), ))
                    _unvisited_nnz_count_25438 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    __unvisited_nnz_count_25438_local_26568 = Finch.Scalar{0, Int64}(0)
                    (__frontier_25407_alt_25482, _G_stored_25494, _G_stored_25509, _G_stored_25524, _G_stored_25539, _frontier_25407, _frontier_alt_25418, _unvisited_alt_25434, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_nnz_count_25438, ) = kernel_beb57833d1b74a37baad5821c966acea(_unvisited_alt_25434, _frontier_alt_25418, __frontier_25407_alt_25482, _G_stored_25494, _G_stored_25509, _G_stored_25524, _G_stored_25539, _frontier_25407, G, H, W, bc_update, d, frontier, nS0, paths, upd, unvisited, _unvisited_nnz_count_25438, __unvisited_nnz_count_25438_local_26568, finch_size(_unvisited_alt_25434, 0), finch_size(_unvisited_alt_25434, 1))
                    __unvisited_nnz_count_25438_local_26568 = glam_release!(__unvisited_nnz_count_25438_local_26568, glam_args)
                    _unvisited_use_dense_25439 = glam_release!(_unvisited_use_dense_25439, glam_args)
                    _unvisited_stored_25455 = glam_nnz(unvisited, _unvisited_nnz_count_25438, 0)
                    _unvisited_stored_25456 = glam_nnz(unvisited, _unvisited_nnz_count_25438, 1)
                    _unvisited_size_25457 = glam_size(unvisited, 0)
                    _unvisited_size_25458 = glam_size(unvisited, 1)
                    _unvisited_use_dense_25439 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _unvisited_to_sparse_25459 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__frontier_25407_alt_25482, _G_stored_25494, _G_stored_25509, _G_stored_25524, _G_stored_25539, _frontier_25407, _frontier_alt_25418, _unvisited_alt_25434, _unvisited_to_sparse_25459, _unvisited_use_dense_25439, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_dc40ba8235264e3ea81f9a80cb97f5e2(_unvisited_stored_25455, _unvisited_stored_25456, _unvisited_size_25457, _unvisited_size_25458, __frontier_25407_alt_25482, _G_stored_25494, _G_stored_25509, _G_stored_25524, _G_stored_25539, _frontier_25407, _frontier_alt_25418, _unvisited_alt_25434, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_use_dense_25439, _unvisited_to_sparse_25459)
                    _unvisited_size_25457 = glam_release!(_unvisited_size_25457, glam_args)
                    _unvisited_size_25458 = glam_release!(_unvisited_size_25458, glam_args)
                    _unvisited_stored_25455 = glam_release!(_unvisited_stored_25455, glam_args)
                    _unvisited_stored_25456 = glam_release!(_unvisited_stored_25456, glam_args)
                    if _unvisited_to_sparse_25459[]
                        _unvisited_to_sparse_25459 = glam_release!(_unvisited_to_sparse_25459, glam_args)
                        _unvisited_alt_25434 = glam_release!(_unvisited_alt_25434, glam_args)
                        _unvisited_alt_25434 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(unvisited, 0), finch_size(unvisited, 1), ))
                        (__frontier_25407_alt_25482, _G_stored_25494, _G_stored_25509, _G_stored_25524, _G_stored_25539, _frontier_25407, _frontier_alt_25418, _unvisited_alt_25434, _unvisited_use_dense_25439, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_0401df293416444da86c3839e425e6fa(unvisited, __frontier_25407_alt_25482, _G_stored_25494, _G_stored_25509, _G_stored_25524, _G_stored_25539, _frontier_25407, _frontier_alt_25418, _unvisited_use_dense_25439, G, H, W, bc_update, d, frontier, nS0, paths, upd, _unvisited_alt_25434, finch_size(unvisited, 0), finch_size(unvisited, 1))
                    else
                        _unvisited_to_sparse_25459 = glam_release!(_unvisited_to_sparse_25459, glam_args)
                    end
                else
                    (__frontier_25407_alt_25482, _G_stored_25494, _G_stored_25509, _G_stored_25524, _G_stored_25539, _frontier_25407, _frontier_alt_25418, _unvisited_alt_25434, _unvisited_use_dense_25439, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_ca958e7282394b1bbc0cb39eea0c6585(_unvisited_alt_25434, _frontier_alt_25418, __frontier_25407_alt_25482, _G_stored_25494, _G_stored_25509, _G_stored_25524, _G_stored_25539, _frontier_25407, _unvisited_use_dense_25439, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, finch_size(_unvisited_alt_25434, 0), finch_size(_unvisited_alt_25434, 1))
                end
            end
            _unvisited_in_dense_25437 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__frontier_25407_alt_25482, _G_stored_25494, _G_stored_25509, _G_stored_25524, _G_stored_25539, _frontier_25407, _frontier_alt_25418, _unvisited_alt_25434, _unvisited_in_dense_25437, _unvisited_use_dense_25439, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_4b558ae4cdf3471c8c55aca000fa4bed(_unvisited_use_dense_25439, __frontier_25407_alt_25482, _G_stored_25494, _G_stored_25509, _G_stored_25524, _G_stored_25539, _frontier_25407, _frontier_alt_25418, _unvisited_alt_25434, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_in_dense_25437)
            if _unvisited_use_dense_25439[]
                _unvisited_use_dense_25439 = glam_release!(_unvisited_use_dense_25439, glam_args)
                ___frontier_25407_alt_25482_size_25488 = glam_size(__frontier_25407_alt_25482, 0)
                ___frontier_25407_alt_25482_size_25489 = glam_size(__frontier_25407_alt_25482, 1)
                __frontier_alt_25418_size_25490 = glam_size(_frontier_alt_25418, 0)
                _unvisited_stored_25491 = glam_nnz(unvisited, _unvisited_nnz_count_25438, 0)
                __frontier_alt_25418_size_25492 = glam_size(_frontier_alt_25418, 1)
                _G_size_25493 = glam_size(G, 0)
                _unvisited_stored_25495 = glam_nnz(unvisited, _unvisited_nnz_count_25438, 1)
                __frontier_25407_est_25496 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                __frontier_25407_use_dense_25487 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_25407_alt_25482, __frontier_25407_use_dense_25487, _G_stored_25494, _G_stored_25509, _G_stored_25524, _G_stored_25539, _frontier_25407, _frontier_alt_25418, _unvisited_alt_25434, _unvisited_in_dense_25437, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_e189405055d141a292744c123833b1e9(__frontier_alt_25418_size_25490, _unvisited_stored_25491, __frontier_alt_25418_size_25492, _G_size_25493, _G_stored_25494, _unvisited_stored_25495, ___frontier_25407_alt_25482_size_25488, ___frontier_25407_alt_25482_size_25489, __frontier_25407_alt_25482, _G_stored_25509, _G_stored_25524, _G_stored_25539, _frontier_25407, _frontier_alt_25418, _unvisited_alt_25434, _unvisited_in_dense_25437, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_25407_est_25496, __frontier_25407_use_dense_25487)
                ___frontier_25407_alt_25482_size_25488 = glam_release!(___frontier_25407_alt_25482_size_25488, glam_args)
                ___frontier_25407_alt_25482_size_25489 = glam_release!(___frontier_25407_alt_25482_size_25489, glam_args)
                __frontier_25407_est_25496 = glam_release!(__frontier_25407_est_25496, glam_args)
                __frontier_alt_25418_size_25490 = glam_release!(__frontier_alt_25418_size_25490, glam_args)
                __frontier_alt_25418_size_25492 = glam_release!(__frontier_alt_25418_size_25492, glam_args)
                _G_size_25493 = glam_release!(_G_size_25493, glam_args)
                _unvisited_stored_25491 = glam_release!(_unvisited_stored_25491, glam_args)
                _unvisited_stored_25495 = glam_release!(_unvisited_stored_25495, glam_args)
                if __frontier_25407_use_dense_25487[]
                    ___frontier_25407_alt_25482_nnz_count_25486 = glam_release!(___frontier_25407_alt_25482_nnz_count_25486, glam_args)
                    __frontier_25407_alt_25482 = glam_release!(__frontier_25407_alt_25482, glam_args)
                    __frontier_25407_alt_25482 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_frontier_alt_25418, 0), finch_size(G, 1), ))
                    ___frontier_25407_alt_25482_nnz_count_25486 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    ____frontier_25407_alt_25482_nnz_count_25486_local_26925 = Finch.Scalar{0, Int64}(0)
                    (__frontier_25407_alt_25482, _G_stored_25494, _G_stored_25509, _G_stored_25524, _G_stored_25539, _frontier_25407, _frontier_alt_25418, _unvisited_alt_25434, _unvisited_in_dense_25437, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ___frontier_25407_alt_25482_nnz_count_25486, ) = kernel_f77ae10c59194fb4b9eb238aa0a586bc(_frontier_alt_25418, G, unvisited, _G_stored_25494, _G_stored_25509, _G_stored_25524, _G_stored_25539, _frontier_25407, _unvisited_alt_25434, _unvisited_in_dense_25437, H, W, bc_update, d, frontier, nS0, paths, upd, __frontier_25407_alt_25482, ___frontier_25407_alt_25482_nnz_count_25486, ____frontier_25407_alt_25482_nnz_count_25486_local_26925, finch_size(_frontier_alt_25418, 0), finch_size(_frontier_alt_25418, 1), finch_size(G, 1))
                    ____frontier_25407_alt_25482_nnz_count_25486_local_26925 = glam_release!(____frontier_25407_alt_25482_nnz_count_25486_local_26925, glam_args)
                    __frontier_25407_use_dense_25487 = glam_release!(__frontier_25407_use_dense_25487, glam_args)
                    ___frontier_25407_alt_25482_stored_25497 = glam_nnz(__frontier_25407_alt_25482, ___frontier_25407_alt_25482_nnz_count_25486, 0)
                    ___frontier_25407_alt_25482_stored_25498 = glam_nnz(__frontier_25407_alt_25482, ___frontier_25407_alt_25482_nnz_count_25486, 1)
                    ___frontier_25407_alt_25482_size_25499 = glam_size(__frontier_25407_alt_25482, 0)
                    ___frontier_25407_alt_25482_size_25500 = glam_size(__frontier_25407_alt_25482, 1)
                    __frontier_25407_use_dense_25487 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __frontier_25407_to_sparse_25501 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__frontier_25407_alt_25482, __frontier_25407_to_sparse_25501, __frontier_25407_use_dense_25487, _G_stored_25494, _G_stored_25509, _G_stored_25524, _G_stored_25539, _frontier_25407, _frontier_alt_25418, _unvisited_alt_25434, _unvisited_in_dense_25437, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_81d21c84433b409681b412465027f784(___frontier_25407_alt_25482_stored_25497, ___frontier_25407_alt_25482_stored_25498, ___frontier_25407_alt_25482_size_25499, ___frontier_25407_alt_25482_size_25500, __frontier_25407_alt_25482, _G_stored_25494, _G_stored_25509, _G_stored_25524, _G_stored_25539, _frontier_25407, _frontier_alt_25418, _unvisited_alt_25434, _unvisited_in_dense_25437, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_25407_use_dense_25487, __frontier_25407_to_sparse_25501)
                    ___frontier_25407_alt_25482_size_25499 = glam_release!(___frontier_25407_alt_25482_size_25499, glam_args)
                    ___frontier_25407_alt_25482_size_25500 = glam_release!(___frontier_25407_alt_25482_size_25500, glam_args)
                    ___frontier_25407_alt_25482_stored_25497 = glam_release!(___frontier_25407_alt_25482_stored_25497, glam_args)
                    ___frontier_25407_alt_25482_stored_25498 = glam_release!(___frontier_25407_alt_25482_stored_25498, glam_args)
                    if __frontier_25407_to_sparse_25501[]
                        __frontier_25407_to_sparse_25501 = glam_release!(__frontier_25407_to_sparse_25501, glam_args)
                        _frontier_25407 = glam_release!(_frontier_25407, glam_args)
                        _frontier_25407 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_25407_alt_25482, 0), finch_size(__frontier_25407_alt_25482, 1), ))
                        (__frontier_25407_alt_25482, __frontier_25407_use_dense_25487, _G_stored_25494, _G_stored_25509, _G_stored_25524, _G_stored_25539, _frontier_25407, _frontier_alt_25418, _unvisited_alt_25434, _unvisited_in_dense_25437, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_e6acfa9cae764914b3d1b2cf692577d7(__frontier_25407_alt_25482, __frontier_25407_use_dense_25487, _G_stored_25494, _G_stored_25509, _G_stored_25524, _G_stored_25539, _frontier_alt_25418, _unvisited_alt_25434, _unvisited_in_dense_25437, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_25407, finch_size(__frontier_25407_alt_25482, 0), finch_size(__frontier_25407_alt_25482, 1))
                    else
                        __frontier_25407_to_sparse_25501 = glam_release!(__frontier_25407_to_sparse_25501, glam_args)
                    end
                else
                    _frontier_25407 = glam_release!(_frontier_25407, glam_args)
                    _frontier_25407 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_frontier_alt_25418, 0), finch_size(G, 1), ))
                    (__frontier_25407_alt_25482, __frontier_25407_use_dense_25487, _G_stored_25494, _G_stored_25509, _G_stored_25524, _G_stored_25539, _frontier_25407, _frontier_alt_25418, _unvisited_alt_25434, _unvisited_in_dense_25437, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_f42f78874b484348b0e474d69c526e83(_frontier_alt_25418, G, unvisited, __frontier_25407_alt_25482, __frontier_25407_use_dense_25487, _G_stored_25494, _G_stored_25509, _G_stored_25524, _G_stored_25539, _unvisited_alt_25434, _unvisited_in_dense_25437, H, W, bc_update, d, frontier, nS0, paths, upd, _frontier_25407, finch_size(_frontier_alt_25418, 0), finch_size(_frontier_alt_25418, 1), finch_size(G, 1))
                end
                __frontier_25407_in_dense_25485 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_25407_alt_25482, __frontier_25407_in_dense_25485, _G_stored_25494, _G_stored_25509, _G_stored_25524, _G_stored_25539, _frontier_25407, _frontier_alt_25418, _unvisited_alt_25434, _unvisited_in_dense_25437, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_23c21d3423ff44d9a9cdecd523124955(__frontier_25407_use_dense_25487, __frontier_25407_alt_25482, _G_stored_25494, _G_stored_25509, _G_stored_25524, _G_stored_25539, _frontier_25407, _frontier_alt_25418, _unvisited_alt_25434, _unvisited_in_dense_25437, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_25407_in_dense_25485)
                __frontier_25407_use_dense_25487 = glam_release!(__frontier_25407_use_dense_25487, glam_args)
            else
                _unvisited_use_dense_25439 = glam_release!(_unvisited_use_dense_25439, glam_args)
                ___frontier_25407_alt_25482_size_25503 = glam_size(__frontier_25407_alt_25482, 0)
                ___frontier_25407_alt_25482_size_25504 = glam_size(__frontier_25407_alt_25482, 1)
                __frontier_alt_25418_size_25505 = glam_size(_frontier_alt_25418, 0)
                __unvisited_alt_25434_size_25506 = glam_size(_unvisited_alt_25434, 0)
                __frontier_alt_25418_size_25507 = glam_size(_frontier_alt_25418, 1)
                _G_size_25508 = glam_size(G, 0)
                __unvisited_alt_25434_stored_25510 = glam_dimension_size(_unvisited_alt_25434, 1)
                __frontier_25407_est_25511 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                __frontier_25407_use_dense_25502 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_25407_alt_25482, __frontier_25407_use_dense_25502, _G_stored_25494, _G_stored_25509, _G_stored_25524, _G_stored_25539, _frontier_25407, _frontier_alt_25418, _unvisited_alt_25434, _unvisited_in_dense_25437, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_e5d59061551640bdb2b8086fb60018e3(__frontier_alt_25418_size_25505, __unvisited_alt_25434_size_25506, __frontier_alt_25418_size_25507, _G_size_25508, _G_stored_25509, __unvisited_alt_25434_stored_25510, ___frontier_25407_alt_25482_size_25503, ___frontier_25407_alt_25482_size_25504, __frontier_25407_alt_25482, _G_stored_25494, _G_stored_25524, _G_stored_25539, _frontier_25407, _frontier_alt_25418, _unvisited_alt_25434, _unvisited_in_dense_25437, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_25407_est_25511, __frontier_25407_use_dense_25502)
                ___frontier_25407_alt_25482_size_25503 = glam_release!(___frontier_25407_alt_25482_size_25503, glam_args)
                ___frontier_25407_alt_25482_size_25504 = glam_release!(___frontier_25407_alt_25482_size_25504, glam_args)
                __frontier_25407_est_25511 = glam_release!(__frontier_25407_est_25511, glam_args)
                __frontier_alt_25418_size_25505 = glam_release!(__frontier_alt_25418_size_25505, glam_args)
                __frontier_alt_25418_size_25507 = glam_release!(__frontier_alt_25418_size_25507, glam_args)
                __unvisited_alt_25434_size_25506 = glam_release!(__unvisited_alt_25434_size_25506, glam_args)
                __unvisited_alt_25434_stored_25510 = glam_release!(__unvisited_alt_25434_stored_25510, glam_args)
                _G_size_25508 = glam_release!(_G_size_25508, glam_args)
                if __frontier_25407_use_dense_25502[]
                    ___frontier_25407_alt_25482_nnz_count_25486 = glam_release!(___frontier_25407_alt_25482_nnz_count_25486, glam_args)
                    __frontier_25407_alt_25482 = glam_release!(__frontier_25407_alt_25482, glam_args)
                    __frontier_25407_alt_25482 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_frontier_alt_25418, 0), finch_size(G, 1), ))
                    ___frontier_25407_alt_25482_nnz_count_25486 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    ____frontier_25407_alt_25482_nnz_count_25486_local_27356 = Finch.Scalar{0, Int64}(0)
                    (__frontier_25407_alt_25482, _G_stored_25494, _G_stored_25509, _G_stored_25524, _G_stored_25539, _frontier_25407, _frontier_alt_25418, _unvisited_alt_25434, _unvisited_in_dense_25437, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ___frontier_25407_alt_25482_nnz_count_25486, ) = kernel_367a07a1e1b241768bd7fbbae73e367b(_frontier_alt_25418, G, _unvisited_alt_25434, _G_stored_25494, _G_stored_25509, _G_stored_25524, _G_stored_25539, _frontier_25407, _unvisited_in_dense_25437, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_25407_alt_25482, ___frontier_25407_alt_25482_nnz_count_25486, ____frontier_25407_alt_25482_nnz_count_25486_local_27356, finch_size(_frontier_alt_25418, 0), finch_size(_frontier_alt_25418, 1), finch_size(G, 1))
                    ____frontier_25407_alt_25482_nnz_count_25486_local_27356 = glam_release!(____frontier_25407_alt_25482_nnz_count_25486_local_27356, glam_args)
                    __frontier_25407_use_dense_25502 = glam_release!(__frontier_25407_use_dense_25502, glam_args)
                    ___frontier_25407_alt_25482_stored_25512 = glam_nnz(__frontier_25407_alt_25482, ___frontier_25407_alt_25482_nnz_count_25486, 0)
                    ___frontier_25407_alt_25482_stored_25513 = glam_nnz(__frontier_25407_alt_25482, ___frontier_25407_alt_25482_nnz_count_25486, 1)
                    ___frontier_25407_alt_25482_size_25514 = glam_size(__frontier_25407_alt_25482, 0)
                    ___frontier_25407_alt_25482_size_25515 = glam_size(__frontier_25407_alt_25482, 1)
                    __frontier_25407_use_dense_25502 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __frontier_25407_to_sparse_25516 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__frontier_25407_alt_25482, __frontier_25407_to_sparse_25516, __frontier_25407_use_dense_25502, _G_stored_25494, _G_stored_25509, _G_stored_25524, _G_stored_25539, _frontier_25407, _frontier_alt_25418, _unvisited_alt_25434, _unvisited_in_dense_25437, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_81d21c84433b409681b412465027f784(___frontier_25407_alt_25482_stored_25512, ___frontier_25407_alt_25482_stored_25513, ___frontier_25407_alt_25482_size_25514, ___frontier_25407_alt_25482_size_25515, __frontier_25407_alt_25482, _G_stored_25494, _G_stored_25509, _G_stored_25524, _G_stored_25539, _frontier_25407, _frontier_alt_25418, _unvisited_alt_25434, _unvisited_in_dense_25437, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_25407_use_dense_25502, __frontier_25407_to_sparse_25516)
                    ___frontier_25407_alt_25482_size_25514 = glam_release!(___frontier_25407_alt_25482_size_25514, glam_args)
                    ___frontier_25407_alt_25482_size_25515 = glam_release!(___frontier_25407_alt_25482_size_25515, glam_args)
                    ___frontier_25407_alt_25482_stored_25512 = glam_release!(___frontier_25407_alt_25482_stored_25512, glam_args)
                    ___frontier_25407_alt_25482_stored_25513 = glam_release!(___frontier_25407_alt_25482_stored_25513, glam_args)
                    if __frontier_25407_to_sparse_25516[]
                        __frontier_25407_to_sparse_25516 = glam_release!(__frontier_25407_to_sparse_25516, glam_args)
                        _frontier_25407 = glam_release!(_frontier_25407, glam_args)
                        _frontier_25407 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_25407_alt_25482, 0), finch_size(__frontier_25407_alt_25482, 1), ))
                        (__frontier_25407_alt_25482, __frontier_25407_use_dense_25502, _G_stored_25494, _G_stored_25509, _G_stored_25524, _G_stored_25539, _frontier_25407, _frontier_alt_25418, _unvisited_alt_25434, _unvisited_in_dense_25437, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_e6acfa9cae764914b3d1b2cf692577d7(__frontier_25407_alt_25482, __frontier_25407_use_dense_25502, _G_stored_25494, _G_stored_25509, _G_stored_25524, _G_stored_25539, _frontier_alt_25418, _unvisited_alt_25434, _unvisited_in_dense_25437, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_25407, finch_size(__frontier_25407_alt_25482, 0), finch_size(__frontier_25407_alt_25482, 1))
                    else
                        __frontier_25407_to_sparse_25516 = glam_release!(__frontier_25407_to_sparse_25516, glam_args)
                    end
                else
                    _frontier_25407 = glam_release!(_frontier_25407, glam_args)
                    _frontier_25407 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_frontier_alt_25418, 0), finch_size(G, 1), ))
                    (__frontier_25407_alt_25482, __frontier_25407_use_dense_25502, _G_stored_25494, _G_stored_25509, _G_stored_25524, _G_stored_25539, _frontier_25407, _frontier_alt_25418, _unvisited_alt_25434, _unvisited_in_dense_25437, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_6e7d806d4d5d45fc80c824c989c9f138(_frontier_alt_25418, G, _unvisited_alt_25434, __frontier_25407_alt_25482, __frontier_25407_use_dense_25502, _G_stored_25494, _G_stored_25509, _G_stored_25524, _G_stored_25539, _unvisited_in_dense_25437, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_25407, finch_size(_frontier_alt_25418, 0), finch_size(_frontier_alt_25418, 1), finch_size(G, 1))
                end
                __frontier_25407_in_dense_25485 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_25407_alt_25482, __frontier_25407_in_dense_25485, _G_stored_25494, _G_stored_25509, _G_stored_25524, _G_stored_25539, _frontier_25407, _frontier_alt_25418, _unvisited_alt_25434, _unvisited_in_dense_25437, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_23c21d3423ff44d9a9cdecd523124955(__frontier_25407_use_dense_25502, __frontier_25407_alt_25482, _G_stored_25494, _G_stored_25509, _G_stored_25524, _G_stored_25539, _frontier_25407, _frontier_alt_25418, _unvisited_alt_25434, _unvisited_in_dense_25437, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_25407_in_dense_25485)
                __frontier_25407_use_dense_25502 = glam_release!(__frontier_25407_use_dense_25502, glam_args)
            end
        else
            _frontier_in_dense_25421 = glam_release!(_frontier_in_dense_25421, glam_args)
            _init_arg_25414 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            __init_arg_25414_local_26013 = Finch.Scalar{0, Int64}(0)
            (__frontier_25407_alt_25482, _G_stored_25494, _G_stored_25509, _G_stored_25524, _G_stored_25539, _frontier_25407, _frontier_alt_25418, _unvisited_alt_25434, _unvisited_in_dense_25437, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_343c051d892d48c78467b087942b5326(paths, frontier, d, H, __frontier_25407_alt_25482, _G_stored_25494, _G_stored_25509, _G_stored_25524, _G_stored_25539, _frontier_25407, _frontier_alt_25418, _unvisited_alt_25434, _unvisited_in_dense_25437, G, W, bc_update, nS0, unvisited, upd, _init_arg_25414, __init_arg_25414_local_26013, finch_size(paths, 0), finch_size(paths, 1))
            __init_arg_25414_local_26013 = glam_release!(__init_arg_25414_local_26013, glam_args)
            _init_arg_25414 = glam_release!(_init_arg_25414, glam_args)
            if _unvisited_in_dense_25437[]
                _unvisited_in_dense_25437 = glam_release!(_unvisited_in_dense_25437, glam_args)
                _unvisited_size_25461 = glam_size(unvisited, 0)
                _unvisited_size_25462 = glam_size(unvisited, 1)
                _unvisited_stored_25463 = glam_nnz(unvisited, _unvisited_nnz_count_25438, 0)
                _unvisited_stored_25464 = glam_nnz(unvisited, _unvisited_nnz_count_25438, 1)
                _unvisited_est_25465 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _unvisited_use_dense_25460 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_25407_alt_25482, _G_stored_25494, _G_stored_25509, _G_stored_25524, _G_stored_25539, _frontier_25407, _frontier_alt_25418, _unvisited_alt_25434, _unvisited_use_dense_25460, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_069e988646ed44b6bd6bb3e543731f0b(_unvisited_stored_25463, _unvisited_stored_25464, _unvisited_size_25461, _unvisited_size_25462, __frontier_25407_alt_25482, _G_stored_25494, _G_stored_25509, _G_stored_25524, _G_stored_25539, _frontier_25407, _frontier_alt_25418, _unvisited_alt_25434, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_est_25465, _unvisited_use_dense_25460)
                _unvisited_est_25465 = glam_release!(_unvisited_est_25465, glam_args)
                _unvisited_size_25461 = glam_release!(_unvisited_size_25461, glam_args)
                _unvisited_size_25462 = glam_release!(_unvisited_size_25462, glam_args)
                _unvisited_stored_25463 = glam_release!(_unvisited_stored_25463, glam_args)
                _unvisited_stored_25464 = glam_release!(_unvisited_stored_25464, glam_args)
                if _unvisited_use_dense_25460[]
                    _unvisited_nnz_delta_27774 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    __unvisited_nnz_delta_27774_local_27844 = Finch.Scalar{0, Int64}(0)
                    (__frontier_25407_alt_25482, _G_stored_25494, _G_stored_25509, _G_stored_25524, _G_stored_25539, _frontier_25407, _frontier_alt_25418, _unvisited_alt_25434, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_nnz_count_25438, ) = kernel_aea8ad164fc5488f8c51747064fa9bd2(unvisited, frontier, __frontier_25407_alt_25482, _G_stored_25494, _G_stored_25509, _G_stored_25524, _G_stored_25539, _frontier_25407, _frontier_alt_25418, _unvisited_alt_25434, G, H, W, bc_update, d, nS0, paths, upd, _unvisited_nnz_count_25438, _unvisited_nnz_delta_27774, __unvisited_nnz_delta_27774_local_27844, finch_size(unvisited, 0), finch_size(unvisited, 1))
                    __unvisited_nnz_delta_27774_local_27844 = glam_release!(__unvisited_nnz_delta_27774_local_27844, glam_args)
                    _unvisited_nnz_delta_27774 = glam_release!(_unvisited_nnz_delta_27774, glam_args)
                    _unvisited_use_dense_25460 = glam_release!(_unvisited_use_dense_25460, glam_args)
                    _unvisited_stored_25466 = glam_nnz(unvisited, _unvisited_nnz_count_25438, 0)
                    _unvisited_stored_25467 = glam_nnz(unvisited, _unvisited_nnz_count_25438, 1)
                    _unvisited_size_25468 = glam_size(unvisited, 0)
                    _unvisited_size_25469 = glam_size(unvisited, 1)
                    _unvisited_use_dense_25460 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _unvisited_to_sparse_25470 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__frontier_25407_alt_25482, _G_stored_25494, _G_stored_25509, _G_stored_25524, _G_stored_25539, _frontier_25407, _frontier_alt_25418, _unvisited_alt_25434, _unvisited_to_sparse_25470, _unvisited_use_dense_25460, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_dc40ba8235264e3ea81f9a80cb97f5e2(_unvisited_stored_25466, _unvisited_stored_25467, _unvisited_size_25468, _unvisited_size_25469, __frontier_25407_alt_25482, _G_stored_25494, _G_stored_25509, _G_stored_25524, _G_stored_25539, _frontier_25407, _frontier_alt_25418, _unvisited_alt_25434, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_use_dense_25460, _unvisited_to_sparse_25470)
                    _unvisited_size_25468 = glam_release!(_unvisited_size_25468, glam_args)
                    _unvisited_size_25469 = glam_release!(_unvisited_size_25469, glam_args)
                    _unvisited_stored_25466 = glam_release!(_unvisited_stored_25466, glam_args)
                    _unvisited_stored_25467 = glam_release!(_unvisited_stored_25467, glam_args)
                    if _unvisited_to_sparse_25470[]
                        _unvisited_to_sparse_25470 = glam_release!(_unvisited_to_sparse_25470, glam_args)
                        _unvisited_alt_25434 = glam_release!(_unvisited_alt_25434, glam_args)
                        _unvisited_alt_25434 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(unvisited, 0), finch_size(unvisited, 1), ))
                        (__frontier_25407_alt_25482, _G_stored_25494, _G_stored_25509, _G_stored_25524, _G_stored_25539, _frontier_25407, _frontier_alt_25418, _unvisited_alt_25434, _unvisited_use_dense_25460, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_0401df293416444da86c3839e425e6fa(unvisited, __frontier_25407_alt_25482, _G_stored_25494, _G_stored_25509, _G_stored_25524, _G_stored_25539, _frontier_25407, _frontier_alt_25418, _unvisited_use_dense_25460, G, H, W, bc_update, d, frontier, nS0, paths, upd, _unvisited_alt_25434, finch_size(unvisited, 0), finch_size(unvisited, 1))
                    else
                        _unvisited_to_sparse_25470 = glam_release!(_unvisited_to_sparse_25470, glam_args)
                    end
                else
                    _unvisited_alt_25434 = glam_release!(_unvisited_alt_25434, glam_args)
                    _unvisited_alt_25434 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(unvisited, 0), finch_size(unvisited, 1), ))
                    (__frontier_25407_alt_25482, _G_stored_25494, _G_stored_25509, _G_stored_25524, _G_stored_25539, _frontier_25407, _frontier_alt_25418, _unvisited_alt_25434, _unvisited_use_dense_25460, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_11cca8bd778245b2b8a50be717978fa4(unvisited, frontier, __frontier_25407_alt_25482, _G_stored_25494, _G_stored_25509, _G_stored_25524, _G_stored_25539, _frontier_25407, _frontier_alt_25418, _unvisited_use_dense_25460, G, H, W, bc_update, d, nS0, paths, upd, _unvisited_alt_25434, finch_size(unvisited, 0), finch_size(unvisited, 1))
                end
            else
                _unvisited_in_dense_25437 = glam_release!(_unvisited_in_dense_25437, glam_args)
                _unvisited_size_25471 = glam_size(unvisited, 0)
                _unvisited_size_25472 = glam_size(unvisited, 1)
                __unvisited_alt_25434_stored_25473 = glam_dimension_size(_unvisited_alt_25434, 0)
                __unvisited_alt_25434_stored_25474 = glam_dimension_size(_unvisited_alt_25434, 1)
                _unvisited_est_25475 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _unvisited_use_dense_25460 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_25407_alt_25482, _G_stored_25494, _G_stored_25509, _G_stored_25524, _G_stored_25539, _frontier_25407, _frontier_alt_25418, _unvisited_alt_25434, _unvisited_use_dense_25460, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_069e988646ed44b6bd6bb3e543731f0b(__unvisited_alt_25434_stored_25473, __unvisited_alt_25434_stored_25474, _unvisited_size_25471, _unvisited_size_25472, __frontier_25407_alt_25482, _G_stored_25494, _G_stored_25509, _G_stored_25524, _G_stored_25539, _frontier_25407, _frontier_alt_25418, _unvisited_alt_25434, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_est_25475, _unvisited_use_dense_25460)
                __unvisited_alt_25434_stored_25473 = glam_release!(__unvisited_alt_25434_stored_25473, glam_args)
                __unvisited_alt_25434_stored_25474 = glam_release!(__unvisited_alt_25434_stored_25474, glam_args)
                _unvisited_est_25475 = glam_release!(_unvisited_est_25475, glam_args)
                _unvisited_size_25471 = glam_release!(_unvisited_size_25471, glam_args)
                _unvisited_size_25472 = glam_release!(_unvisited_size_25472, glam_args)
                if _unvisited_use_dense_25460[]
                    _unvisited_nnz_count_25438 = glam_release!(_unvisited_nnz_count_25438, glam_args)
                    unvisited = glam_release!(unvisited, glam_args)
                    unvisited = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_unvisited_alt_25434, 0), finch_size(_unvisited_alt_25434, 1), ))
                    _unvisited_nnz_count_25438 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    __unvisited_nnz_count_25438_local_28188 = Finch.Scalar{0, Int64}(0)
                    (__frontier_25407_alt_25482, _G_stored_25494, _G_stored_25509, _G_stored_25524, _G_stored_25539, _frontier_25407, _frontier_alt_25418, _unvisited_alt_25434, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_nnz_count_25438, ) = kernel_b2425a3fcffa4d09a72244be8fd001d2(_unvisited_alt_25434, frontier, __frontier_25407_alt_25482, _G_stored_25494, _G_stored_25509, _G_stored_25524, _G_stored_25539, _frontier_25407, _frontier_alt_25418, G, H, W, bc_update, d, nS0, paths, upd, unvisited, _unvisited_nnz_count_25438, __unvisited_nnz_count_25438_local_28188, finch_size(_unvisited_alt_25434, 0), finch_size(_unvisited_alt_25434, 1))
                    __unvisited_nnz_count_25438_local_28188 = glam_release!(__unvisited_nnz_count_25438_local_28188, glam_args)
                    _unvisited_use_dense_25460 = glam_release!(_unvisited_use_dense_25460, glam_args)
                    _unvisited_stored_25476 = glam_nnz(unvisited, _unvisited_nnz_count_25438, 0)
                    _unvisited_stored_25477 = glam_nnz(unvisited, _unvisited_nnz_count_25438, 1)
                    _unvisited_size_25478 = glam_size(unvisited, 0)
                    _unvisited_size_25479 = glam_size(unvisited, 1)
                    _unvisited_use_dense_25460 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _unvisited_to_sparse_25480 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__frontier_25407_alt_25482, _G_stored_25494, _G_stored_25509, _G_stored_25524, _G_stored_25539, _frontier_25407, _frontier_alt_25418, _unvisited_alt_25434, _unvisited_to_sparse_25480, _unvisited_use_dense_25460, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_dc40ba8235264e3ea81f9a80cb97f5e2(_unvisited_stored_25476, _unvisited_stored_25477, _unvisited_size_25478, _unvisited_size_25479, __frontier_25407_alt_25482, _G_stored_25494, _G_stored_25509, _G_stored_25524, _G_stored_25539, _frontier_25407, _frontier_alt_25418, _unvisited_alt_25434, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_use_dense_25460, _unvisited_to_sparse_25480)
                    _unvisited_size_25478 = glam_release!(_unvisited_size_25478, glam_args)
                    _unvisited_size_25479 = glam_release!(_unvisited_size_25479, glam_args)
                    _unvisited_stored_25476 = glam_release!(_unvisited_stored_25476, glam_args)
                    _unvisited_stored_25477 = glam_release!(_unvisited_stored_25477, glam_args)
                    if _unvisited_to_sparse_25480[]
                        _unvisited_to_sparse_25480 = glam_release!(_unvisited_to_sparse_25480, glam_args)
                        _unvisited_alt_25434 = glam_release!(_unvisited_alt_25434, glam_args)
                        _unvisited_alt_25434 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(unvisited, 0), finch_size(unvisited, 1), ))
                        (__frontier_25407_alt_25482, _G_stored_25494, _G_stored_25509, _G_stored_25524, _G_stored_25539, _frontier_25407, _frontier_alt_25418, _unvisited_alt_25434, _unvisited_use_dense_25460, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_0401df293416444da86c3839e425e6fa(unvisited, __frontier_25407_alt_25482, _G_stored_25494, _G_stored_25509, _G_stored_25524, _G_stored_25539, _frontier_25407, _frontier_alt_25418, _unvisited_use_dense_25460, G, H, W, bc_update, d, frontier, nS0, paths, upd, _unvisited_alt_25434, finch_size(unvisited, 0), finch_size(unvisited, 1))
                    else
                        _unvisited_to_sparse_25480 = glam_release!(_unvisited_to_sparse_25480, glam_args)
                    end
                else
                    (__frontier_25407_alt_25482, _G_stored_25494, _G_stored_25509, _G_stored_25524, _G_stored_25539, _frontier_25407, _frontier_alt_25418, _unvisited_alt_25434, _unvisited_use_dense_25460, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_f6f6d1f252644353a4b8b704f81966aa(_unvisited_alt_25434, frontier, __frontier_25407_alt_25482, _G_stored_25494, _G_stored_25509, _G_stored_25524, _G_stored_25539, _frontier_25407, _frontier_alt_25418, _unvisited_use_dense_25460, G, H, W, bc_update, d, nS0, paths, unvisited, upd, finch_size(_unvisited_alt_25434, 0), finch_size(_unvisited_alt_25434, 1))
                end
            end
            _unvisited_in_dense_25437 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__frontier_25407_alt_25482, _G_stored_25494, _G_stored_25509, _G_stored_25524, _G_stored_25539, _frontier_25407, _frontier_alt_25418, _unvisited_alt_25434, _unvisited_in_dense_25437, _unvisited_use_dense_25460, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_4b558ae4cdf3471c8c55aca000fa4bed(_unvisited_use_dense_25460, __frontier_25407_alt_25482, _G_stored_25494, _G_stored_25509, _G_stored_25524, _G_stored_25539, _frontier_25407, _frontier_alt_25418, _unvisited_alt_25434, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_in_dense_25437)
            if _unvisited_use_dense_25460[]
                _unvisited_use_dense_25460 = glam_release!(_unvisited_use_dense_25460, glam_args)
                ___frontier_25407_alt_25482_size_25518 = glam_size(__frontier_25407_alt_25482, 0)
                ___frontier_25407_alt_25482_size_25519 = glam_size(__frontier_25407_alt_25482, 1)
                _frontier_stored_25520 = glam_dimension_size(frontier, 0)
                _unvisited_stored_25521 = glam_nnz(unvisited, _unvisited_nnz_count_25438, 0)
                _frontier_stored_25522 = glam_dimension_size(frontier, 1)
                _G_size_25523 = glam_size(G, 0)
                _unvisited_stored_25525 = glam_nnz(unvisited, _unvisited_nnz_count_25438, 1)
                __frontier_25407_est_25526 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                __frontier_25407_use_dense_25517 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_25407_alt_25482, __frontier_25407_use_dense_25517, _G_stored_25494, _G_stored_25509, _G_stored_25524, _G_stored_25539, _frontier_25407, _frontier_alt_25418, _unvisited_alt_25434, _unvisited_in_dense_25437, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_7feef5383b9543cca37d294a5514ffa3(_frontier_stored_25520, _unvisited_stored_25521, _frontier_stored_25522, _G_size_25523, _G_stored_25524, _unvisited_stored_25525, ___frontier_25407_alt_25482_size_25518, ___frontier_25407_alt_25482_size_25519, __frontier_25407_alt_25482, _G_stored_25494, _G_stored_25509, _G_stored_25539, _frontier_25407, _frontier_alt_25418, _unvisited_alt_25434, _unvisited_in_dense_25437, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_25407_est_25526, __frontier_25407_use_dense_25517)
                ___frontier_25407_alt_25482_size_25518 = glam_release!(___frontier_25407_alt_25482_size_25518, glam_args)
                ___frontier_25407_alt_25482_size_25519 = glam_release!(___frontier_25407_alt_25482_size_25519, glam_args)
                __frontier_25407_est_25526 = glam_release!(__frontier_25407_est_25526, glam_args)
                _G_size_25523 = glam_release!(_G_size_25523, glam_args)
                _frontier_stored_25520 = glam_release!(_frontier_stored_25520, glam_args)
                _frontier_stored_25522 = glam_release!(_frontier_stored_25522, glam_args)
                _unvisited_stored_25521 = glam_release!(_unvisited_stored_25521, glam_args)
                _unvisited_stored_25525 = glam_release!(_unvisited_stored_25525, glam_args)
                if __frontier_25407_use_dense_25517[]
                    ___frontier_25407_alt_25482_nnz_count_25486 = glam_release!(___frontier_25407_alt_25482_nnz_count_25486, glam_args)
                    __frontier_25407_alt_25482 = glam_release!(__frontier_25407_alt_25482, glam_args)
                    __frontier_25407_alt_25482 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(frontier, 0), finch_size(G, 1), ))
                    ___frontier_25407_alt_25482_nnz_count_25486 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    ____frontier_25407_alt_25482_nnz_count_25486_local_28545 = Finch.Scalar{0, Int64}(0)
                    (__frontier_25407_alt_25482, _G_stored_25494, _G_stored_25509, _G_stored_25524, _G_stored_25539, _frontier_25407, _frontier_alt_25418, _unvisited_alt_25434, _unvisited_in_dense_25437, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ___frontier_25407_alt_25482_nnz_count_25486, ) = kernel_b2e2b458696843869ecdfeaa1c25efa1(frontier, G, unvisited, _G_stored_25494, _G_stored_25509, _G_stored_25524, _G_stored_25539, _frontier_25407, _frontier_alt_25418, _unvisited_alt_25434, _unvisited_in_dense_25437, H, W, bc_update, d, nS0, paths, upd, __frontier_25407_alt_25482, ___frontier_25407_alt_25482_nnz_count_25486, ____frontier_25407_alt_25482_nnz_count_25486_local_28545, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(G, 1))
                    ____frontier_25407_alt_25482_nnz_count_25486_local_28545 = glam_release!(____frontier_25407_alt_25482_nnz_count_25486_local_28545, glam_args)
                    __frontier_25407_use_dense_25517 = glam_release!(__frontier_25407_use_dense_25517, glam_args)
                    ___frontier_25407_alt_25482_stored_25527 = glam_nnz(__frontier_25407_alt_25482, ___frontier_25407_alt_25482_nnz_count_25486, 0)
                    ___frontier_25407_alt_25482_stored_25528 = glam_nnz(__frontier_25407_alt_25482, ___frontier_25407_alt_25482_nnz_count_25486, 1)
                    ___frontier_25407_alt_25482_size_25529 = glam_size(__frontier_25407_alt_25482, 0)
                    ___frontier_25407_alt_25482_size_25530 = glam_size(__frontier_25407_alt_25482, 1)
                    __frontier_25407_use_dense_25517 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __frontier_25407_to_sparse_25531 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__frontier_25407_alt_25482, __frontier_25407_to_sparse_25531, __frontier_25407_use_dense_25517, _G_stored_25494, _G_stored_25509, _G_stored_25524, _G_stored_25539, _frontier_25407, _frontier_alt_25418, _unvisited_alt_25434, _unvisited_in_dense_25437, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_81d21c84433b409681b412465027f784(___frontier_25407_alt_25482_stored_25527, ___frontier_25407_alt_25482_stored_25528, ___frontier_25407_alt_25482_size_25529, ___frontier_25407_alt_25482_size_25530, __frontier_25407_alt_25482, _G_stored_25494, _G_stored_25509, _G_stored_25524, _G_stored_25539, _frontier_25407, _frontier_alt_25418, _unvisited_alt_25434, _unvisited_in_dense_25437, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_25407_use_dense_25517, __frontier_25407_to_sparse_25531)
                    ___frontier_25407_alt_25482_size_25529 = glam_release!(___frontier_25407_alt_25482_size_25529, glam_args)
                    ___frontier_25407_alt_25482_size_25530 = glam_release!(___frontier_25407_alt_25482_size_25530, glam_args)
                    ___frontier_25407_alt_25482_stored_25527 = glam_release!(___frontier_25407_alt_25482_stored_25527, glam_args)
                    ___frontier_25407_alt_25482_stored_25528 = glam_release!(___frontier_25407_alt_25482_stored_25528, glam_args)
                    if __frontier_25407_to_sparse_25531[]
                        __frontier_25407_to_sparse_25531 = glam_release!(__frontier_25407_to_sparse_25531, glam_args)
                        _frontier_25407 = glam_release!(_frontier_25407, glam_args)
                        _frontier_25407 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_25407_alt_25482, 0), finch_size(__frontier_25407_alt_25482, 1), ))
                        (__frontier_25407_alt_25482, __frontier_25407_use_dense_25517, _G_stored_25494, _G_stored_25509, _G_stored_25524, _G_stored_25539, _frontier_25407, _frontier_alt_25418, _unvisited_alt_25434, _unvisited_in_dense_25437, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_e6acfa9cae764914b3d1b2cf692577d7(__frontier_25407_alt_25482, __frontier_25407_use_dense_25517, _G_stored_25494, _G_stored_25509, _G_stored_25524, _G_stored_25539, _frontier_alt_25418, _unvisited_alt_25434, _unvisited_in_dense_25437, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_25407, finch_size(__frontier_25407_alt_25482, 0), finch_size(__frontier_25407_alt_25482, 1))
                    else
                        __frontier_25407_to_sparse_25531 = glam_release!(__frontier_25407_to_sparse_25531, glam_args)
                    end
                else
                    _frontier_25407 = glam_release!(_frontier_25407, glam_args)
                    _frontier_25407 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(frontier, 0), finch_size(G, 1), ))
                    (__frontier_25407_alt_25482, __frontier_25407_use_dense_25517, _G_stored_25494, _G_stored_25509, _G_stored_25524, _G_stored_25539, _frontier_25407, _frontier_alt_25418, _unvisited_alt_25434, _unvisited_in_dense_25437, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_d918525c23114e028b7de18c136c5760(frontier, G, unvisited, __frontier_25407_alt_25482, __frontier_25407_use_dense_25517, _G_stored_25494, _G_stored_25509, _G_stored_25524, _G_stored_25539, _frontier_alt_25418, _unvisited_alt_25434, _unvisited_in_dense_25437, H, W, bc_update, d, nS0, paths, upd, _frontier_25407, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(G, 1))
                end
                __frontier_25407_in_dense_25485 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_25407_alt_25482, __frontier_25407_in_dense_25485, _G_stored_25494, _G_stored_25509, _G_stored_25524, _G_stored_25539, _frontier_25407, _frontier_alt_25418, _unvisited_alt_25434, _unvisited_in_dense_25437, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_23c21d3423ff44d9a9cdecd523124955(__frontier_25407_use_dense_25517, __frontier_25407_alt_25482, _G_stored_25494, _G_stored_25509, _G_stored_25524, _G_stored_25539, _frontier_25407, _frontier_alt_25418, _unvisited_alt_25434, _unvisited_in_dense_25437, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_25407_in_dense_25485)
                __frontier_25407_use_dense_25517 = glam_release!(__frontier_25407_use_dense_25517, glam_args)
            else
                _unvisited_use_dense_25460 = glam_release!(_unvisited_use_dense_25460, glam_args)
                ___frontier_25407_alt_25482_size_25533 = glam_size(__frontier_25407_alt_25482, 0)
                ___frontier_25407_alt_25482_size_25534 = glam_size(__frontier_25407_alt_25482, 1)
                _frontier_stored_25535 = glam_dimension_size(frontier, 0)
                __unvisited_alt_25434_size_25536 = glam_size(_unvisited_alt_25434, 0)
                _frontier_stored_25537 = glam_dimension_size(frontier, 1)
                _G_size_25538 = glam_size(G, 0)
                __unvisited_alt_25434_stored_25540 = glam_dimension_size(_unvisited_alt_25434, 1)
                __frontier_25407_est_25541 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                __frontier_25407_use_dense_25532 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_25407_alt_25482, __frontier_25407_use_dense_25532, _G_stored_25494, _G_stored_25509, _G_stored_25524, _G_stored_25539, _frontier_25407, _frontier_alt_25418, _unvisited_alt_25434, _unvisited_in_dense_25437, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_6360d47300ee4c7aaf6f862c54711f09(_frontier_stored_25535, __unvisited_alt_25434_size_25536, _frontier_stored_25537, _G_size_25538, _G_stored_25539, __unvisited_alt_25434_stored_25540, ___frontier_25407_alt_25482_size_25533, ___frontier_25407_alt_25482_size_25534, __frontier_25407_alt_25482, _G_stored_25494, _G_stored_25509, _G_stored_25524, _frontier_25407, _frontier_alt_25418, _unvisited_alt_25434, _unvisited_in_dense_25437, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_25407_est_25541, __frontier_25407_use_dense_25532)
                ___frontier_25407_alt_25482_size_25533 = glam_release!(___frontier_25407_alt_25482_size_25533, glam_args)
                ___frontier_25407_alt_25482_size_25534 = glam_release!(___frontier_25407_alt_25482_size_25534, glam_args)
                __frontier_25407_est_25541 = glam_release!(__frontier_25407_est_25541, glam_args)
                __unvisited_alt_25434_size_25536 = glam_release!(__unvisited_alt_25434_size_25536, glam_args)
                __unvisited_alt_25434_stored_25540 = glam_release!(__unvisited_alt_25434_stored_25540, glam_args)
                _G_size_25538 = glam_release!(_G_size_25538, glam_args)
                _frontier_stored_25535 = glam_release!(_frontier_stored_25535, glam_args)
                _frontier_stored_25537 = glam_release!(_frontier_stored_25537, glam_args)
                if __frontier_25407_use_dense_25532[]
                    ___frontier_25407_alt_25482_nnz_count_25486 = glam_release!(___frontier_25407_alt_25482_nnz_count_25486, glam_args)
                    __frontier_25407_alt_25482 = glam_release!(__frontier_25407_alt_25482, glam_args)
                    __frontier_25407_alt_25482 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(frontier, 0), finch_size(G, 1), ))
                    ___frontier_25407_alt_25482_nnz_count_25486 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    ____frontier_25407_alt_25482_nnz_count_25486_local_28976 = Finch.Scalar{0, Int64}(0)
                    (__frontier_25407_alt_25482, _G_stored_25494, _G_stored_25509, _G_stored_25524, _G_stored_25539, _frontier_25407, _frontier_alt_25418, _unvisited_alt_25434, _unvisited_in_dense_25437, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ___frontier_25407_alt_25482_nnz_count_25486, ) = kernel_4ce7c4e42e8842ffb0fe4d8186fa28cb(frontier, G, _unvisited_alt_25434, _G_stored_25494, _G_stored_25509, _G_stored_25524, _G_stored_25539, _frontier_25407, _frontier_alt_25418, _unvisited_in_dense_25437, H, W, bc_update, d, nS0, paths, unvisited, upd, __frontier_25407_alt_25482, ___frontier_25407_alt_25482_nnz_count_25486, ____frontier_25407_alt_25482_nnz_count_25486_local_28976, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(G, 1))
                    ____frontier_25407_alt_25482_nnz_count_25486_local_28976 = glam_release!(____frontier_25407_alt_25482_nnz_count_25486_local_28976, glam_args)
                    __frontier_25407_use_dense_25532 = glam_release!(__frontier_25407_use_dense_25532, glam_args)
                    ___frontier_25407_alt_25482_stored_25542 = glam_nnz(__frontier_25407_alt_25482, ___frontier_25407_alt_25482_nnz_count_25486, 0)
                    ___frontier_25407_alt_25482_stored_25543 = glam_nnz(__frontier_25407_alt_25482, ___frontier_25407_alt_25482_nnz_count_25486, 1)
                    ___frontier_25407_alt_25482_size_25544 = glam_size(__frontier_25407_alt_25482, 0)
                    ___frontier_25407_alt_25482_size_25545 = glam_size(__frontier_25407_alt_25482, 1)
                    __frontier_25407_use_dense_25532 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __frontier_25407_to_sparse_25546 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__frontier_25407_alt_25482, __frontier_25407_to_sparse_25546, __frontier_25407_use_dense_25532, _G_stored_25494, _G_stored_25509, _G_stored_25524, _G_stored_25539, _frontier_25407, _frontier_alt_25418, _unvisited_alt_25434, _unvisited_in_dense_25437, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_81d21c84433b409681b412465027f784(___frontier_25407_alt_25482_stored_25542, ___frontier_25407_alt_25482_stored_25543, ___frontier_25407_alt_25482_size_25544, ___frontier_25407_alt_25482_size_25545, __frontier_25407_alt_25482, _G_stored_25494, _G_stored_25509, _G_stored_25524, _G_stored_25539, _frontier_25407, _frontier_alt_25418, _unvisited_alt_25434, _unvisited_in_dense_25437, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_25407_use_dense_25532, __frontier_25407_to_sparse_25546)
                    ___frontier_25407_alt_25482_size_25544 = glam_release!(___frontier_25407_alt_25482_size_25544, glam_args)
                    ___frontier_25407_alt_25482_size_25545 = glam_release!(___frontier_25407_alt_25482_size_25545, glam_args)
                    ___frontier_25407_alt_25482_stored_25542 = glam_release!(___frontier_25407_alt_25482_stored_25542, glam_args)
                    ___frontier_25407_alt_25482_stored_25543 = glam_release!(___frontier_25407_alt_25482_stored_25543, glam_args)
                    if __frontier_25407_to_sparse_25546[]
                        __frontier_25407_to_sparse_25546 = glam_release!(__frontier_25407_to_sparse_25546, glam_args)
                        _frontier_25407 = glam_release!(_frontier_25407, glam_args)
                        _frontier_25407 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_25407_alt_25482, 0), finch_size(__frontier_25407_alt_25482, 1), ))
                        (__frontier_25407_alt_25482, __frontier_25407_use_dense_25532, _G_stored_25494, _G_stored_25509, _G_stored_25524, _G_stored_25539, _frontier_25407, _frontier_alt_25418, _unvisited_alt_25434, _unvisited_in_dense_25437, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_e6acfa9cae764914b3d1b2cf692577d7(__frontier_25407_alt_25482, __frontier_25407_use_dense_25532, _G_stored_25494, _G_stored_25509, _G_stored_25524, _G_stored_25539, _frontier_alt_25418, _unvisited_alt_25434, _unvisited_in_dense_25437, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_25407, finch_size(__frontier_25407_alt_25482, 0), finch_size(__frontier_25407_alt_25482, 1))
                    else
                        __frontier_25407_to_sparse_25546 = glam_release!(__frontier_25407_to_sparse_25546, glam_args)
                    end
                else
                    _frontier_25407 = glam_release!(_frontier_25407, glam_args)
                    _frontier_25407 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(frontier, 0), finch_size(G, 1), ))
                    (__frontier_25407_alt_25482, __frontier_25407_use_dense_25532, _G_stored_25494, _G_stored_25509, _G_stored_25524, _G_stored_25539, _frontier_25407, _frontier_alt_25418, _unvisited_alt_25434, _unvisited_in_dense_25437, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_415f933e5e444769b7a814170af916d3(frontier, G, _unvisited_alt_25434, __frontier_25407_alt_25482, __frontier_25407_use_dense_25532, _G_stored_25494, _G_stored_25509, _G_stored_25524, _G_stored_25539, _frontier_alt_25418, _unvisited_in_dense_25437, H, W, bc_update, d, nS0, paths, unvisited, upd, _frontier_25407, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(G, 1))
                end
                __frontier_25407_in_dense_25485 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_25407_alt_25482, __frontier_25407_in_dense_25485, _G_stored_25494, _G_stored_25509, _G_stored_25524, _G_stored_25539, _frontier_25407, _frontier_alt_25418, _unvisited_alt_25434, _unvisited_in_dense_25437, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_23c21d3423ff44d9a9cdecd523124955(__frontier_25407_use_dense_25532, __frontier_25407_alt_25482, _G_stored_25494, _G_stored_25509, _G_stored_25524, _G_stored_25539, _frontier_25407, _frontier_alt_25418, _unvisited_alt_25434, _unvisited_in_dense_25437, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_25407_in_dense_25485)
                __frontier_25407_use_dense_25532 = glam_release!(__frontier_25407_use_dense_25532, glam_args)
            end
        end
        __frontier_alt_25418_size_25424 = glam_size(_frontier_alt_25418, 0)
        __frontier_alt_25418_size_25425 = glam_size(_frontier_alt_25418, 1)
        if __frontier_25407_in_dense_25485[]
            __frontier_25407_stored_25426 = glam_nnz(__frontier_25407_alt_25482, ___frontier_25407_alt_25482_nnz_count_25486, 0)
            __frontier_25407_stored_25427 = glam_nnz(__frontier_25407_alt_25482, ___frontier_25407_alt_25482_nnz_count_25486, 1)
            _frontier_est_25428 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _frontier_use_dense_25423 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__frontier_25407_alt_25482, __frontier_25407_in_dense_25485, _G_stored_25494, _G_stored_25509, _G_stored_25524, _G_stored_25539, _frontier_25407, _frontier_alt_25418, _frontier_use_dense_25423, _unvisited_alt_25434, _unvisited_in_dense_25437, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_4e68195e08644d98abd5fc651da4f0a5(__frontier_25407_stored_25426, __frontier_25407_stored_25427, __frontier_alt_25418_size_25424, __frontier_alt_25418_size_25425, __frontier_25407_alt_25482, __frontier_25407_in_dense_25485, _G_stored_25494, _G_stored_25509, _G_stored_25524, _G_stored_25539, _frontier_25407, _frontier_alt_25418, _unvisited_alt_25434, _unvisited_in_dense_25437, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_est_25428, _frontier_use_dense_25423)
            __frontier_25407_stored_25426 = glam_release!(__frontier_25407_stored_25426, glam_args)
            __frontier_25407_stored_25427 = glam_release!(__frontier_25407_stored_25427, glam_args)
            __frontier_alt_25418_size_25424 = glam_release!(__frontier_alt_25418_size_25424, glam_args)
            __frontier_alt_25418_size_25425 = glam_release!(__frontier_alt_25418_size_25425, glam_args)
            _frontier_est_25428 = glam_release!(_frontier_est_25428, glam_args)
            if _frontier_use_dense_25423[]
                _frontier_alt_25418 = glam_release!(_frontier_alt_25418, glam_args)
                _frontier_alt_25418 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__frontier_25407_alt_25482, 0), finch_size(__frontier_25407_alt_25482, 1), ))
                __frontier_alt_25418_nnz_count_25422 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                ___frontier_alt_25418_nnz_count_25422_local_29471 = Finch.Scalar{0, Int64}(0)
                (__frontier_25407_alt_25482, __frontier_25407_in_dense_25485, _G_stored_25494, _G_stored_25509, _G_stored_25524, _G_stored_25539, _frontier_25407, _frontier_alt_25418, _unvisited_alt_25434, _unvisited_in_dense_25437, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_alt_25418_nnz_count_25422, ) = kernel_654e712946f3426e9faaa4c7a84f3320(__frontier_25407_alt_25482, __frontier_25407_in_dense_25485, _G_stored_25494, _G_stored_25509, _G_stored_25524, _G_stored_25539, _frontier_25407, _unvisited_alt_25434, _unvisited_in_dense_25437, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_alt_25418, __frontier_alt_25418_nnz_count_25422, ___frontier_alt_25418_nnz_count_25422_local_29471, finch_size(__frontier_25407_alt_25482, 0), finch_size(__frontier_25407_alt_25482, 1))
                ___frontier_alt_25418_nnz_count_25422_local_29471 = glam_release!(___frontier_alt_25418_nnz_count_25422_local_29471, glam_args)
                _frontier_use_dense_25423 = glam_release!(_frontier_use_dense_25423, glam_args)
                __frontier_alt_25418_stored_25429 = glam_nnz(_frontier_alt_25418, __frontier_alt_25418_nnz_count_25422, 0)
                __frontier_alt_25418_stored_25430 = glam_nnz(_frontier_alt_25418, __frontier_alt_25418_nnz_count_25422, 1)
                __frontier_alt_25418_nnz_count_25422 = glam_release!(__frontier_alt_25418_nnz_count_25422, glam_args)
                __frontier_alt_25418_size_25431 = glam_size(_frontier_alt_25418, 0)
                __frontier_alt_25418_size_25432 = glam_size(_frontier_alt_25418, 1)
                _frontier_use_dense_25423 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _frontier_to_sparse_25433 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_25407_alt_25482, __frontier_25407_in_dense_25485, _G_stored_25494, _G_stored_25509, _G_stored_25524, _G_stored_25539, _frontier_25407, _frontier_alt_25418, _frontier_to_sparse_25433, _frontier_use_dense_25423, _unvisited_alt_25434, _unvisited_in_dense_25437, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_7e24fc53eaa644d78d5517a1f98297d2(__frontier_alt_25418_stored_25429, __frontier_alt_25418_stored_25430, __frontier_alt_25418_size_25431, __frontier_alt_25418_size_25432, __frontier_25407_alt_25482, __frontier_25407_in_dense_25485, _G_stored_25494, _G_stored_25509, _G_stored_25524, _G_stored_25539, _frontier_25407, _frontier_alt_25418, _unvisited_alt_25434, _unvisited_in_dense_25437, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_use_dense_25423, _frontier_to_sparse_25433)
                __frontier_alt_25418_size_25431 = glam_release!(__frontier_alt_25418_size_25431, glam_args)
                __frontier_alt_25418_size_25432 = glam_release!(__frontier_alt_25418_size_25432, glam_args)
                __frontier_alt_25418_stored_25429 = glam_release!(__frontier_alt_25418_stored_25429, glam_args)
                __frontier_alt_25418_stored_25430 = glam_release!(__frontier_alt_25418_stored_25430, glam_args)
                if _frontier_to_sparse_25433[]
                    _frontier_to_sparse_25433 = glam_release!(_frontier_to_sparse_25433, glam_args)
                    frontier = glam_release!(frontier, glam_args)
                    frontier = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_25407_alt_25482, 0), finch_size(__frontier_25407_alt_25482, 1), ))
                    (__frontier_25407_alt_25482, __frontier_25407_in_dense_25485, _G_stored_25494, _G_stored_25509, _G_stored_25524, _G_stored_25539, _frontier_25407, _frontier_alt_25418, _frontier_use_dense_25423, _unvisited_alt_25434, _unvisited_in_dense_25437, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_e5364288eeb249ecb99ff60bcb0bc038(__frontier_25407_alt_25482, __frontier_25407_in_dense_25485, _G_stored_25494, _G_stored_25509, _G_stored_25524, _G_stored_25539, _frontier_25407, _frontier_alt_25418, _frontier_use_dense_25423, _unvisited_alt_25434, _unvisited_in_dense_25437, G, H, W, bc_update, d, nS0, paths, unvisited, upd, frontier, finch_size(__frontier_25407_alt_25482, 0), finch_size(__frontier_25407_alt_25482, 1))
                else
                    _frontier_to_sparse_25433 = glam_release!(_frontier_to_sparse_25433, glam_args)
                end
            else
                frontier = glam_release!(frontier, glam_args)
                frontier = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_25407_alt_25482, 0), finch_size(__frontier_25407_alt_25482, 1), ))
                (__frontier_25407_alt_25482, __frontier_25407_in_dense_25485, _G_stored_25494, _G_stored_25509, _G_stored_25524, _G_stored_25539, _frontier_25407, _frontier_alt_25418, _frontier_use_dense_25423, _unvisited_alt_25434, _unvisited_in_dense_25437, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_e5364288eeb249ecb99ff60bcb0bc038(__frontier_25407_alt_25482, __frontier_25407_in_dense_25485, _G_stored_25494, _G_stored_25509, _G_stored_25524, _G_stored_25539, _frontier_25407, _frontier_alt_25418, _frontier_use_dense_25423, _unvisited_alt_25434, _unvisited_in_dense_25437, G, H, W, bc_update, d, nS0, paths, unvisited, upd, frontier, finch_size(__frontier_25407_alt_25482, 0), finch_size(__frontier_25407_alt_25482, 1))
            end
        else
            __frontier_25407_stored_25426 = glam_dimension_size(_frontier_25407, 0)
            __frontier_25407_stored_25427 = glam_dimension_size(_frontier_25407, 1)
            _frontier_est_25428 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _frontier_use_dense_25423 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__frontier_25407_alt_25482, __frontier_25407_in_dense_25485, _G_stored_25494, _G_stored_25509, _G_stored_25524, _G_stored_25539, _frontier_25407, _frontier_alt_25418, _frontier_use_dense_25423, _unvisited_alt_25434, _unvisited_in_dense_25437, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_4e68195e08644d98abd5fc651da4f0a5(__frontier_25407_stored_25426, __frontier_25407_stored_25427, __frontier_alt_25418_size_25424, __frontier_alt_25418_size_25425, __frontier_25407_alt_25482, __frontier_25407_in_dense_25485, _G_stored_25494, _G_stored_25509, _G_stored_25524, _G_stored_25539, _frontier_25407, _frontier_alt_25418, _unvisited_alt_25434, _unvisited_in_dense_25437, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_est_25428, _frontier_use_dense_25423)
            __frontier_25407_stored_25426 = glam_release!(__frontier_25407_stored_25426, glam_args)
            __frontier_25407_stored_25427 = glam_release!(__frontier_25407_stored_25427, glam_args)
            __frontier_alt_25418_size_25424 = glam_release!(__frontier_alt_25418_size_25424, glam_args)
            __frontier_alt_25418_size_25425 = glam_release!(__frontier_alt_25418_size_25425, glam_args)
            _frontier_est_25428 = glam_release!(_frontier_est_25428, glam_args)
            if _frontier_use_dense_25423[]
                _frontier_alt_25418 = glam_release!(_frontier_alt_25418, glam_args)
                _frontier_alt_25418 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_frontier_25407, 0), finch_size(_frontier_25407, 1), ))
                __frontier_alt_25418_nnz_count_25422 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                ___frontier_alt_25418_nnz_count_25422_local_29835 = Finch.Scalar{0, Int64}(0)
                (__frontier_25407_alt_25482, __frontier_25407_in_dense_25485, _G_stored_25494, _G_stored_25509, _G_stored_25524, _G_stored_25539, _frontier_25407, _frontier_alt_25418, _unvisited_alt_25434, _unvisited_in_dense_25437, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_alt_25418_nnz_count_25422, ) = kernel_00e8fe325f164450afc9ee53b73aa684(_frontier_25407, __frontier_25407_alt_25482, __frontier_25407_in_dense_25485, _G_stored_25494, _G_stored_25509, _G_stored_25524, _G_stored_25539, _unvisited_alt_25434, _unvisited_in_dense_25437, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_alt_25418, __frontier_alt_25418_nnz_count_25422, ___frontier_alt_25418_nnz_count_25422_local_29835, finch_size(_frontier_25407, 0), finch_size(_frontier_25407, 1))
                ___frontier_alt_25418_nnz_count_25422_local_29835 = glam_release!(___frontier_alt_25418_nnz_count_25422_local_29835, glam_args)
                _frontier_use_dense_25423 = glam_release!(_frontier_use_dense_25423, glam_args)
                __frontier_alt_25418_stored_25429 = glam_nnz(_frontier_alt_25418, __frontier_alt_25418_nnz_count_25422, 0)
                __frontier_alt_25418_stored_25430 = glam_nnz(_frontier_alt_25418, __frontier_alt_25418_nnz_count_25422, 1)
                __frontier_alt_25418_nnz_count_25422 = glam_release!(__frontier_alt_25418_nnz_count_25422, glam_args)
                __frontier_alt_25418_size_25431 = glam_size(_frontier_alt_25418, 0)
                __frontier_alt_25418_size_25432 = glam_size(_frontier_alt_25418, 1)
                _frontier_use_dense_25423 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _frontier_to_sparse_25433 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_25407_alt_25482, __frontier_25407_in_dense_25485, _G_stored_25494, _G_stored_25509, _G_stored_25524, _G_stored_25539, _frontier_25407, _frontier_alt_25418, _frontier_to_sparse_25433, _frontier_use_dense_25423, _unvisited_alt_25434, _unvisited_in_dense_25437, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_7e24fc53eaa644d78d5517a1f98297d2(__frontier_alt_25418_stored_25429, __frontier_alt_25418_stored_25430, __frontier_alt_25418_size_25431, __frontier_alt_25418_size_25432, __frontier_25407_alt_25482, __frontier_25407_in_dense_25485, _G_stored_25494, _G_stored_25509, _G_stored_25524, _G_stored_25539, _frontier_25407, _frontier_alt_25418, _unvisited_alt_25434, _unvisited_in_dense_25437, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_use_dense_25423, _frontier_to_sparse_25433)
                __frontier_alt_25418_size_25431 = glam_release!(__frontier_alt_25418_size_25431, glam_args)
                __frontier_alt_25418_size_25432 = glam_release!(__frontier_alt_25418_size_25432, glam_args)
                __frontier_alt_25418_stored_25429 = glam_release!(__frontier_alt_25418_stored_25429, glam_args)
                __frontier_alt_25418_stored_25430 = glam_release!(__frontier_alt_25418_stored_25430, glam_args)
                if _frontier_to_sparse_25433[]
                    _frontier_to_sparse_25433 = glam_release!(_frontier_to_sparse_25433, glam_args)
                    frontier = glam_release!(frontier, glam_args)
                    frontier = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_frontier_alt_25418, 0), finch_size(_frontier_alt_25418, 1), ))
                    (__frontier_25407_alt_25482, __frontier_25407_in_dense_25485, _G_stored_25494, _G_stored_25509, _G_stored_25524, _G_stored_25539, _frontier_25407, _frontier_alt_25418, _frontier_use_dense_25423, _unvisited_alt_25434, _unvisited_in_dense_25437, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_d973c2c4e4bd47eb81f85ce620990f24(_frontier_alt_25418, __frontier_25407_alt_25482, __frontier_25407_in_dense_25485, _G_stored_25494, _G_stored_25509, _G_stored_25524, _G_stored_25539, _frontier_25407, _frontier_use_dense_25423, _unvisited_alt_25434, _unvisited_in_dense_25437, G, H, W, bc_update, d, nS0, paths, unvisited, upd, frontier, finch_size(_frontier_alt_25418, 0), finch_size(_frontier_alt_25418, 1))
                else
                    _frontier_to_sparse_25433 = glam_release!(_frontier_to_sparse_25433, glam_args)
                end
            else
                frontier = glam_release!(frontier, glam_args)
                frontier = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_frontier_25407, 0), finch_size(_frontier_25407, 1), ))
                (__frontier_25407_alt_25482, __frontier_25407_in_dense_25485, _G_stored_25494, _G_stored_25509, _G_stored_25524, _G_stored_25539, _frontier_25407, _frontier_alt_25418, _frontier_use_dense_25423, _unvisited_alt_25434, _unvisited_in_dense_25437, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_0df5abf26edf42f599ffb778ee0c4e29(_frontier_25407, __frontier_25407_alt_25482, __frontier_25407_in_dense_25485, _G_stored_25494, _G_stored_25509, _G_stored_25524, _G_stored_25539, _frontier_alt_25418, _frontier_use_dense_25423, _unvisited_alt_25434, _unvisited_in_dense_25437, G, H, W, bc_update, d, nS0, paths, unvisited, upd, frontier, finch_size(_frontier_25407, 0), finch_size(_frontier_25407, 1))
            end
        end
        _frontier_in_dense_25421 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (__frontier_25407_alt_25482, __frontier_25407_in_dense_25485, _G_stored_25494, _G_stored_25509, _G_stored_25524, _G_stored_25539, _frontier_25407, _frontier_alt_25418, _frontier_in_dense_25421, _frontier_use_dense_25423, _unvisited_alt_25434, _unvisited_in_dense_25437, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_fbec14001df44ca6b1a4097327232d6f(_frontier_use_dense_25423, __frontier_25407_alt_25482, __frontier_25407_in_dense_25485, _G_stored_25494, _G_stored_25509, _G_stored_25524, _G_stored_25539, _frontier_25407, _frontier_alt_25418, _unvisited_alt_25434, _unvisited_in_dense_25437, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_in_dense_25421)
        if _frontier_use_dense_25423[]
            _frontier_use_dense_25423 = glam_release!(_frontier_use_dense_25423, glam_args)
            nonempty = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            _nonempty_local_30124 = Finch.Scalar{false, Bool}(false)
            (__frontier_25407_alt_25482, __frontier_25407_in_dense_25485, _G_stored_25494, _G_stored_25509, _G_stored_25524, _G_stored_25539, _frontier_25407, _frontier_alt_25418, _frontier_in_dense_25421, _unvisited_alt_25434, _unvisited_in_dense_25437, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, ) = kernel_3b9f8ed786d4498fa1725980c3b885b3(_frontier_alt_25418, __frontier_25407_alt_25482, __frontier_25407_in_dense_25485, _G_stored_25494, _G_stored_25509, _G_stored_25524, _G_stored_25539, _frontier_25407, _frontier_in_dense_25421, _unvisited_alt_25434, _unvisited_in_dense_25437, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, nonempty, _nonempty_local_30124, finch_size(_frontier_alt_25418, 0), finch_size(_frontier_alt_25418, 1))
            _nonempty_local_30124 = glam_release!(_nonempty_local_30124, glam_args)
        else
            _frontier_use_dense_25423 = glam_release!(_frontier_use_dense_25423, glam_args)
            nonempty = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            _nonempty_local_30198 = Finch.Scalar{false, Bool}(false)
            (__frontier_25407_alt_25482, __frontier_25407_in_dense_25485, _G_stored_25494, _G_stored_25509, _G_stored_25524, _G_stored_25539, _frontier_25407, _frontier_alt_25418, _frontier_in_dense_25421, _unvisited_alt_25434, _unvisited_in_dense_25437, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, ) = kernel_e2ee6a3dd51e4019814937f3b36da0dc(frontier, __frontier_25407_alt_25482, __frontier_25407_in_dense_25485, _G_stored_25494, _G_stored_25509, _G_stored_25524, _G_stored_25539, _frontier_25407, _frontier_alt_25418, _frontier_in_dense_25421, _unvisited_alt_25434, _unvisited_in_dense_25437, G, H, W, bc_update, d, nS0, paths, unvisited, upd, nonempty, _nonempty_local_30198, finch_size(frontier, 0), finch_size(frontier, 1))
            _nonempty_local_30198 = glam_release!(_nonempty_local_30198, glam_args)
        end
    end
    nonempty = glam_release!(nonempty, glam_args)
    ___frontier_25407_alt_25482_nnz_count_25486 = glam_release!(___frontier_25407_alt_25482_nnz_count_25486, glam_args)
    __frontier_25407_alt_25482 = glam_release!(__frontier_25407_alt_25482, glam_args)
    _G_stored_25494 = glam_release!(_G_stored_25494, glam_args)
    _G_stored_25509 = glam_release!(_G_stored_25509, glam_args)
    _G_stored_25524 = glam_release!(_G_stored_25524, glam_args)
    _G_stored_25539 = glam_release!(_G_stored_25539, glam_args)
    _frontier_25407 = glam_release!(_frontier_25407, glam_args)
    _frontier_alt_25418 = glam_release!(_frontier_alt_25418, glam_args)
    _unvisited_alt_25434 = glam_release!(_unvisited_alt_25434, glam_args)
    _unvisited_nnz_count_25438 = glam_release!(_unvisited_nnz_count_25438, glam_args)
    frontier = glam_release!(frontier, glam_args)
    unvisited = glam_release!(unvisited, glam_args)
    if _frontier_in_dense_25421[]
        _frontier_in_dense_25421 = glam_release!(_frontier_in_dense_25421, glam_args)
    else
        _frontier_in_dense_25421 = glam_release!(_frontier_in_dense_25421, glam_args)
    end
    _unvisited_in_alt_25481 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (__frontier_25407_in_dense_25485, _unvisited_in_alt_25481, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_2efa6646b159426696f81cdb0125597f(_unvisited_in_dense_25437, __frontier_25407_in_dense_25485, G, H, W, bc_update, d, nS0, paths, upd, _unvisited_in_alt_25481)
    _unvisited_in_dense_25437 = glam_release!(_unvisited_in_dense_25437, glam_args)
    if _unvisited_in_alt_25481[]
        _unvisited_in_alt_25481 = glam_release!(_unvisited_in_alt_25481, glam_args)
    else
        _unvisited_in_alt_25481 = glam_release!(_unvisited_in_alt_25481, glam_args)
    end
    if __frontier_25407_in_dense_25485[]
        __frontier_25407_in_dense_25485 = glam_release!(__frontier_25407_in_dense_25485, glam_args)
    else
        __frontier_25407_in_dense_25485 = glam_release!(__frontier_25407_in_dense_25485, glam_args)
    end
    _condition_25415 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (_condition_25415, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_1001c98b76194c9cb122857b8576f59c(bc_update, d, G, H, W, nS0, paths, upd, _condition_25415, finch_size(bc_update, 0), finch_size(bc_update, 1))
    _init_arg_25548 = glam_size(W, 0)
    _init_arg_25549 = glam_size(W, 1)
    _W_alt_25547 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(_init_arg_25548[]) * Int(_init_arg_25549[]))), Int(_init_arg_25549[])), Int(_init_arg_25548[])))
    _init_arg_25548 = glam_release!(_init_arg_25548, glam_args)
    _init_arg_25549 = glam_release!(_init_arg_25549, glam_args)
    __W_alt_25547_nnz_count_25551 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
    __W_alt_25547_nnz_count_25551 = glam_release!(__W_alt_25547_nnz_count_25551, glam_args)
    _W_in_dense_25550 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (_W_alt_25547, _W_in_dense_25550, _condition_25415, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_1be98e50ac8b4a87b6a1cb2e9d34dc73(_W_alt_25547, _condition_25415, G, H, W, bc_update, d, nS0, paths, upd, _W_in_dense_25550)
    _init_arg_25564 = glam_size(upd, 0)
    _init_arg_25565 = glam_size(upd, 1)
    _upd_alt_25563 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(_init_arg_25564[]) * Int(_init_arg_25565[]))), Int(_init_arg_25565[])), Int(_init_arg_25564[])))
    _init_arg_25564 = glam_release!(_init_arg_25564, glam_args)
    _init_arg_25565 = glam_release!(_init_arg_25565, glam_args)
    __upd_alt_25563_nnz_count_25567 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
    __upd_alt_25563_nnz_count_25567 = glam_release!(__upd_alt_25563_nnz_count_25567, glam_args)
    _upd_in_dense_25566 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (_W_alt_25547, _W_in_dense_25550, _condition_25415, _upd_alt_25563, _upd_in_dense_25566, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_f7bfa3face624c068a40eb76e07e7ee0(_W_alt_25547, _W_in_dense_25550, _condition_25415, _upd_alt_25563, G, H, W, bc_update, d, nS0, paths, upd, _upd_in_dense_25566)
    while _condition_25415[]
        _condition_25415 = glam_release!(_condition_25415, glam_args)
        _H_size_25402 = glam_size(H, 1)
        _W_in_dense_25550 = glam_release!(_W_in_dense_25550, glam_args)
        _upd_in_dense_25566 = glam_release!(_upd_in_dense_25566, glam_args)
        _H_size_25403 = glam_size(H, 2)
        _H_slice_25401 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, fill(Bool(false), 0)), Int(_H_size_25403[]), Finch.PlusOneVector(zeros(Int64, Int(_H_size_25402[]) + 1)), Finch.PlusOneVector(Int64[])), Int(_H_size_25402[])))
        _init_arg_25416 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        __init_arg_25416_local_30398 = Finch.Scalar{0, Int64}(0)
        (_H_size_25402, _H_size_25403, _H_slice_25401, _W_alt_25547, _upd_alt_25563, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_bde62a78767b4789b773b24871495dcd(d, _H_slice_25401, H, _H_size_25402, _H_size_25403, _W_alt_25547, _upd_alt_25563, G, W, bc_update, nS0, paths, upd, _init_arg_25416, __init_arg_25416_local_30398, finch_size(H, 1), finch_size(H, 2))
        __init_arg_25416_local_30398 = glam_release!(__init_arg_25416_local_30398, glam_args)
        _init_arg_25416 = glam_release!(_init_arg_25416, glam_args)
        __W_alt_25547_size_25553 = glam_size(_W_alt_25547, 0)
        __W_alt_25547_size_25554 = glam_size(_W_alt_25547, 1)
        __H_slice_25401_stored_25555 = glam_dimension_size(_H_slice_25401, 0)
        __H_slice_25401_stored_25556 = glam_dimension_size(_H_slice_25401, 1)
        _W_est_25557 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        _W_use_dense_25552 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (_H_size_25402, _H_size_25403, _H_slice_25401, _W_alt_25547, _W_use_dense_25552, _upd_alt_25563, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_f802556c00bd451391c5b8b1c011bf59(__H_slice_25401_stored_25555, __H_slice_25401_stored_25556, __W_alt_25547_size_25553, __W_alt_25547_size_25554, _H_size_25402, _H_size_25403, _H_slice_25401, _W_alt_25547, _upd_alt_25563, G, H, W, bc_update, d, nS0, paths, upd, _W_est_25557, _W_use_dense_25552)
        __H_slice_25401_stored_25555 = glam_release!(__H_slice_25401_stored_25555, glam_args)
        __H_slice_25401_stored_25556 = glam_release!(__H_slice_25401_stored_25556, glam_args)
        __W_alt_25547_size_25553 = glam_release!(__W_alt_25547_size_25553, glam_args)
        __W_alt_25547_size_25554 = glam_release!(__W_alt_25547_size_25554, glam_args)
        _W_est_25557 = glam_release!(_W_est_25557, glam_args)
        if _W_use_dense_25552[]
            _W_alt_25547 = glam_release!(_W_alt_25547, glam_args)
            _W_alt_25547 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_H_slice_25401, 0), finch_size(_H_slice_25401, 1), ))
            __W_alt_25547_nnz_count_25551 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            ___W_alt_25547_nnz_count_25551_local_30507 = Finch.Scalar{0, Int64}(0)
            (_H_size_25402, _H_size_25403, _W_alt_25547, _upd_alt_25563, G, H, W, bc_update, d, nS0, paths, upd, __W_alt_25547_nnz_count_25551, ) = kernel_8a9a3c60086d44c89b080f550705ef04(_H_slice_25401, bc_update, paths, _H_size_25402, _H_size_25403, _upd_alt_25563, G, H, W, d, nS0, upd, _W_alt_25547, __W_alt_25547_nnz_count_25551, ___W_alt_25547_nnz_count_25551_local_30507, finch_size(_H_slice_25401, 0), finch_size(_H_slice_25401, 1))
            ___W_alt_25547_nnz_count_25551_local_30507 = glam_release!(___W_alt_25547_nnz_count_25551_local_30507, glam_args)
            _H_slice_25401 = glam_release!(_H_slice_25401, glam_args)
            _W_use_dense_25552 = glam_release!(_W_use_dense_25552, glam_args)
            __W_alt_25547_stored_25558 = glam_nnz(_W_alt_25547, __W_alt_25547_nnz_count_25551, 0)
            __W_alt_25547_stored_25559 = glam_nnz(_W_alt_25547, __W_alt_25547_nnz_count_25551, 1)
            __W_alt_25547_nnz_count_25551 = glam_release!(__W_alt_25547_nnz_count_25551, glam_args)
            __W_alt_25547_size_25560 = glam_size(_W_alt_25547, 0)
            __W_alt_25547_size_25561 = glam_size(_W_alt_25547, 1)
            _W_use_dense_25552 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            _W_to_sparse_25562 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_H_size_25402, _H_size_25403, _W_alt_25547, _W_to_sparse_25562, _W_use_dense_25552, _upd_alt_25563, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_ced3c085bb47408f9af654f3729c04a2(__W_alt_25547_stored_25558, __W_alt_25547_stored_25559, __W_alt_25547_size_25560, __W_alt_25547_size_25561, _H_size_25402, _H_size_25403, _W_alt_25547, _upd_alt_25563, G, H, W, bc_update, d, nS0, paths, upd, _W_use_dense_25552, _W_to_sparse_25562)
            __W_alt_25547_size_25560 = glam_release!(__W_alt_25547_size_25560, glam_args)
            __W_alt_25547_size_25561 = glam_release!(__W_alt_25547_size_25561, glam_args)
            __W_alt_25547_stored_25558 = glam_release!(__W_alt_25547_stored_25558, glam_args)
            __W_alt_25547_stored_25559 = glam_release!(__W_alt_25547_stored_25559, glam_args)
            if _W_to_sparse_25562[]
                _W_to_sparse_25562 = glam_release!(_W_to_sparse_25562, glam_args)
                W = glam_release!(W, glam_args)
                W = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_W_alt_25547, 0), finch_size(_W_alt_25547, 1), ))
                (_H_size_25402, _H_size_25403, _W_alt_25547, _W_use_dense_25552, _upd_alt_25563, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_021a6591398e40e084681934b8fdda20(_W_alt_25547, _H_size_25402, _H_size_25403, _W_use_dense_25552, _upd_alt_25563, G, H, bc_update, d, nS0, paths, upd, W, finch_size(_W_alt_25547, 0), finch_size(_W_alt_25547, 1))
            else
                _W_to_sparse_25562 = glam_release!(_W_to_sparse_25562, glam_args)
            end
        else
            W = glam_release!(W, glam_args)
            W = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_H_slice_25401, 0), finch_size(_H_slice_25401, 1), ))
            (_H_size_25402, _H_size_25403, _W_alt_25547, _W_use_dense_25552, _upd_alt_25563, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_9ce72cbae5c9473db37572ac29d388fd(_H_slice_25401, bc_update, paths, _H_size_25402, _H_size_25403, _W_alt_25547, _W_use_dense_25552, _upd_alt_25563, G, H, d, nS0, upd, W, finch_size(_H_slice_25401, 0), finch_size(_H_slice_25401, 1))
            _H_slice_25401 = glam_release!(_H_slice_25401, glam_args)
        end
        _W_in_dense_25550 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (_H_size_25402, _H_size_25403, _W_alt_25547, _W_in_dense_25550, _W_use_dense_25552, _upd_alt_25563, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_95d56446dcce44bd9d2b3a8d5d8ddf54(_W_use_dense_25552, _H_size_25402, _H_size_25403, _W_alt_25547, _upd_alt_25563, G, H, W, bc_update, d, nS0, paths, upd, _W_in_dense_25550)
        _H_slice_25404 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, fill(Bool(false), 0)), Int(_H_size_25403[]), Finch.PlusOneVector(zeros(Int64, Int(_H_size_25402[]) + 1)), Finch.PlusOneVector(Int64[])), Int(_H_size_25402[])))
        _H_size_25402 = glam_release!(_H_size_25402, glam_args)
        _H_size_25403 = glam_release!(_H_size_25403, glam_args)
        _init_arg_25417 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        __init_arg_25417_local_30751 = Finch.Scalar{0, Int64}(0)
        (_H_slice_25404, _W_alt_25547, _W_in_dense_25550, _W_use_dense_25552, _upd_alt_25563, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_e5a716639aa540c6bf975b5fd1806f36(d, _H_slice_25404, H, _W_alt_25547, _W_in_dense_25550, _W_use_dense_25552, _upd_alt_25563, G, W, bc_update, nS0, paths, upd, _init_arg_25417, __init_arg_25417_local_30751, finch_size(H, 1), finch_size(H, 2))
        __init_arg_25417_local_30751 = glam_release!(__init_arg_25417_local_30751, glam_args)
        _init_arg_25417 = glam_release!(_init_arg_25417, glam_args)
        if _W_use_dense_25552[]
            _W_use_dense_25552 = glam_release!(_W_use_dense_25552, glam_args)
            __upd_alt_25563_size_25569 = glam_size(_upd_alt_25563, 0)
            __upd_alt_25563_size_25570 = glam_size(_upd_alt_25563, 1)
            __H_slice_25404_stored_25571 = glam_dimension_size(_H_slice_25404, 0)
            __H_slice_25404_stored_25572 = glam_dimension_size(_H_slice_25404, 1)
            _upd_est_25573 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _upd_use_dense_25568 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_H_slice_25404, _W_alt_25547, _W_in_dense_25550, _upd_alt_25563, _upd_use_dense_25568, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_ecaa25a7390e4a0a8dfee420e287b5f6(__H_slice_25404_stored_25571, __H_slice_25404_stored_25572, __upd_alt_25563_size_25569, __upd_alt_25563_size_25570, _H_slice_25404, _W_alt_25547, _W_in_dense_25550, _upd_alt_25563, G, H, W, bc_update, d, nS0, paths, upd, _upd_est_25573, _upd_use_dense_25568)
            __H_slice_25404_stored_25571 = glam_release!(__H_slice_25404_stored_25571, glam_args)
            __H_slice_25404_stored_25572 = glam_release!(__H_slice_25404_stored_25572, glam_args)
            __upd_alt_25563_size_25569 = glam_release!(__upd_alt_25563_size_25569, glam_args)
            __upd_alt_25563_size_25570 = glam_release!(__upd_alt_25563_size_25570, glam_args)
            _upd_est_25573 = glam_release!(_upd_est_25573, glam_args)
            if _upd_use_dense_25568[]
                _upd_alt_25563 = glam_release!(_upd_alt_25563, glam_args)
                _upd_alt_25563 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_H_slice_25404, 0), finch_size(_H_slice_25404, 1), ))
                __upd_alt_25563_nnz_count_25567 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                ___upd_alt_25563_nnz_count_25567_local_30859 = Finch.Scalar{0, Int64}(0)
                (_W_alt_25547, _W_in_dense_25550, _upd_alt_25563, G, H, W, bc_update, d, nS0, paths, upd, __upd_alt_25563_nnz_count_25567, ) = kernel_8ab2d136b3db4703bbfa1fff3987d4d2(_H_slice_25404, G, _W_alt_25547, _W_in_dense_25550, H, W, bc_update, d, nS0, paths, upd, _upd_alt_25563, __upd_alt_25563_nnz_count_25567, ___upd_alt_25563_nnz_count_25567_local_30859, finch_size(_H_slice_25404, 0), finch_size(_H_slice_25404, 1), finch_size(G, 1))
                ___upd_alt_25563_nnz_count_25567_local_30859 = glam_release!(___upd_alt_25563_nnz_count_25567_local_30859, glam_args)
                _H_slice_25404 = glam_release!(_H_slice_25404, glam_args)
                _upd_use_dense_25568 = glam_release!(_upd_use_dense_25568, glam_args)
                __upd_alt_25563_stored_25574 = glam_nnz(_upd_alt_25563, __upd_alt_25563_nnz_count_25567, 0)
                __upd_alt_25563_stored_25575 = glam_nnz(_upd_alt_25563, __upd_alt_25563_nnz_count_25567, 1)
                __upd_alt_25563_nnz_count_25567 = glam_release!(__upd_alt_25563_nnz_count_25567, glam_args)
                __upd_alt_25563_size_25576 = glam_size(_upd_alt_25563, 0)
                __upd_alt_25563_size_25577 = glam_size(_upd_alt_25563, 1)
                _upd_use_dense_25568 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _upd_to_sparse_25578 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_W_alt_25547, _W_in_dense_25550, _upd_alt_25563, _upd_to_sparse_25578, _upd_use_dense_25568, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_db2cd1d64da448f59c88550dca19b510(__upd_alt_25563_stored_25574, __upd_alt_25563_stored_25575, __upd_alt_25563_size_25576, __upd_alt_25563_size_25577, _W_alt_25547, _W_in_dense_25550, _upd_alt_25563, G, H, W, bc_update, d, nS0, paths, upd, _upd_use_dense_25568, _upd_to_sparse_25578)
                __upd_alt_25563_size_25576 = glam_release!(__upd_alt_25563_size_25576, glam_args)
                __upd_alt_25563_size_25577 = glam_release!(__upd_alt_25563_size_25577, glam_args)
                __upd_alt_25563_stored_25574 = glam_release!(__upd_alt_25563_stored_25574, glam_args)
                __upd_alt_25563_stored_25575 = glam_release!(__upd_alt_25563_stored_25575, glam_args)
                if _upd_to_sparse_25578[]
                    _upd_to_sparse_25578 = glam_release!(_upd_to_sparse_25578, glam_args)
                    upd = glam_release!(upd, glam_args)
                    upd = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_upd_alt_25563, 0), finch_size(_upd_alt_25563, 1), ))
                    (_W_alt_25547, _W_in_dense_25550, _upd_alt_25563, _upd_use_dense_25568, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_0c2d49ad18a64a91ae34da1cb29792d6(_upd_alt_25563, _W_alt_25547, _W_in_dense_25550, _upd_use_dense_25568, G, H, W, bc_update, d, nS0, paths, upd, finch_size(_upd_alt_25563, 0), finch_size(_upd_alt_25563, 1))
                else
                    _upd_to_sparse_25578 = glam_release!(_upd_to_sparse_25578, glam_args)
                end
            else
                upd = glam_release!(upd, glam_args)
                upd = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_H_slice_25404, 0), finch_size(_H_slice_25404, 1), ))
                (_W_alt_25547, _W_in_dense_25550, _upd_alt_25563, _upd_use_dense_25568, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_d7aea315a1fa4cb1a14ce5c6648bad58(_H_slice_25404, G, _W_alt_25547, _W_in_dense_25550, _upd_alt_25563, _upd_use_dense_25568, H, W, bc_update, d, nS0, paths, upd, finch_size(_H_slice_25404, 0), finch_size(_H_slice_25404, 1), finch_size(G, 1))
                _H_slice_25404 = glam_release!(_H_slice_25404, glam_args)
            end
            _upd_in_dense_25566 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_W_alt_25547, _W_in_dense_25550, _upd_alt_25563, _upd_in_dense_25566, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_1ab7ce19417a42939f716621580c4f9d(_upd_use_dense_25568, _W_alt_25547, _W_in_dense_25550, _upd_alt_25563, G, H, W, bc_update, d, nS0, paths, upd, _upd_in_dense_25566)
            _upd_use_dense_25568 = glam_release!(_upd_use_dense_25568, glam_args)
        else
            _W_use_dense_25552 = glam_release!(_W_use_dense_25552, glam_args)
            __upd_alt_25563_size_25580 = glam_size(_upd_alt_25563, 0)
            __upd_alt_25563_size_25581 = glam_size(_upd_alt_25563, 1)
            __H_slice_25404_stored_25582 = glam_dimension_size(_H_slice_25404, 0)
            __H_slice_25404_stored_25583 = glam_dimension_size(_H_slice_25404, 1)
            _upd_est_25584 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _upd_use_dense_25579 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_H_slice_25404, _W_alt_25547, _W_in_dense_25550, _upd_alt_25563, _upd_use_dense_25579, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_ecaa25a7390e4a0a8dfee420e287b5f6(__H_slice_25404_stored_25582, __H_slice_25404_stored_25583, __upd_alt_25563_size_25580, __upd_alt_25563_size_25581, _H_slice_25404, _W_alt_25547, _W_in_dense_25550, _upd_alt_25563, G, H, W, bc_update, d, nS0, paths, upd, _upd_est_25584, _upd_use_dense_25579)
            __H_slice_25404_stored_25582 = glam_release!(__H_slice_25404_stored_25582, glam_args)
            __H_slice_25404_stored_25583 = glam_release!(__H_slice_25404_stored_25583, glam_args)
            __upd_alt_25563_size_25580 = glam_release!(__upd_alt_25563_size_25580, glam_args)
            __upd_alt_25563_size_25581 = glam_release!(__upd_alt_25563_size_25581, glam_args)
            _upd_est_25584 = glam_release!(_upd_est_25584, glam_args)
            if _upd_use_dense_25579[]
                _upd_alt_25563 = glam_release!(_upd_alt_25563, glam_args)
                _upd_alt_25563 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_H_slice_25404, 0), finch_size(_H_slice_25404, 1), ))
                __upd_alt_25563_nnz_count_25567 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                ___upd_alt_25563_nnz_count_25567_local_31152 = Finch.Scalar{0, Int64}(0)
                (_W_alt_25547, _W_in_dense_25550, _upd_alt_25563, G, H, W, bc_update, d, nS0, paths, upd, __upd_alt_25563_nnz_count_25567, ) = kernel_11a7050687374b6599b190bdba3cb08a(_H_slice_25404, G, W, _W_alt_25547, _W_in_dense_25550, H, bc_update, d, nS0, paths, upd, _upd_alt_25563, __upd_alt_25563_nnz_count_25567, ___upd_alt_25563_nnz_count_25567_local_31152, finch_size(_H_slice_25404, 0), finch_size(_H_slice_25404, 1), finch_size(G, 1))
                ___upd_alt_25563_nnz_count_25567_local_31152 = glam_release!(___upd_alt_25563_nnz_count_25567_local_31152, glam_args)
                _H_slice_25404 = glam_release!(_H_slice_25404, glam_args)
                _upd_use_dense_25579 = glam_release!(_upd_use_dense_25579, glam_args)
                __upd_alt_25563_stored_25585 = glam_nnz(_upd_alt_25563, __upd_alt_25563_nnz_count_25567, 0)
                __upd_alt_25563_stored_25586 = glam_nnz(_upd_alt_25563, __upd_alt_25563_nnz_count_25567, 1)
                __upd_alt_25563_nnz_count_25567 = glam_release!(__upd_alt_25563_nnz_count_25567, glam_args)
                __upd_alt_25563_size_25587 = glam_size(_upd_alt_25563, 0)
                __upd_alt_25563_size_25588 = glam_size(_upd_alt_25563, 1)
                _upd_use_dense_25579 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _upd_to_sparse_25589 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_W_alt_25547, _W_in_dense_25550, _upd_alt_25563, _upd_to_sparse_25589, _upd_use_dense_25579, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_db2cd1d64da448f59c88550dca19b510(__upd_alt_25563_stored_25585, __upd_alt_25563_stored_25586, __upd_alt_25563_size_25587, __upd_alt_25563_size_25588, _W_alt_25547, _W_in_dense_25550, _upd_alt_25563, G, H, W, bc_update, d, nS0, paths, upd, _upd_use_dense_25579, _upd_to_sparse_25589)
                __upd_alt_25563_size_25587 = glam_release!(__upd_alt_25563_size_25587, glam_args)
                __upd_alt_25563_size_25588 = glam_release!(__upd_alt_25563_size_25588, glam_args)
                __upd_alt_25563_stored_25585 = glam_release!(__upd_alt_25563_stored_25585, glam_args)
                __upd_alt_25563_stored_25586 = glam_release!(__upd_alt_25563_stored_25586, glam_args)
                if _upd_to_sparse_25589[]
                    _upd_to_sparse_25589 = glam_release!(_upd_to_sparse_25589, glam_args)
                    upd = glam_release!(upd, glam_args)
                    upd = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_upd_alt_25563, 0), finch_size(_upd_alt_25563, 1), ))
                    (_W_alt_25547, _W_in_dense_25550, _upd_alt_25563, _upd_use_dense_25579, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_0c2d49ad18a64a91ae34da1cb29792d6(_upd_alt_25563, _W_alt_25547, _W_in_dense_25550, _upd_use_dense_25579, G, H, W, bc_update, d, nS0, paths, upd, finch_size(_upd_alt_25563, 0), finch_size(_upd_alt_25563, 1))
                else
                    _upd_to_sparse_25589 = glam_release!(_upd_to_sparse_25589, glam_args)
                end
            else
                upd = glam_release!(upd, glam_args)
                upd = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_H_slice_25404, 0), finch_size(_H_slice_25404, 1), ))
                (_W_alt_25547, _W_in_dense_25550, _upd_alt_25563, _upd_use_dense_25579, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_bce629cdcaed4bf393a82f25d1f528ef(_H_slice_25404, G, W, _W_alt_25547, _W_in_dense_25550, _upd_alt_25563, _upd_use_dense_25579, H, bc_update, d, nS0, paths, upd, finch_size(_H_slice_25404, 0), finch_size(_H_slice_25404, 1), finch_size(G, 1))
                _H_slice_25404 = glam_release!(_H_slice_25404, glam_args)
            end
            _upd_in_dense_25566 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_W_alt_25547, _W_in_dense_25550, _upd_alt_25563, _upd_in_dense_25566, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_1ab7ce19417a42939f716621580c4f9d(_upd_use_dense_25579, _W_alt_25547, _W_in_dense_25550, _upd_alt_25563, G, H, W, bc_update, d, nS0, paths, upd, _upd_in_dense_25566)
            _upd_use_dense_25579 = glam_release!(_upd_use_dense_25579, glam_args)
        end
        if _upd_in_dense_25566[]
            (_W_alt_25547, _W_in_dense_25550, _upd_alt_25563, _upd_in_dense_25566, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_9bf9bf524bfd49ddaf5a5afe3fd12d40(bc_update, _upd_alt_25563, paths, _W_alt_25547, _W_in_dense_25550, _upd_in_dense_25566, G, H, W, d, nS0, upd, finch_size(bc_update, 0), finch_size(bc_update, 1))
        else
            (_W_alt_25547, _W_in_dense_25550, _upd_alt_25563, _upd_in_dense_25566, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_78ac94c285af4edb99c5a2ab21a0e51e(bc_update, upd, paths, _W_alt_25547, _W_in_dense_25550, _upd_alt_25563, _upd_in_dense_25566, G, H, W, d, nS0, finch_size(bc_update, 0), finch_size(bc_update, 1))
        end
        _d_25412 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        _condition_25415 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        glam_release!(d, glam_args)
        (_W_alt_25547, _W_in_dense_25550, _condition_25415, _upd_alt_25563, _upd_in_dense_25566, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_6bd5a287a9fa451db18c1f71928956ff(d, _W_alt_25547, _W_in_dense_25550, _upd_alt_25563, _upd_in_dense_25566, G, H, W, bc_update, nS0, paths, upd, _d_25412, _condition_25415)
    end
    _condition_25415 = glam_release!(_condition_25415, glam_args)
    _W_alt_25547 = glam_release!(_W_alt_25547, glam_args)
    _upd_alt_25563 = glam_release!(_upd_alt_25563, glam_args)
    H = glam_release!(H, glam_args)
    W = glam_release!(W, glam_args)
    d = glam_release!(d, glam_args)
    paths = glam_release!(paths, glam_args)
    upd = glam_release!(upd, glam_args)
    if _W_in_dense_25550[]
        _W_in_dense_25550 = glam_release!(_W_in_dense_25550, glam_args)
    else
        _W_in_dense_25550 = glam_release!(_W_in_dense_25550, glam_args)
    end
    if _upd_in_dense_25566[]
        _upd_in_dense_25566 = glam_release!(_upd_in_dense_25566, glam_args)
    else
        _upd_in_dense_25566 = glam_release!(_upd_in_dense_25566, glam_args)
    end
    centrality = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(bc_update, 1), ))
    _centrality_25410 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(bc_update, 1), ))
    _nS0_local_31486 = Finch.Scalar{0, Int64}(0)
    glam_release!(centrality, glam_args)
    (centrality, ) = kernel_77795358fc404b86a4e28bb1c566a8c6(bc_update, nS0, centrality, _centrality_25410, _nS0_local_31486, finch_size(bc_update, 0), finch_size(bc_update, 1))
    _nS0_local_31486 = glam_release!(_nS0_local_31486, glam_args)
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
