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
# arguments: S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_nnz_count#15503 :: FiberTensorFType(ElementLevelFType(fv=0)), ##unvisited_nnz_count#15503_local#15704 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, #unvisited_nnz_count#15503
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
    Finch.@finch_kernel function kernel_684cab188f944274bf977598a70f7ea9(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v18,v19)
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
# arguments: #frontier#15472 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#15483 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_in_dense#15486 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #frontier#15472, #frontier_alt#15483, #frontier_in_dense#15486, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_3c2bf2a551a84082aa3d66ec8418a916(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v13[] := false
        return v0,v1,v13,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12
    end
end)

# block kernel 2
# arguments: #frontier#15472 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#15483 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_in_dense#15486 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#15499 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_dense#15502 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #frontier#15472, #frontier_alt#15483, #frontier_in_dense#15486, #unvisited_alt#15499, #unvisited_in_dense#15502, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_42344efe4e774e5b90b943a3c507e09a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v15[] := true
        return v0,v1,v2,v3,v15,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 3
# arguments: ##frontier#15472_alt#15547 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier#15472 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#15483 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_in_dense#15486 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#15499 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#15502 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#15472_in_dense#15550 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#15472_alt#15547, ##frontier#15472_in_dense#15550, #frontier#15472, #frontier_alt#15483, #frontier_in_dense#15486, #unvisited_alt#15499, #unvisited_in_dense#15502, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_d0d58397c2e043e38adb364f3e252fcc(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v17[] := false
        return v0,v17,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16
    end
end)

# block kernel 4
# arguments: d :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#15472_alt#15547 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#15559 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#15574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#15589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#15604 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#15472 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#15483 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_in_dense#15486 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#15499 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#15502 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##frontier#15472_alt#15547, #G_stored#15559, #G_stored#15574, #G_stored#15589, #G_stored#15604, #frontier#15472, #frontier_alt#15483, #frontier_in_dense#15486, #unvisited_alt#15499, #unvisited_in_dense#15502, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_4769d6ea24d646818f4b0d85458d09c0(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v0[] += 1
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v0,v15,v16,v17,v18,v19
    end
end)

# block kernel 5
# arguments: paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#15483 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), ##frontier#15472_alt#15547 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#15559 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#15574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#15589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#15604 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#15472 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#15499 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#15502 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #init_arg#15479 :: FiberTensorFType(ElementLevelFType(fv=0)), ##init_arg#15479_local#16006 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##frontier#15472_alt#15547, #G_stored#15559, #G_stored#15574, #G_stored#15589, #G_stored#15604, #frontier#15472, #frontier_alt#15483, #unvisited_alt#15499, #unvisited_in_dense#15502, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_b14cac2f68cb476fba39592da8721ece(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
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
# arguments: #unvisited_stored#15507 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#15508 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#15505 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#15506 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#15472_alt#15547 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#15559 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#15574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#15589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#15604 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#15472 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#15483 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#15499 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_est#15509 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_use_dense#15504 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#15472_alt#15547, #G_stored#15559, #G_stored#15574, #G_stored#15589, #G_stored#15604, #frontier#15472, #frontier_alt#15483, #unvisited_alt#15499, #unvisited_use_dense#15504, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_fb72810676b04723bf1e90f6cb8bd24c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
        v22[] := min((v0[] * v1[]),(v2[] * v3[]))
        v23[] := (v22[] > (0.04 * (v2[] * v3[])))
        return v4,v5,v6,v7,v8,v9,v10,v11,v23,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21
    end
end)

# block kernel 7
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#15483 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#15472_alt#15547 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#15559 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#15574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#15589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#15604 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#15472 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#15499 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_nnz_count#15503 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_nnz_delta#16219 :: FiberTensorFType(ElementLevelFType(fv=0)), ##unvisited_nnz_delta#16219_local#16289 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##frontier#15472_alt#15547, #G_stored#15559, #G_stored#15574, #G_stored#15589, #G_stored#15604, #frontier#15472, #frontier_alt#15483, #unvisited_alt#15499, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, #unvisited_nnz_count#15503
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
    Finch.@finch_kernel function kernel_9faf784993d349abb544597968133622(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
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
# arguments: #unvisited_stored#15510 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#15511 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#15512 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#15513 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#15472_alt#15547 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#15559 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#15574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#15589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#15604 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#15472 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#15483 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#15499 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#15504 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_to_sparse#15514 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#15472_alt#15547, #G_stored#15559, #G_stored#15574, #G_stored#15589, #G_stored#15604, #frontier#15472, #frontier_alt#15483, #unvisited_alt#15499, #unvisited_to_sparse#15514, #unvisited_use_dense#15504, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_ecc59ca6b37b474c8f216ca6c0bcdc4e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
        v22[] := ((v0[] * v1[]) > (0.04 * (v2[] * v3[])))
        v23 .= false
        v23[] <<Finch.initwrite(false)>>= !(v22[])
        return v4,v5,v6,v7,v8,v9,v10,v11,v23,v22,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21
    end
end)

# block kernel 9
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#15472_alt#15547 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#15559 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#15574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#15589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#15604 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#15472 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#15483 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#15504 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#15499 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#15472_alt#15547, #G_stored#15559, #G_stored#15574, #G_stored#15589, #G_stored#15604, #frontier#15472, #frontier_alt#15483, #unvisited_alt#15499, #unvisited_use_dense#15504, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_2d3846244e5a42e19b495c9d6d4475fb(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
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
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#15483 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#15472_alt#15547 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#15559 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#15574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#15589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#15604 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#15472 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#15504 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#15499 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#15472_alt#15547, #G_stored#15559, #G_stored#15574, #G_stored#15589, #G_stored#15604, #frontier#15472, #frontier_alt#15483, #unvisited_alt#15499, #unvisited_use_dense#15504, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_3f3ae529fc6e42ad9836b10bcbc16762(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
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
# arguments: ##unvisited_alt#15499_stored#15517 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##unvisited_alt#15499_stored#15518 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#15515 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#15516 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#15472_alt#15547 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#15559 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#15574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#15589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#15604 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#15472 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#15483 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#15499 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_est#15519 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_use_dense#15504 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#15472_alt#15547, #G_stored#15559, #G_stored#15574, #G_stored#15589, #G_stored#15604, #frontier#15472, #frontier_alt#15483, #unvisited_alt#15499, #unvisited_use_dense#15504, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_fb72810676b04723bf1e90f6cb8bd24c

# block kernel 12
# arguments: #unvisited_alt#15499 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#15483 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#15472_alt#15547 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#15559 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#15574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#15589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#15604 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#15472 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #unvisited_nnz_count#15503 :: FiberTensorFType(ElementLevelFType(fv=0)), ##unvisited_nnz_count#15503_local#16633 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##frontier#15472_alt#15547, #G_stored#15559, #G_stored#15574, #G_stored#15589, #G_stored#15604, #frontier#15472, #frontier_alt#15483, #unvisited_alt#15499, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, #unvisited_nnz_count#15503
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
    Finch.@finch_kernel function kernel_4f2558a9f2ac4cfe981f067bff155edb(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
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
# arguments: #unvisited_stored#15520 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#15521 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#15522 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#15523 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#15472_alt#15547 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#15559 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#15574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#15589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#15604 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#15472 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#15483 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#15499 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#15504 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_to_sparse#15524 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#15472_alt#15547, #G_stored#15559, #G_stored#15574, #G_stored#15589, #G_stored#15604, #frontier#15472, #frontier_alt#15483, #unvisited_alt#15499, #unvisited_to_sparse#15524, #unvisited_use_dense#15504, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_ecc59ca6b37b474c8f216ca6c0bcdc4e

# block kernel 14
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#15472_alt#15547 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#15559 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#15574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#15589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#15604 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#15472 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#15483 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#15504 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#15499 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#15472_alt#15547, #G_stored#15559, #G_stored#15574, #G_stored#15589, #G_stored#15604, #frontier#15472, #frontier_alt#15483, #unvisited_alt#15499, #unvisited_use_dense#15504, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_2d3846244e5a42e19b495c9d6d4475fb

# block kernel 15
# arguments: #unvisited_alt#15499 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#15483 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#15472_alt#15547 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#15559 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#15574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#15589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#15604 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#15472 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#15504 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##frontier#15472_alt#15547, #G_stored#15559, #G_stored#15574, #G_stored#15589, #G_stored#15604, #frontier#15472, #frontier_alt#15483, #unvisited_alt#15499, #unvisited_use_dense#15504, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_f6f98a69800c4df68ce3f351f2f134ca(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        for v44 = 1:v19
            for v45 = 1:v20
                v0[v45,v44] &= isequal(v1[v45,v44],0.0)
            end
        end
        return v2,v3,v4,v5,v6,v7,v1,v0,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18
    end
end)

# block kernel 16
# arguments: #unvisited_use_dense#15504 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#15472_alt#15547 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#15559 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#15574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#15589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#15604 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#15472 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#15483 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#15499 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_dense#15502 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#15472_alt#15547, #G_stored#15559, #G_stored#15574, #G_stored#15589, #G_stored#15604, #frontier#15472, #frontier_alt#15483, #unvisited_alt#15499, #unvisited_in_dense#15502, #unvisited_use_dense#15504, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_bd8fbcd87f0f4fadab8aaf507be85f47(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v19 .= false
        v19[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v5,v6,v7,v8,v19,v0,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18
    end
end)

# block kernel 17
# arguments: ##frontier_alt#15483_size#15555 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_stored#15556 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#15483_size#15557 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_size#15558 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#15559 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#15560 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#15472_alt#15547_size#15553 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#15472_alt#15547_size#15554 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#15472_alt#15547 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#15574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#15589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#15604 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#15472 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#15483 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#15499 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#15502 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#15472_est#15561 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#15472_use_dense#15552 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#15472_alt#15547, ##frontier#15472_use_dense#15552, #G_stored#15559, #G_stored#15574, #G_stored#15589, #G_stored#15604, #frontier#15472, #frontier_alt#15483, #unvisited_alt#15499, #unvisited_in_dense#15502, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_f4e2afb07f814d53934ad8b7fd10b4ee(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27)
        v26[] := min(((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)) * max(min(v4[],v5[]),1)),(v6[] * v7[]))
        v27[] := (v26[] > (0.04 * (v6[] * v7[])))
        return v8,v27,v4,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25
    end
end)

# block kernel 18
# arguments: #frontier_alt#15483 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_stored#15559 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#15574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#15589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#15604 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#15472 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#15499 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#15502 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#15472_alt#15547 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ###frontier#15472_alt#15547_nnz_count#15551 :: FiberTensorFType(ElementLevelFType(fv=0)), ####frontier#15472_alt#15547_nnz_count#15551_local#16990 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##frontier#15472_alt#15547, #G_stored#15559, #G_stored#15574, #G_stored#15589, #G_stored#15604, #frontier#15472, #frontier_alt#15483, #unvisited_alt#15499, #unvisited_in_dense#15502, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ###frontier#15472_alt#15547_nnz_count#15551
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
    Finch.@finch_kernel function kernel_3ac911aab9984bbab5a4247491b8bd02(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v24)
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
# arguments: ###frontier#15472_alt#15547_stored#15562 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#15472_alt#15547_stored#15563 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#15472_alt#15547_size#15564 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#15472_alt#15547_size#15565 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#15472_alt#15547 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#15559 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#15574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#15589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#15604 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#15472 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#15483 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#15499 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#15502 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#15472_use_dense#15552 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#15472_to_sparse#15566 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#15472_alt#15547, ##frontier#15472_to_sparse#15566, ##frontier#15472_use_dense#15552, #G_stored#15559, #G_stored#15574, #G_stored#15589, #G_stored#15604, #frontier#15472, #frontier_alt#15483, #unvisited_alt#15499, #unvisited_in_dense#15502, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_caa95a7ed75d42a59ad01913b9f8f3fb(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
        v23[] := ((v0[] * v1[]) > (0.04 * (v2[] * v3[])))
        v24 .= false
        v24[] <<Finch.initwrite(false)>>= !(v23[])
        return v4,v24,v23,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22
    end
end)

# block kernel 20
# arguments: ##frontier#15472_alt#15547 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#15472_use_dense#15552 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#15559 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#15574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#15589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#15604 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#15483 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#15499 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#15502 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#15472 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##frontier#15472_alt#15547, ##frontier#15472_use_dense#15552, #G_stored#15559, #G_stored#15574, #G_stored#15589, #G_stored#15604, #frontier#15472, #frontier_alt#15483, #unvisited_alt#15499, #unvisited_in_dense#15502, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_5e6ec9447a3148f88ed978fcd729a4bd(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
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
# arguments: #frontier_alt#15483 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#15472_alt#15547 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#15472_use_dense#15552 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#15559 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#15574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#15589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#15604 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_alt#15499 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#15502 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#15472 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##frontier#15472_alt#15547, ##frontier#15472_use_dense#15552, #G_stored#15559, #G_stored#15574, #G_stored#15589, #G_stored#15604, #frontier#15472, #frontier_alt#15483, #unvisited_alt#15499, #unvisited_in_dense#15502, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_353e956224cf4f9e951bd7cf4e11a82b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v23)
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
# arguments: ##frontier#15472_use_dense#15552 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#15472_alt#15547 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#15559 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#15574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#15589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#15604 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#15472 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#15483 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#15499 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#15502 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#15472_in_dense#15550 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#15472_alt#15547, ##frontier#15472_in_dense#15550, #G_stored#15559, #G_stored#15574, #G_stored#15589, #G_stored#15604, #frontier#15472, #frontier_alt#15483, #unvisited_alt#15499, #unvisited_in_dense#15502, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_e04c7f9461cf4e35a62d4d1e3510e48e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v20 .= false
        v20[] <<Finch.initwrite(false)>>= v0[]
        return v1,v20,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19
    end
end)

# block kernel 23
# arguments: ##frontier_alt#15483_size#15570 :: FiberTensorFType(ElementLevelFType(fv=0)), ##unvisited_alt#15499_size#15571 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier_alt#15483_size#15572 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_size#15573 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#15574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##unvisited_alt#15499_stored#15575 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#15472_alt#15547_size#15568 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#15472_alt#15547_size#15569 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#15472_alt#15547 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#15559 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#15589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#15604 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#15472 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#15483 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#15499 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#15502 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#15472_est#15576 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#15472_use_dense#15567 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#15472_alt#15547, ##frontier#15472_use_dense#15567, #G_stored#15559, #G_stored#15574, #G_stored#15589, #G_stored#15604, #frontier#15472, #frontier_alt#15483, #unvisited_alt#15499, #unvisited_in_dense#15502, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_7ccf2abaa9cf4d0898f6e8b05c23920f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27)
        v26[] := min(((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)) * max(min(v4[],v5[]),1)),(v6[] * v7[]))
        v27[] := (v26[] > (0.04 * (v6[] * v7[])))
        return v8,v27,v9,v4,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25
    end
end)

# block kernel 24
# arguments: #frontier_alt#15483 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#15499 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #G_stored#15559 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#15574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#15589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#15604 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#15472 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_dense#15502 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#15472_alt#15547 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ###frontier#15472_alt#15547_nnz_count#15551 :: FiberTensorFType(ElementLevelFType(fv=0)), ####frontier#15472_alt#15547_nnz_count#15551_local#17421 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##frontier#15472_alt#15547, #G_stored#15559, #G_stored#15574, #G_stored#15589, #G_stored#15604, #frontier#15472, #frontier_alt#15483, #unvisited_alt#15499, #unvisited_in_dense#15502, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ###frontier#15472_alt#15547_nnz_count#15551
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
    Finch.@finch_kernel function kernel_3b7a8f5fa8be49fe844c86231aa84bbb(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v24)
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
# arguments: ###frontier#15472_alt#15547_stored#15577 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#15472_alt#15547_stored#15578 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#15472_alt#15547_size#15579 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#15472_alt#15547_size#15580 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#15472_alt#15547 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#15559 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#15574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#15589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#15604 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#15472 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#15483 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#15499 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#15502 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#15472_use_dense#15567 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#15472_to_sparse#15581 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#15472_alt#15547, ##frontier#15472_to_sparse#15581, ##frontier#15472_use_dense#15567, #G_stored#15559, #G_stored#15574, #G_stored#15589, #G_stored#15604, #frontier#15472, #frontier_alt#15483, #unvisited_alt#15499, #unvisited_in_dense#15502, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_caa95a7ed75d42a59ad01913b9f8f3fb

# block kernel 26
# arguments: ##frontier#15472_alt#15547 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#15472_use_dense#15567 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#15559 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#15574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#15589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#15604 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#15483 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#15499 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#15502 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#15472 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##frontier#15472_alt#15547, ##frontier#15472_use_dense#15567, #G_stored#15559, #G_stored#15574, #G_stored#15589, #G_stored#15604, #frontier#15472, #frontier_alt#15483, #unvisited_alt#15499, #unvisited_in_dense#15502, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_5e6ec9447a3148f88ed978fcd729a4bd

# block kernel 27
# arguments: #frontier_alt#15483 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#15499 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#15472_alt#15547 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#15472_use_dense#15567 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#15559 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#15574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#15589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#15604 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_in_dense#15502 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#15472 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##frontier#15472_alt#15547, ##frontier#15472_use_dense#15567, #G_stored#15559, #G_stored#15574, #G_stored#15589, #G_stored#15604, #frontier#15472, #frontier_alt#15483, #unvisited_alt#15499, #unvisited_in_dense#15502, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_4133eab1db964c4798fe589cb3612466(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v23)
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
# arguments: ##frontier#15472_use_dense#15567 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#15472_alt#15547 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#15559 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#15574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#15589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#15604 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#15472 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#15483 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#15499 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#15502 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#15472_in_dense#15550 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#15472_alt#15547, ##frontier#15472_in_dense#15550, #G_stored#15559, #G_stored#15574, #G_stored#15589, #G_stored#15604, #frontier#15472, #frontier_alt#15483, #unvisited_alt#15499, #unvisited_in_dense#15502, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_e04c7f9461cf4e35a62d4d1e3510e48e

# block kernel 29
# arguments: paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), ##frontier#15472_alt#15547 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#15559 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#15574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#15589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#15604 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#15472 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#15483 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#15499 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#15502 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #init_arg#15479 :: FiberTensorFType(ElementLevelFType(fv=0)), ##init_arg#15479_local#16078 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##frontier#15472_alt#15547, #G_stored#15559, #G_stored#15574, #G_stored#15589, #G_stored#15604, #frontier#15472, #frontier_alt#15483, #unvisited_alt#15499, #unvisited_in_dense#15502, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_4c3c39157d4b4000a3d3a88f2851994f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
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
# arguments: #unvisited_stored#15528 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#15529 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#15526 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#15527 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#15472_alt#15547 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#15559 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#15574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#15589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#15604 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#15472 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#15483 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#15499 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_est#15530 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_use_dense#15525 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#15472_alt#15547, #G_stored#15559, #G_stored#15574, #G_stored#15589, #G_stored#15604, #frontier#15472, #frontier_alt#15483, #unvisited_alt#15499, #unvisited_use_dense#15525, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_fb72810676b04723bf1e90f6cb8bd24c

# block kernel 31
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#15472_alt#15547 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#15559 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#15574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#15589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#15604 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#15472 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#15483 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#15499 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_nnz_count#15503 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_nnz_delta#17839 :: FiberTensorFType(ElementLevelFType(fv=0)), ##unvisited_nnz_delta#17839_local#17909 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##frontier#15472_alt#15547, #G_stored#15559, #G_stored#15574, #G_stored#15589, #G_stored#15604, #frontier#15472, #frontier_alt#15483, #unvisited_alt#15499, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, #unvisited_nnz_count#15503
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
    Finch.@finch_kernel function kernel_d696148b338f4f3e93e5f4c953510f46(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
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
# arguments: #unvisited_stored#15531 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#15532 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#15533 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#15534 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#15472_alt#15547 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#15559 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#15574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#15589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#15604 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#15472 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#15483 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#15499 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#15525 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_to_sparse#15535 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#15472_alt#15547, #G_stored#15559, #G_stored#15574, #G_stored#15589, #G_stored#15604, #frontier#15472, #frontier_alt#15483, #unvisited_alt#15499, #unvisited_to_sparse#15535, #unvisited_use_dense#15525, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_ecc59ca6b37b474c8f216ca6c0bcdc4e

# block kernel 33
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#15472_alt#15547 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#15559 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#15574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#15589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#15604 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#15472 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#15483 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#15525 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#15499 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#15472_alt#15547, #G_stored#15559, #G_stored#15574, #G_stored#15589, #G_stored#15604, #frontier#15472, #frontier_alt#15483, #unvisited_alt#15499, #unvisited_use_dense#15525, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_2d3846244e5a42e19b495c9d6d4475fb

# block kernel 34
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#15472_alt#15547 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#15559 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#15574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#15589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#15604 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#15472 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#15483 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#15525 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#15499 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#15472_alt#15547, #G_stored#15559, #G_stored#15574, #G_stored#15589, #G_stored#15604, #frontier#15472, #frontier_alt#15483, #unvisited_alt#15499, #unvisited_use_dense#15525, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_bad4d766e23542889da28a936b6b70c1(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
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
# arguments: ##unvisited_alt#15499_stored#15538 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##unvisited_alt#15499_stored#15539 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#15536 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#15537 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#15472_alt#15547 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#15559 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#15574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#15589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#15604 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#15472 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#15483 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#15499 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_est#15540 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_use_dense#15525 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#15472_alt#15547, #G_stored#15559, #G_stored#15574, #G_stored#15589, #G_stored#15604, #frontier#15472, #frontier_alt#15483, #unvisited_alt#15499, #unvisited_use_dense#15525, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_fb72810676b04723bf1e90f6cb8bd24c

# block kernel 36
# arguments: #unvisited_alt#15499 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#15472_alt#15547 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#15559 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#15574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#15589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#15604 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#15472 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#15483 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #unvisited_nnz_count#15503 :: FiberTensorFType(ElementLevelFType(fv=0)), ##unvisited_nnz_count#15503_local#18253 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##frontier#15472_alt#15547, #G_stored#15559, #G_stored#15574, #G_stored#15589, #G_stored#15604, #frontier#15472, #frontier_alt#15483, #unvisited_alt#15499, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, #unvisited_nnz_count#15503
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
    Finch.@finch_kernel function kernel_4539673d96134766835bcf1650804bc8(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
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
# arguments: #unvisited_stored#15541 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#15542 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#15543 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#15544 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#15472_alt#15547 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#15559 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#15574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#15589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#15604 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#15472 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#15483 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#15499 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#15525 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_to_sparse#15545 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#15472_alt#15547, #G_stored#15559, #G_stored#15574, #G_stored#15589, #G_stored#15604, #frontier#15472, #frontier_alt#15483, #unvisited_alt#15499, #unvisited_to_sparse#15545, #unvisited_use_dense#15525, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_ecc59ca6b37b474c8f216ca6c0bcdc4e

# block kernel 38
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#15472_alt#15547 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#15559 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#15574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#15589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#15604 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#15472 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#15483 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#15525 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#15499 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#15472_alt#15547, #G_stored#15559, #G_stored#15574, #G_stored#15589, #G_stored#15604, #frontier#15472, #frontier_alt#15483, #unvisited_alt#15499, #unvisited_use_dense#15525, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_2d3846244e5a42e19b495c9d6d4475fb

# block kernel 39
# arguments: #unvisited_alt#15499 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#15472_alt#15547 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#15559 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#15574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#15589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#15604 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#15472 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#15483 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#15525 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##frontier#15472_alt#15547, #G_stored#15559, #G_stored#15574, #G_stored#15589, #G_stored#15604, #frontier#15472, #frontier_alt#15483, #unvisited_alt#15499, #unvisited_use_dense#15525, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_ec8d96a4c9e64be1880e053f7121d075(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        for v44 = 1:v19
            for v45 = 1:v20
                v0[v45,v44] &= isequal(v1[v45,v44],0.0)
            end
        end
        return v2,v3,v4,v5,v6,v7,v8,v0,v9,v10,v11,v12,v13,v14,v1,v15,v16,v17,v18
    end
end)

# block kernel 40
# arguments: #unvisited_use_dense#15525 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#15472_alt#15547 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#15559 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#15574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#15589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#15604 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#15472 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#15483 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#15499 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_dense#15502 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#15472_alt#15547, #G_stored#15559, #G_stored#15574, #G_stored#15589, #G_stored#15604, #frontier#15472, #frontier_alt#15483, #unvisited_alt#15499, #unvisited_in_dense#15502, #unvisited_use_dense#15525, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_bd8fbcd87f0f4fadab8aaf507be85f47

# block kernel 41
# arguments: #frontier_stored#15585 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#15586 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_stored#15587 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_size#15588 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#15589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#15590 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#15472_alt#15547_size#15583 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#15472_alt#15547_size#15584 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#15472_alt#15547 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#15559 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#15574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#15604 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#15472 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#15483 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#15499 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#15502 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#15472_est#15591 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#15472_use_dense#15582 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#15472_alt#15547, ##frontier#15472_use_dense#15582, #G_stored#15559, #G_stored#15574, #G_stored#15589, #G_stored#15604, #frontier#15472, #frontier_alt#15483, #unvisited_alt#15499, #unvisited_in_dense#15502, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_867161c8224b4755ad2715ace534ffdb(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27)
        v26[] := min(((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)) * max(min(v4[],v5[]),1)),(v6[] * v7[]))
        v27[] := (v26[] > (0.04 * (v6[] * v7[])))
        return v8,v27,v9,v10,v4,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25
    end
end)

# block kernel 42
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_stored#15559 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#15574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#15589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#15604 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#15472 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#15483 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#15499 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#15502 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#15472_alt#15547 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ###frontier#15472_alt#15547_nnz_count#15551 :: FiberTensorFType(ElementLevelFType(fv=0)), ####frontier#15472_alt#15547_nnz_count#15551_local#18610 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##frontier#15472_alt#15547, #G_stored#15559, #G_stored#15574, #G_stored#15589, #G_stored#15604, #frontier#15472, #frontier_alt#15483, #unvisited_alt#15499, #unvisited_in_dense#15502, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ###frontier#15472_alt#15547_nnz_count#15551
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
    Finch.@finch_kernel function kernel_9892a3cc4b194160970e6ac368227b5f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v24)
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
# arguments: ###frontier#15472_alt#15547_stored#15592 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#15472_alt#15547_stored#15593 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#15472_alt#15547_size#15594 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#15472_alt#15547_size#15595 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#15472_alt#15547 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#15559 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#15574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#15589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#15604 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#15472 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#15483 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#15499 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#15502 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#15472_use_dense#15582 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#15472_to_sparse#15596 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#15472_alt#15547, ##frontier#15472_to_sparse#15596, ##frontier#15472_use_dense#15582, #G_stored#15559, #G_stored#15574, #G_stored#15589, #G_stored#15604, #frontier#15472, #frontier_alt#15483, #unvisited_alt#15499, #unvisited_in_dense#15502, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_caa95a7ed75d42a59ad01913b9f8f3fb

# block kernel 44
# arguments: ##frontier#15472_alt#15547 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#15472_use_dense#15582 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#15559 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#15574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#15589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#15604 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#15483 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#15499 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#15502 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#15472 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##frontier#15472_alt#15547, ##frontier#15472_use_dense#15582, #G_stored#15559, #G_stored#15574, #G_stored#15589, #G_stored#15604, #frontier#15472, #frontier_alt#15483, #unvisited_alt#15499, #unvisited_in_dense#15502, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_5e6ec9447a3148f88ed978fcd729a4bd

# block kernel 45
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#15472_alt#15547 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#15472_use_dense#15582 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#15559 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#15574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#15589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#15604 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#15483 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#15499 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#15502 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#15472 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##frontier#15472_alt#15547, ##frontier#15472_use_dense#15582, #G_stored#15559, #G_stored#15574, #G_stored#15589, #G_stored#15604, #frontier#15472, #frontier_alt#15483, #unvisited_alt#15499, #unvisited_in_dense#15502, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_1746f57ac224478088e25d6258641443(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v23)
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
# arguments: ##frontier#15472_use_dense#15582 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#15472_alt#15547 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#15559 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#15574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#15589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#15604 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#15472 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#15483 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#15499 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#15502 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#15472_in_dense#15550 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#15472_alt#15547, ##frontier#15472_in_dense#15550, #G_stored#15559, #G_stored#15574, #G_stored#15589, #G_stored#15604, #frontier#15472, #frontier_alt#15483, #unvisited_alt#15499, #unvisited_in_dense#15502, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_e04c7f9461cf4e35a62d4d1e3510e48e

# block kernel 47
# arguments: #frontier_stored#15600 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##unvisited_alt#15499_size#15601 :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_stored#15602 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_size#15603 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#15604 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##unvisited_alt#15499_stored#15605 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#15472_alt#15547_size#15598 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#15472_alt#15547_size#15599 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#15472_alt#15547 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#15559 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#15574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#15589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#15472 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#15483 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#15499 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#15502 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#15472_est#15606 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#15472_use_dense#15597 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#15472_alt#15547, ##frontier#15472_use_dense#15597, #G_stored#15559, #G_stored#15574, #G_stored#15589, #G_stored#15604, #frontier#15472, #frontier_alt#15483, #unvisited_alt#15499, #unvisited_in_dense#15502, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_26bcc79c974048ad803476a385453031(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27)
        v26[] := min(((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)) * max(min(v4[],v5[]),1)),(v6[] * v7[]))
        v27[] := (v26[] > (0.04 * (v6[] * v7[])))
        return v8,v27,v9,v10,v11,v4,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25
    end
end)

# block kernel 48
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#15499 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #G_stored#15559 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#15574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#15589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#15604 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#15472 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#15483 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_dense#15502 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#15472_alt#15547 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ###frontier#15472_alt#15547_nnz_count#15551 :: FiberTensorFType(ElementLevelFType(fv=0)), ####frontier#15472_alt#15547_nnz_count#15551_local#19041 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##frontier#15472_alt#15547, #G_stored#15559, #G_stored#15574, #G_stored#15589, #G_stored#15604, #frontier#15472, #frontier_alt#15483, #unvisited_alt#15499, #unvisited_in_dense#15502, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ###frontier#15472_alt#15547_nnz_count#15551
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
    Finch.@finch_kernel function kernel_f9f17d76935d4a959c3964ba698946b3(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v24)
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
# arguments: ###frontier#15472_alt#15547_stored#15607 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#15472_alt#15547_stored#15608 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#15472_alt#15547_size#15609 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#15472_alt#15547_size#15610 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#15472_alt#15547 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#15559 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#15574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#15589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#15604 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#15472 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#15483 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#15499 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#15502 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#15472_use_dense#15597 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#15472_to_sparse#15611 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#15472_alt#15547, ##frontier#15472_to_sparse#15611, ##frontier#15472_use_dense#15597, #G_stored#15559, #G_stored#15574, #G_stored#15589, #G_stored#15604, #frontier#15472, #frontier_alt#15483, #unvisited_alt#15499, #unvisited_in_dense#15502, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_caa95a7ed75d42a59ad01913b9f8f3fb

# block kernel 50
# arguments: ##frontier#15472_alt#15547 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#15472_use_dense#15597 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#15559 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#15574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#15589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#15604 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#15483 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#15499 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#15502 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#15472 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##frontier#15472_alt#15547, ##frontier#15472_use_dense#15597, #G_stored#15559, #G_stored#15574, #G_stored#15589, #G_stored#15604, #frontier#15472, #frontier_alt#15483, #unvisited_alt#15499, #unvisited_in_dense#15502, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_5e6ec9447a3148f88ed978fcd729a4bd

# block kernel 51
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#15499 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#15472_alt#15547 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#15472_use_dense#15597 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#15559 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#15574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#15589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#15604 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#15483 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_dense#15502 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#15472 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##frontier#15472_alt#15547, ##frontier#15472_use_dense#15597, #G_stored#15559, #G_stored#15574, #G_stored#15589, #G_stored#15604, #frontier#15472, #frontier_alt#15483, #unvisited_alt#15499, #unvisited_in_dense#15502, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_df6e818dc053427885fa58cf5f6f9876(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v23)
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
# arguments: ##frontier#15472_use_dense#15597 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#15472_alt#15547 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#15559 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#15574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#15589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#15604 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#15472 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#15483 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#15499 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#15502 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#15472_in_dense#15550 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#15472_alt#15547, ##frontier#15472_in_dense#15550, #G_stored#15559, #G_stored#15574, #G_stored#15589, #G_stored#15604, #frontier#15472, #frontier_alt#15483, #unvisited_alt#15499, #unvisited_in_dense#15502, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_e04c7f9461cf4e35a62d4d1e3510e48e

# block kernel 53
# arguments: ##frontier#15472_stored#15491 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#15472_stored#15492 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#15483_size#15489 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier_alt#15483_size#15490 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#15472_alt#15547 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#15472_in_dense#15550 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#15559 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#15574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#15589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#15604 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#15472 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#15483 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#15499 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#15502 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_est#15493 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_use_dense#15488 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#15472_alt#15547, ##frontier#15472_in_dense#15550, #G_stored#15559, #G_stored#15574, #G_stored#15589, #G_stored#15604, #frontier#15472, #frontier_alt#15483, #frontier_use_dense#15488, #unvisited_alt#15499, #unvisited_in_dense#15502, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_e3984e28f9724d2c989b1e532a20ab86(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25)
        v24[] := min((max(v0[],1) * max(v1[],1)),(v2[] * v3[]))
        v25[] := (v24[] > (0.04 * (v2[] * v3[])))
        return v4,v5,v6,v7,v8,v9,v10,v11,v25,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23
    end
end)

# block kernel 54
# arguments: ##frontier#15472_alt#15547 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#15472_in_dense#15550 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#15559 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#15574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#15589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#15604 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#15472 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#15499 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#15502 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#15483 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier_alt#15483_nnz_count#15487 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier_alt#15483_nnz_count#15487_local#19536 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##frontier#15472_alt#15547, ##frontier#15472_in_dense#15550, #G_stored#15559, #G_stored#15574, #G_stored#15589, #G_stored#15604, #frontier#15472, #frontier_alt#15483, #unvisited_alt#15499, #unvisited_in_dense#15502, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ##frontier_alt#15483_nnz_count#15487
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
    Finch.@finch_kernel function kernel_be1357d020da49f397b5f5e265f99f22(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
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
# arguments: ##frontier_alt#15483_stored#15494 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#15483_stored#15495 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#15483_size#15496 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier_alt#15483_size#15497 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#15472_alt#15547 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#15472_in_dense#15550 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#15559 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#15574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#15589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#15604 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#15472 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#15483 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#15499 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#15502 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_use_dense#15488 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_to_sparse#15498 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#15472_alt#15547, ##frontier#15472_in_dense#15550, #G_stored#15559, #G_stored#15574, #G_stored#15589, #G_stored#15604, #frontier#15472, #frontier_alt#15483, #frontier_to_sparse#15498, #frontier_use_dense#15488, #unvisited_alt#15499, #unvisited_in_dense#15502, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_324ad479fc5c408c895bde7c57c570d8(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25)
        v24[] := ((v0[] * v1[]) > (0.04 * (v2[] * v3[])))
        v25 .= false
        v25[] <<Finch.initwrite(false)>>= !(v24[])
        return v4,v5,v6,v7,v8,v9,v10,v11,v25,v24,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23
    end
end)

# block kernel 56
# arguments: ##frontier#15472_alt#15547 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#15472_in_dense#15550 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#15559 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#15574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#15589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#15604 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#15472 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#15483 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_use_dense#15488 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#15499 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#15502 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##frontier#15472_alt#15547, ##frontier#15472_in_dense#15550, #G_stored#15559, #G_stored#15574, #G_stored#15589, #G_stored#15604, #frontier#15472, #frontier_alt#15483, #frontier_use_dense#15488, #unvisited_alt#15499, #unvisited_in_dense#15502, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_2b9c217d9163484cadecd0e6c48d672a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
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
# arguments: ##frontier#15472_alt#15547 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#15472_in_dense#15550 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#15559 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#15574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#15589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#15604 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#15472 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#15483 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_use_dense#15488 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#15499 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#15502 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##frontier#15472_alt#15547, ##frontier#15472_in_dense#15550, #G_stored#15559, #G_stored#15574, #G_stored#15589, #G_stored#15604, #frontier#15472, #frontier_alt#15483, #frontier_use_dense#15488, #unvisited_alt#15499, #unvisited_in_dense#15502, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_2b9c217d9163484cadecd0e6c48d672a

# block kernel 58
# arguments: ##frontier#15472_stored#15491 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#15472_stored#15492 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#15483_size#15489 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier_alt#15483_size#15490 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#15472_alt#15547 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#15472_in_dense#15550 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#15559 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#15574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#15589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#15604 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#15472 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#15483 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#15499 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#15502 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_est#15493 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_use_dense#15488 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#15472_alt#15547, ##frontier#15472_in_dense#15550, #G_stored#15559, #G_stored#15574, #G_stored#15589, #G_stored#15604, #frontier#15472, #frontier_alt#15483, #frontier_use_dense#15488, #unvisited_alt#15499, #unvisited_in_dense#15502, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_e3984e28f9724d2c989b1e532a20ab86

# block kernel 59
# arguments: #frontier#15472 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#15472_alt#15547 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#15472_in_dense#15550 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#15559 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#15574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#15589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#15604 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_alt#15499 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#15502 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#15483 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier_alt#15483_nnz_count#15487 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier_alt#15483_nnz_count#15487_local#19900 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##frontier#15472_alt#15547, ##frontier#15472_in_dense#15550, #G_stored#15559, #G_stored#15574, #G_stored#15589, #G_stored#15604, #frontier#15472, #frontier_alt#15483, #unvisited_alt#15499, #unvisited_in_dense#15502, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ##frontier_alt#15483_nnz_count#15487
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
    Finch.@finch_kernel function kernel_daa6c48c5c844e469078bee414e4dde2(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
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
# arguments: ##frontier_alt#15483_stored#15494 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#15483_stored#15495 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#15483_size#15496 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier_alt#15483_size#15497 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#15472_alt#15547 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#15472_in_dense#15550 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#15559 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#15574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#15589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#15604 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#15472 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#15483 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#15499 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#15502 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_use_dense#15488 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_to_sparse#15498 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#15472_alt#15547, ##frontier#15472_in_dense#15550, #G_stored#15559, #G_stored#15574, #G_stored#15589, #G_stored#15604, #frontier#15472, #frontier_alt#15483, #frontier_to_sparse#15498, #frontier_use_dense#15488, #unvisited_alt#15499, #unvisited_in_dense#15502, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_324ad479fc5c408c895bde7c57c570d8

# block kernel 61
# arguments: #frontier_alt#15483 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#15472_alt#15547 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#15472_in_dense#15550 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#15559 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#15574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#15589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#15604 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#15472 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_use_dense#15488 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#15499 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#15502 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##frontier#15472_alt#15547, ##frontier#15472_in_dense#15550, #G_stored#15559, #G_stored#15574, #G_stored#15589, #G_stored#15604, #frontier#15472, #frontier_alt#15483, #frontier_use_dense#15488, #unvisited_alt#15499, #unvisited_in_dense#15502, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_7b738c1d87f24f59956f5a5a4e0955e0(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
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
# arguments: #frontier#15472 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#15472_alt#15547 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#15472_in_dense#15550 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#15559 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#15574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#15589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#15604 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#15483 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_use_dense#15488 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#15499 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#15502 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##frontier#15472_alt#15547, ##frontier#15472_in_dense#15550, #G_stored#15559, #G_stored#15574, #G_stored#15589, #G_stored#15604, #frontier#15472, #frontier_alt#15483, #frontier_use_dense#15488, #unvisited_alt#15499, #unvisited_in_dense#15502, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_e8730b3184ea44998a09af5ccd7ed546(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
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
# arguments: #frontier_use_dense#15488 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#15472_alt#15547 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#15472_in_dense#15550 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#15559 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#15574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#15589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#15604 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#15472 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#15483 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#15499 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#15502 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_in_dense#15486 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#15472_alt#15547, ##frontier#15472_in_dense#15550, #G_stored#15559, #G_stored#15574, #G_stored#15589, #G_stored#15604, #frontier#15472, #frontier_alt#15483, #frontier_in_dense#15486, #frontier_use_dense#15488, #unvisited_alt#15499, #unvisited_in_dense#15502, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_7548b357f6df48feaf641debe50df273(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        v21 .= false
        v21[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v5,v6,v7,v8,v21,v0,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20
    end
end)

# block kernel 64
# arguments: #frontier_alt#15483 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#15472_alt#15547 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#15472_in_dense#15550 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#15559 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#15574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#15589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#15604 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#15472 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_in_dense#15486 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#15499 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#15502 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), #nonempty_local#20189 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool)
# produces: ##frontier#15472_alt#15547, ##frontier#15472_in_dense#15550, #G_stored#15559, #G_stored#15574, #G_stored#15589, #G_stored#15604, #frontier#15472, #frontier_alt#15483, #frontier_in_dense#15486, #unvisited_alt#15499, #unvisited_in_dense#15502, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_abc6c3a955da426b84588be77e713d25(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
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
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#15472_alt#15547 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#15472_in_dense#15550 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#15559 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#15574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#15589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#15604 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#15472 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#15483 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_in_dense#15486 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#15499 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#15502 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), #nonempty_local#20263 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool)
# produces: ##frontier#15472_alt#15547, ##frontier#15472_in_dense#15550, #G_stored#15559, #G_stored#15574, #G_stored#15589, #G_stored#15604, #frontier#15472, #frontier_alt#15483, #frontier_in_dense#15486, #unvisited_alt#15499, #unvisited_in_dense#15502, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_cc0dda6881fe4c7bb085869862eabcfc(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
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
# arguments: #unvisited_in_dense#15502 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#15472_in_dense#15550 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_alt#15546 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#15472_in_dense#15550, #unvisited_in_alt#15546, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_7f2f62a5306a454082a16e7cb2c49c32(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v10 .= false
        v10[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v10,v2,v3,v4,v5,v6,v7,v8,v9
    end
end)

# block kernel 67
# arguments: bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #condition#15480 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #condition#15480, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_c24f6f1af59c4165a280eda8896377af(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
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
# arguments: #W_alt#15612 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #condition#15480 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#15615 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #W_alt#15612, #W_in_dense#15615, #condition#15480, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_a2655471af344e96b2973fa192c6cc2c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v10[] := false
        return v0,v10,v1,v2,v3,v4,v5,v6,v7,v8,v9
    end
end)

# block kernel 69
# arguments: #W_alt#15612 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#15615 :: FiberTensorFType(ElementLevelFType(fv=False)), #condition#15480 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#15628 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_in_dense#15631 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #W_alt#15612, #W_in_dense#15615, #condition#15480, #upd_alt#15628, #upd_in_dense#15631, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_f2de81c54e044555a6ebb63182e6f2eb(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12[] := false
        return v0,v1,v2,v3,v12,v4,v5,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 70
# arguments: d :: FiberTensorFType(ElementLevelFType(fv=0)), #H_slice#15466 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), #H_size#15467 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#15468 :: FiberTensorFType(ElementLevelFType(fv=0)), #W_alt#15612 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_alt#15628 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #init_arg#15481 :: FiberTensorFType(ElementLevelFType(fv=0)), ##init_arg#15481_local#20463 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: #H_size#15467, #H_size#15468, #H_slice#15466, #W_alt#15612, #upd_alt#15628, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_a5547f2d0ddb4dc89b560bcb0821fd61(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v18,v19)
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
# arguments: ##H_slice#15466_stored#15620 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##H_slice#15466_stored#15621 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##W_alt#15612_size#15618 :: FiberTensorFType(ElementLevelFType(fv=0)), ##W_alt#15612_size#15619 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#15467 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#15468 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_slice#15466 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #W_alt#15612 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_alt#15628 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #W_est#15622 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #W_use_dense#15617 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #H_size#15467, #H_size#15468, #H_slice#15466, #W_alt#15612, #W_use_dense#15617, #upd_alt#15628, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_b1ed4f238f61457fb40b6703245d39c9(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v17[] := min((v0[] * v1[]),(v2[] * v3[]))
        v18[] := (v17[] > (0.04 * (v2[] * v3[])))
        return v4,v5,v6,v7,v18,v8,v9,v10,v11,v12,v13,v14,v15,v16
    end
end)

# block kernel 72
# arguments: #H_slice#15466 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #H_size#15467 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#15468 :: FiberTensorFType(ElementLevelFType(fv=0)), #upd_alt#15628 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #W_alt#15612 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##W_alt#15612_nnz_count#15616 :: FiberTensorFType(ElementLevelFType(fv=0)), ###W_alt#15612_nnz_count#15616_local#20572 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: #H_size#15467, #H_size#15468, #W_alt#15612, #upd_alt#15628, G, H, W, bc_update, d, nS0, paths, upd, ##W_alt#15612_nnz_count#15616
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
    Finch.@finch_kernel function kernel_236447dbaa0c4918adac325311cfd793(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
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
# arguments: ##W_alt#15612_stored#15623 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##W_alt#15612_stored#15624 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##W_alt#15612_size#15625 :: FiberTensorFType(ElementLevelFType(fv=0)), ##W_alt#15612_size#15626 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#15467 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#15468 :: FiberTensorFType(ElementLevelFType(fv=0)), #W_alt#15612 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_alt#15628 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #W_use_dense#15617 :: FiberTensorFType(ElementLevelFType(fv=False)), #W_to_sparse#15627 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #H_size#15467, #H_size#15468, #W_alt#15612, #W_to_sparse#15627, #W_use_dense#15617, #upd_alt#15628, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_d82e94577ad949379dccb7c662bdc1d6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v16[] := ((v0[] * v1[]) > (0.04 * (v2[] * v3[])))
        v17 .= false
        v17[] <<Finch.initwrite(false)>>= !(v16[])
        return v4,v5,v6,v17,v16,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 74
# arguments: #W_alt#15612 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #H_size#15467 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#15468 :: FiberTensorFType(ElementLevelFType(fv=0)), #W_use_dense#15617 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#15628 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: #H_size#15467, #H_size#15468, #W_alt#15612, #W_use_dense#15617, #upd_alt#15628, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_6d343298d9b84c0a9dab0e7bf0394145(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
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
# arguments: #H_slice#15466 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #H_size#15467 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#15468 :: FiberTensorFType(ElementLevelFType(fv=0)), #W_alt#15612 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_use_dense#15617 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#15628 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: #H_size#15467, #H_size#15468, #W_alt#15612, #W_use_dense#15617, #upd_alt#15628, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_fb0698ec9bbc4fcb9f4676ed4d8d3b07(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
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
# arguments: #W_use_dense#15617 :: FiberTensorFType(ElementLevelFType(fv=False)), #H_size#15467 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#15468 :: FiberTensorFType(ElementLevelFType(fv=0)), #W_alt#15612 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_alt#15628 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#15615 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #H_size#15467, #H_size#15468, #W_alt#15612, #W_in_dense#15615, #W_use_dense#15617, #upd_alt#15628, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_1898102e1eed4c89a92e932dced6a290(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v13,v0,v4,v5,v6,v7,v8,v9,v10,v11,v12
    end
end)

# block kernel 77
# arguments: d :: FiberTensorFType(ElementLevelFType(fv=0)), #H_slice#15469 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), #W_alt#15612 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#15615 :: FiberTensorFType(ElementLevelFType(fv=False)), #W_use_dense#15617 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#15628 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #init_arg#15482 :: FiberTensorFType(ElementLevelFType(fv=0)), ##init_arg#15482_local#20816 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: #H_slice#15469, #W_alt#15612, #W_in_dense#15615, #W_use_dense#15617, #upd_alt#15628, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_ce269aedaeb74e1eb6bcb012c8ebda45(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v18,v19)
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
# arguments: ##H_slice#15469_stored#15636 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##H_slice#15469_stored#15637 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##upd_alt#15628_size#15634 :: FiberTensorFType(ElementLevelFType(fv=0)), ##upd_alt#15628_size#15635 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_slice#15469 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #W_alt#15612 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#15615 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#15628 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_est#15638 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #upd_use_dense#15633 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #H_slice#15469, #W_alt#15612, #W_in_dense#15615, #upd_alt#15628, #upd_use_dense#15633, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_d642ece9a27d4be0a8cae9dc65f0410e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v16[] := min((v0[] * v1[]),(v2[] * v3[]))
        v17[] := (v16[] > (0.04 * (v2[] * v3[])))
        return v4,v5,v6,v7,v17,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 79
# arguments: #H_slice#15469 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #W_alt#15612 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#15615 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_alt#15628 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##upd_alt#15628_nnz_count#15632 :: FiberTensorFType(ElementLevelFType(fv=0)), ###upd_alt#15628_nnz_count#15632_local#20924 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: #W_alt#15612, #W_in_dense#15615, #upd_alt#15628, G, H, W, bc_update, d, nS0, paths, upd, ##upd_alt#15628_nnz_count#15632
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
    Finch.@finch_kernel function kernel_4d90ad63a18a4667a14d19f785b86db5(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v17)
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
# arguments: ##upd_alt#15628_stored#15639 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##upd_alt#15628_stored#15640 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##upd_alt#15628_size#15641 :: FiberTensorFType(ElementLevelFType(fv=0)), ##upd_alt#15628_size#15642 :: FiberTensorFType(ElementLevelFType(fv=0)), #W_alt#15612 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#15615 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#15628 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_use_dense#15633 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_to_sparse#15643 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #W_alt#15612, #W_in_dense#15615, #upd_alt#15628, #upd_to_sparse#15643, #upd_use_dense#15633, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_9a6c660204dd46338dd4698416dd44d0(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v15[] := ((v0[] * v1[]) > (0.04 * (v2[] * v3[])))
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= !(v15[])
        return v4,v5,v6,v16,v15,v7,v8,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 81
# arguments: #upd_alt#15628 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_alt#15612 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#15615 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_use_dense#15633 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: #W_alt#15612, #W_in_dense#15615, #upd_alt#15628, #upd_use_dense#15633, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_e38817cefd44456b99b2afe2ecfe98fe(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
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
# arguments: #H_slice#15469 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #W_alt#15612 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#15615 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#15628 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_use_dense#15633 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: #W_alt#15612, #W_in_dense#15615, #upd_alt#15628, #upd_use_dense#15633, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_1688acd18915457bbc9cd6af692b8fc7(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v16)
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
# arguments: #upd_use_dense#15633 :: FiberTensorFType(ElementLevelFType(fv=False)), #W_alt#15612 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#15615 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#15628 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_in_dense#15631 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #W_alt#15612, #W_in_dense#15615, #upd_alt#15628, #upd_in_dense#15631, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_be53c7062ce5497b914efe55d2ee6886(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v12,v4,v5,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 84
# arguments: ##H_slice#15469_stored#15647 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##H_slice#15469_stored#15648 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##upd_alt#15628_size#15645 :: FiberTensorFType(ElementLevelFType(fv=0)), ##upd_alt#15628_size#15646 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_slice#15469 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #W_alt#15612 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#15615 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#15628 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_est#15649 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #upd_use_dense#15644 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #H_slice#15469, #W_alt#15612, #W_in_dense#15615, #upd_alt#15628, #upd_use_dense#15644, G, H, W, bc_update, d, nS0, paths, upd
# reuses kernel_d642ece9a27d4be0a8cae9dc65f0410e

# block kernel 85
# arguments: #H_slice#15469 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #W_alt#15612 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#15615 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_alt#15628 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##upd_alt#15628_nnz_count#15632 :: FiberTensorFType(ElementLevelFType(fv=0)), ###upd_alt#15628_nnz_count#15632_local#21217 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: #W_alt#15612, #W_in_dense#15615, #upd_alt#15628, G, H, W, bc_update, d, nS0, paths, upd, ##upd_alt#15628_nnz_count#15632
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
    Finch.@finch_kernel function kernel_8b02fea59ba243d4b72c7e7bb9b3d0f3(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v17)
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
# arguments: ##upd_alt#15628_stored#15650 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##upd_alt#15628_stored#15651 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##upd_alt#15628_size#15652 :: FiberTensorFType(ElementLevelFType(fv=0)), ##upd_alt#15628_size#15653 :: FiberTensorFType(ElementLevelFType(fv=0)), #W_alt#15612 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#15615 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#15628 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_use_dense#15644 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_to_sparse#15654 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #W_alt#15612, #W_in_dense#15615, #upd_alt#15628, #upd_to_sparse#15654, #upd_use_dense#15644, G, H, W, bc_update, d, nS0, paths, upd
# reuses kernel_9a6c660204dd46338dd4698416dd44d0

# block kernel 87
# arguments: #upd_alt#15628 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_alt#15612 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#15615 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_use_dense#15644 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: #W_alt#15612, #W_in_dense#15615, #upd_alt#15628, #upd_use_dense#15644, G, H, W, bc_update, d, nS0, paths, upd
# reuses kernel_e38817cefd44456b99b2afe2ecfe98fe

# block kernel 88
# arguments: #H_slice#15469 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #W_alt#15612 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#15615 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#15628 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_use_dense#15644 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: #W_alt#15612, #W_in_dense#15615, #upd_alt#15628, #upd_use_dense#15644, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_9b2ec61f821f4e89b208bfd281638fe5(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v16)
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
# arguments: #upd_use_dense#15644 :: FiberTensorFType(ElementLevelFType(fv=False)), #W_alt#15612 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#15615 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#15628 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_in_dense#15631 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #W_alt#15612, #W_in_dense#15615, #upd_alt#15628, #upd_in_dense#15631, G, H, W, bc_update, d, nS0, paths, upd
# reuses kernel_be53c7062ce5497b914efe55d2ee6886

# block kernel 90
# arguments: bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_alt#15628 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_alt#15612 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#15615 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_in_dense#15631 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: #W_alt#15612, #W_in_dense#15615, #upd_alt#15628, #upd_in_dense#15631, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_970e7f92deff4b8cabec2dd74a0a38e4(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        for v29 = 1:v12
            for v30 = 1:v13
                v0[v30,v29] += (v1[v30,v29] * v2[v30,v29])
            end
        end
        return v3,v4,v1,v5,v6,v7,v8,v0,v9,v10,v2,v11
    end
end)

# block kernel 91
# arguments: bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_alt#15612 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#15615 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#15628 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_in_dense#15631 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #W_alt#15612, #W_in_dense#15615, #upd_alt#15628, #upd_in_dense#15631, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_03791ca024f643ef8c8d122594cb2ebf(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        for v29 = 1:v12
            for v30 = 1:v13
                v0[v30,v29] += (v1[v30,v29] * v2[v30,v29])
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v0,v10,v11,v2,v1
    end
end)

# block kernel 92
# arguments: d :: FiberTensorFType(ElementLevelFType(fv=0)), #W_alt#15612 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#15615 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#15628 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_in_dense#15631 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #d#15477 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#15480 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #W_alt#15612, #W_in_dense#15615, #condition#15480, #upd_alt#15628, #upd_in_dense#15631, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_bb7e591815a84aab87e553a6d0b2c413(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v12[] := (v0[] - 1)
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= (v12[] > 2)
        return v1,v2,v13,v3,v4,v5,v6,v7,v8,v12,v9,v10,v11
    end
end)

# block kernel 93
# arguments: bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), centrality :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #centrality#15475 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #nS0_local#21551 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: centrality
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v4 = Finch.Scalar{0, Int64}(0)
        v5 = 1
        v6 = 1
    Finch.@finch_kernel function kernel_a19b5771afaf4fcc9cf7dfd62fba9f6c(v0,v1,v2,v3,v4,v5,v6)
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
    local nS0, nG0, paths, H, unvisited, _unvisited_nnz_count_15503, bc_update, W, upd, frontier, d, nonempty, __unvisited_nnz_count_15503_local_15704, _init_arg_15473, _init_arg_15474, _frontier_15472, _init_arg_15484, _init_arg_15485, _frontier_alt_15483, __frontier_alt_15483_nnz_count_15487, _frontier_in_dense_15486, _init_arg_15500, _init_arg_15501, _unvisited_alt_15499, _unvisited_in_dense_15502, _init_arg_15548, _init_arg_15549, __frontier_15472_alt_15547, ___frontier_15472_alt_15547_nnz_count_15551, __frontier_15472_in_dense_15550, _G_stored_15559, _G_stored_15574, _G_stored_15589, _G_stored_15604, _init_arg_15479, __init_arg_15479_local_16006, _unvisited_size_15505, _unvisited_size_15506, _unvisited_stored_15507, _unvisited_stored_15508, _unvisited_est_15509, _unvisited_use_dense_15504, _unvisited_nnz_delta_16219, __unvisited_nnz_delta_16219_local_16289, _unvisited_stored_15510, _unvisited_stored_15511, _unvisited_size_15512, _unvisited_size_15513, _unvisited_to_sparse_15514, _unvisited_size_15515, _unvisited_size_15516, __unvisited_alt_15499_stored_15517, __unvisited_alt_15499_stored_15518, _unvisited_est_15519, __unvisited_nnz_count_15503_local_16633, _unvisited_stored_15520, _unvisited_stored_15521, _unvisited_size_15522, _unvisited_size_15523, _unvisited_to_sparse_15524, ___frontier_15472_alt_15547_size_15553, ___frontier_15472_alt_15547_size_15554, __frontier_alt_15483_size_15555, _unvisited_stored_15556, __frontier_alt_15483_size_15557, _G_size_15558, _unvisited_stored_15560, __frontier_15472_est_15561, __frontier_15472_use_dense_15552, ____frontier_15472_alt_15547_nnz_count_15551_local_16990, ___frontier_15472_alt_15547_stored_15562, ___frontier_15472_alt_15547_stored_15563, ___frontier_15472_alt_15547_size_15564, ___frontier_15472_alt_15547_size_15565, __frontier_15472_to_sparse_15566, ___frontier_15472_alt_15547_size_15568, ___frontier_15472_alt_15547_size_15569, __frontier_alt_15483_size_15570, __unvisited_alt_15499_size_15571, __frontier_alt_15483_size_15572, _G_size_15573, __unvisited_alt_15499_stored_15575, __frontier_15472_est_15576, __frontier_15472_use_dense_15567, ____frontier_15472_alt_15547_nnz_count_15551_local_17421, ___frontier_15472_alt_15547_stored_15577, ___frontier_15472_alt_15547_stored_15578, ___frontier_15472_alt_15547_size_15579, ___frontier_15472_alt_15547_size_15580, __frontier_15472_to_sparse_15581, __init_arg_15479_local_16078, _unvisited_size_15526, _unvisited_size_15527, _unvisited_stored_15528, _unvisited_stored_15529, _unvisited_est_15530, _unvisited_use_dense_15525, _unvisited_nnz_delta_17839, __unvisited_nnz_delta_17839_local_17909, _unvisited_stored_15531, _unvisited_stored_15532, _unvisited_size_15533, _unvisited_size_15534, _unvisited_to_sparse_15535, _unvisited_size_15536, _unvisited_size_15537, __unvisited_alt_15499_stored_15538, __unvisited_alt_15499_stored_15539, _unvisited_est_15540, __unvisited_nnz_count_15503_local_18253, _unvisited_stored_15541, _unvisited_stored_15542, _unvisited_size_15543, _unvisited_size_15544, _unvisited_to_sparse_15545, ___frontier_15472_alt_15547_size_15583, ___frontier_15472_alt_15547_size_15584, _frontier_stored_15585, _unvisited_stored_15586, _frontier_stored_15587, _G_size_15588, _unvisited_stored_15590, __frontier_15472_est_15591, __frontier_15472_use_dense_15582, ____frontier_15472_alt_15547_nnz_count_15551_local_18610, ___frontier_15472_alt_15547_stored_15592, ___frontier_15472_alt_15547_stored_15593, ___frontier_15472_alt_15547_size_15594, ___frontier_15472_alt_15547_size_15595, __frontier_15472_to_sparse_15596, ___frontier_15472_alt_15547_size_15598, ___frontier_15472_alt_15547_size_15599, _frontier_stored_15600, __unvisited_alt_15499_size_15601, _frontier_stored_15602, _G_size_15603, __unvisited_alt_15499_stored_15605, __frontier_15472_est_15606, __frontier_15472_use_dense_15597, ____frontier_15472_alt_15547_nnz_count_15551_local_19041, ___frontier_15472_alt_15547_stored_15607, ___frontier_15472_alt_15547_stored_15608, ___frontier_15472_alt_15547_size_15609, ___frontier_15472_alt_15547_size_15610, __frontier_15472_to_sparse_15611, __frontier_alt_15483_size_15489, __frontier_alt_15483_size_15490, __frontier_15472_stored_15491, __frontier_15472_stored_15492, _frontier_est_15493, _frontier_use_dense_15488, ___frontier_alt_15483_nnz_count_15487_local_19536, __frontier_alt_15483_stored_15494, __frontier_alt_15483_stored_15495, __frontier_alt_15483_size_15496, __frontier_alt_15483_size_15497, _frontier_to_sparse_15498, ___frontier_alt_15483_nnz_count_15487_local_19900, _nonempty_local_20189, _nonempty_local_20263, _unvisited_in_alt_15546, _condition_15480, _init_arg_15613, _init_arg_15614, _W_alt_15612, __W_alt_15612_nnz_count_15616, _W_in_dense_15615, _init_arg_15629, _init_arg_15630, _upd_alt_15628, __upd_alt_15628_nnz_count_15632, _upd_in_dense_15631, _H_size_15467, _H_size_15468, _H_slice_15466, _init_arg_15481, __init_arg_15481_local_20463, __W_alt_15612_size_15618, __W_alt_15612_size_15619, __H_slice_15466_stored_15620, __H_slice_15466_stored_15621, _W_est_15622, _W_use_dense_15617, ___W_alt_15612_nnz_count_15616_local_20572, __W_alt_15612_stored_15623, __W_alt_15612_stored_15624, __W_alt_15612_size_15625, __W_alt_15612_size_15626, _W_to_sparse_15627, _H_slice_15469, _init_arg_15482, __init_arg_15482_local_20816, __upd_alt_15628_size_15634, __upd_alt_15628_size_15635, __H_slice_15469_stored_15636, __H_slice_15469_stored_15637, _upd_est_15638, _upd_use_dense_15633, ___upd_alt_15628_nnz_count_15632_local_20924, __upd_alt_15628_stored_15639, __upd_alt_15628_stored_15640, __upd_alt_15628_size_15641, __upd_alt_15628_size_15642, _upd_to_sparse_15643, __upd_alt_15628_size_15645, __upd_alt_15628_size_15646, __H_slice_15469_stored_15647, __H_slice_15469_stored_15648, _upd_est_15649, _upd_use_dense_15644, ___upd_alt_15628_nnz_count_15632_local_21217, __upd_alt_15628_stored_15650, __upd_alt_15628_stored_15651, __upd_alt_15628_size_15652, __upd_alt_15628_size_15653, _upd_to_sparse_15654, _d_15477, centrality, _centrality_15475, _nS0_local_21551
    glam_args = (G, S, )
    nS0 = glam_size(S, 0)
    nG0 = glam_size(G, 0)
    paths = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(nS0[]) * Int(nG0[]))), Int(nG0[])), Int(nS0[])))
    H = Finch.Tensor(Finch.SparseHashLevel{Int64}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, fill(Bool(false), 0)), Int(nG0[]), Finch.PlusOneVector(zeros(Int64, 0 * Int(nS0[]) + 1)), Finch.PlusOneVector(Int64[])), Int(nS0[])), Int(nG0[]), 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(zeros(Int64, 2)), UInt8[], Int64[], Tuple{Int64,Int64,UInt8}[], Int64[], zeros(Int, 1)))
    unvisited = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(nS0[]) * Int(nG0[]))), Int(nG0[])), Int(nS0[])))
    _unvisited_nnz_count_15503 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
    _unvisited_nnz_count_15503 = glam_release!(_unvisited_nnz_count_15503, glam_args)
    bc_update = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(nS0[]) * Int(nG0[]))), Int(nG0[])), Int(nS0[])))
    W = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(nS0[]) * Int(nG0[]))), Int(nG0[]), Finch.PlusOneVector(zeros(Int64, Int(nS0[]) + 1)), zeros(Bool, Int(nS0[]) * Int(nG0[])), Finch.PlusOneVector(Int64[])), Int(nS0[])))
    upd = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(nS0[]) * Int(nG0[]))), Int(nG0[]), Finch.PlusOneVector(zeros(Int64, Int(nS0[]) + 1)), zeros(Bool, Int(nS0[]) * Int(nG0[])), Finch.PlusOneVector(Int64[])), Int(nS0[])))
    nG0 = glam_release!(nG0, glam_args)
    frontier = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(S, 0), finch_size(S, 1), ))
    d = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    nonempty = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    _unvisited_nnz_count_15503 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    __unvisited_nnz_count_15503_local_15704 = Finch.Scalar{0, Int64}(0)
    (G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, _unvisited_nnz_count_15503, ) = kernel_684cab188f944274bf977598a70f7ea9(S, paths, unvisited, G, H, W, bc_update, nS0, upd, frontier, d, nonempty, _unvisited_nnz_count_15503, __unvisited_nnz_count_15503_local_15704, finch_size(S, 0), finch_size(S, 1), finch_size(unvisited, 0), finch_size(unvisited, 1))
    __unvisited_nnz_count_15503_local_15704 = glam_release!(__unvisited_nnz_count_15503_local_15704, glam_args)
    _init_arg_15473 = glam_size(frontier, 0)
    _init_arg_15474 = glam_size(frontier, 1)
    _frontier_15472 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(_init_arg_15473[]) * Int(_init_arg_15474[]))), Int(_init_arg_15474[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_15473[]) + 1)), zeros(Bool, Int(_init_arg_15473[]) * Int(_init_arg_15474[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_15473[])))
    _init_arg_15473 = glam_release!(_init_arg_15473, glam_args)
    _init_arg_15474 = glam_release!(_init_arg_15474, glam_args)
    _init_arg_15484 = glam_size(frontier, 0)
    _init_arg_15485 = glam_size(frontier, 1)
    _frontier_alt_15483 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(_init_arg_15484[]) * Int(_init_arg_15485[]))), Int(_init_arg_15485[])), Int(_init_arg_15484[])))
    _init_arg_15484 = glam_release!(_init_arg_15484, glam_args)
    _init_arg_15485 = glam_release!(_init_arg_15485, glam_args)
    __frontier_alt_15483_nnz_count_15487 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
    __frontier_alt_15483_nnz_count_15487 = glam_release!(__frontier_alt_15483_nnz_count_15487, glam_args)
    _frontier_in_dense_15486 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (_frontier_15472, _frontier_alt_15483, _frontier_in_dense_15486, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, ) = kernel_3c2bf2a551a84082aa3d66ec8418a916(_frontier_15472, _frontier_alt_15483, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, _frontier_in_dense_15486)
    _init_arg_15500 = glam_size(unvisited, 0)
    _init_arg_15501 = glam_size(unvisited, 1)
    _unvisited_alt_15499 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_15500[]) * Int(_init_arg_15501[]))), Int(_init_arg_15501[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_15500[]) + 1)), zeros(Bool, Int(_init_arg_15500[]) * Int(_init_arg_15501[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_15500[])))
    _init_arg_15500 = glam_release!(_init_arg_15500, glam_args)
    _init_arg_15501 = glam_release!(_init_arg_15501, glam_args)
    _unvisited_in_dense_15502 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (_frontier_15472, _frontier_alt_15483, _frontier_in_dense_15486, _unvisited_alt_15499, _unvisited_in_dense_15502, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, ) = kernel_42344efe4e774e5b90b943a3c507e09a(_frontier_15472, _frontier_alt_15483, _frontier_in_dense_15486, _unvisited_alt_15499, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, _unvisited_in_dense_15502)
    _init_arg_15548 = glam_size(_frontier_15472, 0)
    _init_arg_15549 = glam_size(_frontier_15472, 1)
    __frontier_15472_alt_15547 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(_init_arg_15548[]) * Int(_init_arg_15549[]))), Int(_init_arg_15549[])), Int(_init_arg_15548[])))
    _init_arg_15548 = glam_release!(_init_arg_15548, glam_args)
    _init_arg_15549 = glam_release!(_init_arg_15549, glam_args)
    ___frontier_15472_alt_15547_nnz_count_15551 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
    __frontier_15472_in_dense_15550 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (__frontier_15472_alt_15547, __frontier_15472_in_dense_15550, _frontier_15472, _frontier_alt_15483, _frontier_in_dense_15486, _unvisited_alt_15499, _unvisited_in_dense_15502, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, ) = kernel_d0d58397c2e043e38adb364f3e252fcc(__frontier_15472_alt_15547, _frontier_15472, _frontier_alt_15483, _frontier_in_dense_15486, _unvisited_alt_15499, _unvisited_in_dense_15502, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, __frontier_15472_in_dense_15550)
    _G_stored_15559 = glam_dimension_size(G, 1)
    _G_stored_15574 = glam_dimension_size(G, 1)
    _G_stored_15589 = glam_dimension_size(G, 1)
    _G_stored_15604 = glam_dimension_size(G, 1)
    while nonempty[]
        nonempty = glam_release!(nonempty, glam_args)
        (__frontier_15472_alt_15547, _G_stored_15559, _G_stored_15574, _G_stored_15589, _G_stored_15604, _frontier_15472, _frontier_alt_15483, _frontier_in_dense_15486, _unvisited_alt_15499, _unvisited_in_dense_15502, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_4769d6ea24d646818f4b0d85458d09c0(d, __frontier_15472_alt_15547, _G_stored_15559, _G_stored_15574, _G_stored_15589, _G_stored_15604, _frontier_15472, _frontier_alt_15483, _frontier_in_dense_15486, _unvisited_alt_15499, _unvisited_in_dense_15502, G, H, W, bc_update, frontier, nS0, paths, unvisited, upd)
        __frontier_15472_in_dense_15550 = glam_release!(__frontier_15472_in_dense_15550, glam_args)
        if _frontier_in_dense_15486[]
            _frontier_in_dense_15486 = glam_release!(_frontier_in_dense_15486, glam_args)
            _init_arg_15479 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            __init_arg_15479_local_16006 = Finch.Scalar{0, Int64}(0)
            (__frontier_15472_alt_15547, _G_stored_15559, _G_stored_15574, _G_stored_15589, _G_stored_15604, _frontier_15472, _frontier_alt_15483, _unvisited_alt_15499, _unvisited_in_dense_15502, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_b14cac2f68cb476fba39592da8721ece(paths, _frontier_alt_15483, d, H, __frontier_15472_alt_15547, _G_stored_15559, _G_stored_15574, _G_stored_15589, _G_stored_15604, _frontier_15472, _unvisited_alt_15499, _unvisited_in_dense_15502, G, W, bc_update, frontier, nS0, unvisited, upd, _init_arg_15479, __init_arg_15479_local_16006, finch_size(paths, 0), finch_size(paths, 1))
            __init_arg_15479_local_16006 = glam_release!(__init_arg_15479_local_16006, glam_args)
            _init_arg_15479 = glam_release!(_init_arg_15479, glam_args)
            if _unvisited_in_dense_15502[]
                _unvisited_in_dense_15502 = glam_release!(_unvisited_in_dense_15502, glam_args)
                _unvisited_size_15505 = glam_size(unvisited, 0)
                _unvisited_size_15506 = glam_size(unvisited, 1)
                _unvisited_stored_15507 = glam_nnz(unvisited, _unvisited_nnz_count_15503, 0)
                _unvisited_stored_15508 = glam_nnz(unvisited, _unvisited_nnz_count_15503, 1)
                _unvisited_est_15509 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _unvisited_use_dense_15504 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_15472_alt_15547, _G_stored_15559, _G_stored_15574, _G_stored_15589, _G_stored_15604, _frontier_15472, _frontier_alt_15483, _unvisited_alt_15499, _unvisited_use_dense_15504, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_fb72810676b04723bf1e90f6cb8bd24c(_unvisited_stored_15507, _unvisited_stored_15508, _unvisited_size_15505, _unvisited_size_15506, __frontier_15472_alt_15547, _G_stored_15559, _G_stored_15574, _G_stored_15589, _G_stored_15604, _frontier_15472, _frontier_alt_15483, _unvisited_alt_15499, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_est_15509, _unvisited_use_dense_15504)
                _unvisited_est_15509 = glam_release!(_unvisited_est_15509, glam_args)
                _unvisited_size_15505 = glam_release!(_unvisited_size_15505, glam_args)
                _unvisited_size_15506 = glam_release!(_unvisited_size_15506, glam_args)
                _unvisited_stored_15507 = glam_release!(_unvisited_stored_15507, glam_args)
                _unvisited_stored_15508 = glam_release!(_unvisited_stored_15508, glam_args)
                if _unvisited_use_dense_15504[]
                    _unvisited_nnz_delta_16219 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    __unvisited_nnz_delta_16219_local_16289 = Finch.Scalar{0, Int64}(0)
                    (__frontier_15472_alt_15547, _G_stored_15559, _G_stored_15574, _G_stored_15589, _G_stored_15604, _frontier_15472, _frontier_alt_15483, _unvisited_alt_15499, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_nnz_count_15503, ) = kernel_9faf784993d349abb544597968133622(unvisited, _frontier_alt_15483, __frontier_15472_alt_15547, _G_stored_15559, _G_stored_15574, _G_stored_15589, _G_stored_15604, _frontier_15472, _unvisited_alt_15499, G, H, W, bc_update, d, frontier, nS0, paths, upd, _unvisited_nnz_count_15503, _unvisited_nnz_delta_16219, __unvisited_nnz_delta_16219_local_16289, finch_size(unvisited, 0), finch_size(unvisited, 1))
                    __unvisited_nnz_delta_16219_local_16289 = glam_release!(__unvisited_nnz_delta_16219_local_16289, glam_args)
                    _unvisited_nnz_delta_16219 = glam_release!(_unvisited_nnz_delta_16219, glam_args)
                    _unvisited_use_dense_15504 = glam_release!(_unvisited_use_dense_15504, glam_args)
                    _unvisited_stored_15510 = glam_nnz(unvisited, _unvisited_nnz_count_15503, 0)
                    _unvisited_stored_15511 = glam_nnz(unvisited, _unvisited_nnz_count_15503, 1)
                    _unvisited_size_15512 = glam_size(unvisited, 0)
                    _unvisited_size_15513 = glam_size(unvisited, 1)
                    _unvisited_use_dense_15504 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _unvisited_to_sparse_15514 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__frontier_15472_alt_15547, _G_stored_15559, _G_stored_15574, _G_stored_15589, _G_stored_15604, _frontier_15472, _frontier_alt_15483, _unvisited_alt_15499, _unvisited_to_sparse_15514, _unvisited_use_dense_15504, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_ecc59ca6b37b474c8f216ca6c0bcdc4e(_unvisited_stored_15510, _unvisited_stored_15511, _unvisited_size_15512, _unvisited_size_15513, __frontier_15472_alt_15547, _G_stored_15559, _G_stored_15574, _G_stored_15589, _G_stored_15604, _frontier_15472, _frontier_alt_15483, _unvisited_alt_15499, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_use_dense_15504, _unvisited_to_sparse_15514)
                    _unvisited_size_15512 = glam_release!(_unvisited_size_15512, glam_args)
                    _unvisited_size_15513 = glam_release!(_unvisited_size_15513, glam_args)
                    _unvisited_stored_15510 = glam_release!(_unvisited_stored_15510, glam_args)
                    _unvisited_stored_15511 = glam_release!(_unvisited_stored_15511, glam_args)
                    if _unvisited_to_sparse_15514[]
                        _unvisited_to_sparse_15514 = glam_release!(_unvisited_to_sparse_15514, glam_args)
                        _unvisited_alt_15499 = glam_release!(_unvisited_alt_15499, glam_args)
                        _unvisited_alt_15499 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(unvisited, 0), finch_size(unvisited, 1), ))
                        (__frontier_15472_alt_15547, _G_stored_15559, _G_stored_15574, _G_stored_15589, _G_stored_15604, _frontier_15472, _frontier_alt_15483, _unvisited_alt_15499, _unvisited_use_dense_15504, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_2d3846244e5a42e19b495c9d6d4475fb(unvisited, __frontier_15472_alt_15547, _G_stored_15559, _G_stored_15574, _G_stored_15589, _G_stored_15604, _frontier_15472, _frontier_alt_15483, _unvisited_use_dense_15504, G, H, W, bc_update, d, frontier, nS0, paths, upd, _unvisited_alt_15499, finch_size(unvisited, 0), finch_size(unvisited, 1))
                    else
                        _unvisited_to_sparse_15514 = glam_release!(_unvisited_to_sparse_15514, glam_args)
                    end
                else
                    _unvisited_alt_15499 = glam_release!(_unvisited_alt_15499, glam_args)
                    _unvisited_alt_15499 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(unvisited, 0), finch_size(unvisited, 1), ))
                    (__frontier_15472_alt_15547, _G_stored_15559, _G_stored_15574, _G_stored_15589, _G_stored_15604, _frontier_15472, _frontier_alt_15483, _unvisited_alt_15499, _unvisited_use_dense_15504, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_3f3ae529fc6e42ad9836b10bcbc16762(unvisited, _frontier_alt_15483, __frontier_15472_alt_15547, _G_stored_15559, _G_stored_15574, _G_stored_15589, _G_stored_15604, _frontier_15472, _unvisited_use_dense_15504, G, H, W, bc_update, d, frontier, nS0, paths, upd, _unvisited_alt_15499, finch_size(unvisited, 0), finch_size(unvisited, 1))
                end
            else
                _unvisited_in_dense_15502 = glam_release!(_unvisited_in_dense_15502, glam_args)
                _unvisited_size_15515 = glam_size(unvisited, 0)
                _unvisited_size_15516 = glam_size(unvisited, 1)
                __unvisited_alt_15499_stored_15517 = glam_dimension_size(_unvisited_alt_15499, 0)
                __unvisited_alt_15499_stored_15518 = glam_dimension_size(_unvisited_alt_15499, 1)
                _unvisited_est_15519 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _unvisited_use_dense_15504 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_15472_alt_15547, _G_stored_15559, _G_stored_15574, _G_stored_15589, _G_stored_15604, _frontier_15472, _frontier_alt_15483, _unvisited_alt_15499, _unvisited_use_dense_15504, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_fb72810676b04723bf1e90f6cb8bd24c(__unvisited_alt_15499_stored_15517, __unvisited_alt_15499_stored_15518, _unvisited_size_15515, _unvisited_size_15516, __frontier_15472_alt_15547, _G_stored_15559, _G_stored_15574, _G_stored_15589, _G_stored_15604, _frontier_15472, _frontier_alt_15483, _unvisited_alt_15499, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_est_15519, _unvisited_use_dense_15504)
                __unvisited_alt_15499_stored_15517 = glam_release!(__unvisited_alt_15499_stored_15517, glam_args)
                __unvisited_alt_15499_stored_15518 = glam_release!(__unvisited_alt_15499_stored_15518, glam_args)
                _unvisited_est_15519 = glam_release!(_unvisited_est_15519, glam_args)
                _unvisited_size_15515 = glam_release!(_unvisited_size_15515, glam_args)
                _unvisited_size_15516 = glam_release!(_unvisited_size_15516, glam_args)
                if _unvisited_use_dense_15504[]
                    _unvisited_nnz_count_15503 = glam_release!(_unvisited_nnz_count_15503, glam_args)
                    unvisited = glam_release!(unvisited, glam_args)
                    unvisited = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_unvisited_alt_15499, 0), finch_size(_unvisited_alt_15499, 1), ))
                    _unvisited_nnz_count_15503 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    __unvisited_nnz_count_15503_local_16633 = Finch.Scalar{0, Int64}(0)
                    (__frontier_15472_alt_15547, _G_stored_15559, _G_stored_15574, _G_stored_15589, _G_stored_15604, _frontier_15472, _frontier_alt_15483, _unvisited_alt_15499, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_nnz_count_15503, ) = kernel_4f2558a9f2ac4cfe981f067bff155edb(_unvisited_alt_15499, _frontier_alt_15483, __frontier_15472_alt_15547, _G_stored_15559, _G_stored_15574, _G_stored_15589, _G_stored_15604, _frontier_15472, G, H, W, bc_update, d, frontier, nS0, paths, upd, unvisited, _unvisited_nnz_count_15503, __unvisited_nnz_count_15503_local_16633, finch_size(_unvisited_alt_15499, 0), finch_size(_unvisited_alt_15499, 1))
                    __unvisited_nnz_count_15503_local_16633 = glam_release!(__unvisited_nnz_count_15503_local_16633, glam_args)
                    _unvisited_use_dense_15504 = glam_release!(_unvisited_use_dense_15504, glam_args)
                    _unvisited_stored_15520 = glam_nnz(unvisited, _unvisited_nnz_count_15503, 0)
                    _unvisited_stored_15521 = glam_nnz(unvisited, _unvisited_nnz_count_15503, 1)
                    _unvisited_size_15522 = glam_size(unvisited, 0)
                    _unvisited_size_15523 = glam_size(unvisited, 1)
                    _unvisited_use_dense_15504 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _unvisited_to_sparse_15524 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__frontier_15472_alt_15547, _G_stored_15559, _G_stored_15574, _G_stored_15589, _G_stored_15604, _frontier_15472, _frontier_alt_15483, _unvisited_alt_15499, _unvisited_to_sparse_15524, _unvisited_use_dense_15504, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_ecc59ca6b37b474c8f216ca6c0bcdc4e(_unvisited_stored_15520, _unvisited_stored_15521, _unvisited_size_15522, _unvisited_size_15523, __frontier_15472_alt_15547, _G_stored_15559, _G_stored_15574, _G_stored_15589, _G_stored_15604, _frontier_15472, _frontier_alt_15483, _unvisited_alt_15499, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_use_dense_15504, _unvisited_to_sparse_15524)
                    _unvisited_size_15522 = glam_release!(_unvisited_size_15522, glam_args)
                    _unvisited_size_15523 = glam_release!(_unvisited_size_15523, glam_args)
                    _unvisited_stored_15520 = glam_release!(_unvisited_stored_15520, glam_args)
                    _unvisited_stored_15521 = glam_release!(_unvisited_stored_15521, glam_args)
                    if _unvisited_to_sparse_15524[]
                        _unvisited_to_sparse_15524 = glam_release!(_unvisited_to_sparse_15524, glam_args)
                        _unvisited_alt_15499 = glam_release!(_unvisited_alt_15499, glam_args)
                        _unvisited_alt_15499 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(unvisited, 0), finch_size(unvisited, 1), ))
                        (__frontier_15472_alt_15547, _G_stored_15559, _G_stored_15574, _G_stored_15589, _G_stored_15604, _frontier_15472, _frontier_alt_15483, _unvisited_alt_15499, _unvisited_use_dense_15504, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_2d3846244e5a42e19b495c9d6d4475fb(unvisited, __frontier_15472_alt_15547, _G_stored_15559, _G_stored_15574, _G_stored_15589, _G_stored_15604, _frontier_15472, _frontier_alt_15483, _unvisited_use_dense_15504, G, H, W, bc_update, d, frontier, nS0, paths, upd, _unvisited_alt_15499, finch_size(unvisited, 0), finch_size(unvisited, 1))
                    else
                        _unvisited_to_sparse_15524 = glam_release!(_unvisited_to_sparse_15524, glam_args)
                    end
                else
                    (__frontier_15472_alt_15547, _G_stored_15559, _G_stored_15574, _G_stored_15589, _G_stored_15604, _frontier_15472, _frontier_alt_15483, _unvisited_alt_15499, _unvisited_use_dense_15504, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_f6f98a69800c4df68ce3f351f2f134ca(_unvisited_alt_15499, _frontier_alt_15483, __frontier_15472_alt_15547, _G_stored_15559, _G_stored_15574, _G_stored_15589, _G_stored_15604, _frontier_15472, _unvisited_use_dense_15504, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, finch_size(_unvisited_alt_15499, 0), finch_size(_unvisited_alt_15499, 1))
                end
            end
            _unvisited_in_dense_15502 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__frontier_15472_alt_15547, _G_stored_15559, _G_stored_15574, _G_stored_15589, _G_stored_15604, _frontier_15472, _frontier_alt_15483, _unvisited_alt_15499, _unvisited_in_dense_15502, _unvisited_use_dense_15504, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_bd8fbcd87f0f4fadab8aaf507be85f47(_unvisited_use_dense_15504, __frontier_15472_alt_15547, _G_stored_15559, _G_stored_15574, _G_stored_15589, _G_stored_15604, _frontier_15472, _frontier_alt_15483, _unvisited_alt_15499, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_in_dense_15502)
            if _unvisited_use_dense_15504[]
                _unvisited_use_dense_15504 = glam_release!(_unvisited_use_dense_15504, glam_args)
                ___frontier_15472_alt_15547_size_15553 = glam_size(__frontier_15472_alt_15547, 0)
                ___frontier_15472_alt_15547_size_15554 = glam_size(__frontier_15472_alt_15547, 1)
                __frontier_alt_15483_size_15555 = glam_size(_frontier_alt_15483, 0)
                _unvisited_stored_15556 = glam_nnz(unvisited, _unvisited_nnz_count_15503, 0)
                __frontier_alt_15483_size_15557 = glam_size(_frontier_alt_15483, 1)
                _G_size_15558 = glam_size(G, 0)
                _unvisited_stored_15560 = glam_nnz(unvisited, _unvisited_nnz_count_15503, 1)
                __frontier_15472_est_15561 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                __frontier_15472_use_dense_15552 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_15472_alt_15547, __frontier_15472_use_dense_15552, _G_stored_15559, _G_stored_15574, _G_stored_15589, _G_stored_15604, _frontier_15472, _frontier_alt_15483, _unvisited_alt_15499, _unvisited_in_dense_15502, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_f4e2afb07f814d53934ad8b7fd10b4ee(__frontier_alt_15483_size_15555, _unvisited_stored_15556, __frontier_alt_15483_size_15557, _G_size_15558, _G_stored_15559, _unvisited_stored_15560, ___frontier_15472_alt_15547_size_15553, ___frontier_15472_alt_15547_size_15554, __frontier_15472_alt_15547, _G_stored_15574, _G_stored_15589, _G_stored_15604, _frontier_15472, _frontier_alt_15483, _unvisited_alt_15499, _unvisited_in_dense_15502, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_15472_est_15561, __frontier_15472_use_dense_15552)
                ___frontier_15472_alt_15547_size_15553 = glam_release!(___frontier_15472_alt_15547_size_15553, glam_args)
                ___frontier_15472_alt_15547_size_15554 = glam_release!(___frontier_15472_alt_15547_size_15554, glam_args)
                __frontier_15472_est_15561 = glam_release!(__frontier_15472_est_15561, glam_args)
                __frontier_alt_15483_size_15555 = glam_release!(__frontier_alt_15483_size_15555, glam_args)
                __frontier_alt_15483_size_15557 = glam_release!(__frontier_alt_15483_size_15557, glam_args)
                _G_size_15558 = glam_release!(_G_size_15558, glam_args)
                _unvisited_stored_15556 = glam_release!(_unvisited_stored_15556, glam_args)
                _unvisited_stored_15560 = glam_release!(_unvisited_stored_15560, glam_args)
                if __frontier_15472_use_dense_15552[]
                    ___frontier_15472_alt_15547_nnz_count_15551 = glam_release!(___frontier_15472_alt_15547_nnz_count_15551, glam_args)
                    __frontier_15472_alt_15547 = glam_release!(__frontier_15472_alt_15547, glam_args)
                    __frontier_15472_alt_15547 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_frontier_alt_15483, 0), finch_size(G, 1), ))
                    ___frontier_15472_alt_15547_nnz_count_15551 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    ____frontier_15472_alt_15547_nnz_count_15551_local_16990 = Finch.Scalar{0, Int64}(0)
                    (__frontier_15472_alt_15547, _G_stored_15559, _G_stored_15574, _G_stored_15589, _G_stored_15604, _frontier_15472, _frontier_alt_15483, _unvisited_alt_15499, _unvisited_in_dense_15502, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ___frontier_15472_alt_15547_nnz_count_15551, ) = kernel_3ac911aab9984bbab5a4247491b8bd02(_frontier_alt_15483, G, unvisited, _G_stored_15559, _G_stored_15574, _G_stored_15589, _G_stored_15604, _frontier_15472, _unvisited_alt_15499, _unvisited_in_dense_15502, H, W, bc_update, d, frontier, nS0, paths, upd, __frontier_15472_alt_15547, ___frontier_15472_alt_15547_nnz_count_15551, ____frontier_15472_alt_15547_nnz_count_15551_local_16990, finch_size(_frontier_alt_15483, 0), finch_size(_frontier_alt_15483, 1), finch_size(G, 1))
                    ____frontier_15472_alt_15547_nnz_count_15551_local_16990 = glam_release!(____frontier_15472_alt_15547_nnz_count_15551_local_16990, glam_args)
                    __frontier_15472_use_dense_15552 = glam_release!(__frontier_15472_use_dense_15552, glam_args)
                    ___frontier_15472_alt_15547_stored_15562 = glam_nnz(__frontier_15472_alt_15547, ___frontier_15472_alt_15547_nnz_count_15551, 0)
                    ___frontier_15472_alt_15547_stored_15563 = glam_nnz(__frontier_15472_alt_15547, ___frontier_15472_alt_15547_nnz_count_15551, 1)
                    ___frontier_15472_alt_15547_size_15564 = glam_size(__frontier_15472_alt_15547, 0)
                    ___frontier_15472_alt_15547_size_15565 = glam_size(__frontier_15472_alt_15547, 1)
                    __frontier_15472_use_dense_15552 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __frontier_15472_to_sparse_15566 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__frontier_15472_alt_15547, __frontier_15472_to_sparse_15566, __frontier_15472_use_dense_15552, _G_stored_15559, _G_stored_15574, _G_stored_15589, _G_stored_15604, _frontier_15472, _frontier_alt_15483, _unvisited_alt_15499, _unvisited_in_dense_15502, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_caa95a7ed75d42a59ad01913b9f8f3fb(___frontier_15472_alt_15547_stored_15562, ___frontier_15472_alt_15547_stored_15563, ___frontier_15472_alt_15547_size_15564, ___frontier_15472_alt_15547_size_15565, __frontier_15472_alt_15547, _G_stored_15559, _G_stored_15574, _G_stored_15589, _G_stored_15604, _frontier_15472, _frontier_alt_15483, _unvisited_alt_15499, _unvisited_in_dense_15502, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_15472_use_dense_15552, __frontier_15472_to_sparse_15566)
                    ___frontier_15472_alt_15547_size_15564 = glam_release!(___frontier_15472_alt_15547_size_15564, glam_args)
                    ___frontier_15472_alt_15547_size_15565 = glam_release!(___frontier_15472_alt_15547_size_15565, glam_args)
                    ___frontier_15472_alt_15547_stored_15562 = glam_release!(___frontier_15472_alt_15547_stored_15562, glam_args)
                    ___frontier_15472_alt_15547_stored_15563 = glam_release!(___frontier_15472_alt_15547_stored_15563, glam_args)
                    if __frontier_15472_to_sparse_15566[]
                        __frontier_15472_to_sparse_15566 = glam_release!(__frontier_15472_to_sparse_15566, glam_args)
                        _frontier_15472 = glam_release!(_frontier_15472, glam_args)
                        _frontier_15472 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_15472_alt_15547, 0), finch_size(__frontier_15472_alt_15547, 1), ))
                        (__frontier_15472_alt_15547, __frontier_15472_use_dense_15552, _G_stored_15559, _G_stored_15574, _G_stored_15589, _G_stored_15604, _frontier_15472, _frontier_alt_15483, _unvisited_alt_15499, _unvisited_in_dense_15502, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_5e6ec9447a3148f88ed978fcd729a4bd(__frontier_15472_alt_15547, __frontier_15472_use_dense_15552, _G_stored_15559, _G_stored_15574, _G_stored_15589, _G_stored_15604, _frontier_alt_15483, _unvisited_alt_15499, _unvisited_in_dense_15502, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_15472, finch_size(__frontier_15472_alt_15547, 0), finch_size(__frontier_15472_alt_15547, 1))
                    else
                        __frontier_15472_to_sparse_15566 = glam_release!(__frontier_15472_to_sparse_15566, glam_args)
                    end
                else
                    _frontier_15472 = glam_release!(_frontier_15472, glam_args)
                    _frontier_15472 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_frontier_alt_15483, 0), finch_size(G, 1), ))
                    (__frontier_15472_alt_15547, __frontier_15472_use_dense_15552, _G_stored_15559, _G_stored_15574, _G_stored_15589, _G_stored_15604, _frontier_15472, _frontier_alt_15483, _unvisited_alt_15499, _unvisited_in_dense_15502, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_353e956224cf4f9e951bd7cf4e11a82b(_frontier_alt_15483, G, unvisited, __frontier_15472_alt_15547, __frontier_15472_use_dense_15552, _G_stored_15559, _G_stored_15574, _G_stored_15589, _G_stored_15604, _unvisited_alt_15499, _unvisited_in_dense_15502, H, W, bc_update, d, frontier, nS0, paths, upd, _frontier_15472, finch_size(_frontier_alt_15483, 0), finch_size(_frontier_alt_15483, 1), finch_size(G, 1))
                end
                __frontier_15472_in_dense_15550 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_15472_alt_15547, __frontier_15472_in_dense_15550, _G_stored_15559, _G_stored_15574, _G_stored_15589, _G_stored_15604, _frontier_15472, _frontier_alt_15483, _unvisited_alt_15499, _unvisited_in_dense_15502, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_e04c7f9461cf4e35a62d4d1e3510e48e(__frontier_15472_use_dense_15552, __frontier_15472_alt_15547, _G_stored_15559, _G_stored_15574, _G_stored_15589, _G_stored_15604, _frontier_15472, _frontier_alt_15483, _unvisited_alt_15499, _unvisited_in_dense_15502, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_15472_in_dense_15550)
                __frontier_15472_use_dense_15552 = glam_release!(__frontier_15472_use_dense_15552, glam_args)
            else
                _unvisited_use_dense_15504 = glam_release!(_unvisited_use_dense_15504, glam_args)
                ___frontier_15472_alt_15547_size_15568 = glam_size(__frontier_15472_alt_15547, 0)
                ___frontier_15472_alt_15547_size_15569 = glam_size(__frontier_15472_alt_15547, 1)
                __frontier_alt_15483_size_15570 = glam_size(_frontier_alt_15483, 0)
                __unvisited_alt_15499_size_15571 = glam_size(_unvisited_alt_15499, 0)
                __frontier_alt_15483_size_15572 = glam_size(_frontier_alt_15483, 1)
                _G_size_15573 = glam_size(G, 0)
                __unvisited_alt_15499_stored_15575 = glam_dimension_size(_unvisited_alt_15499, 1)
                __frontier_15472_est_15576 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                __frontier_15472_use_dense_15567 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_15472_alt_15547, __frontier_15472_use_dense_15567, _G_stored_15559, _G_stored_15574, _G_stored_15589, _G_stored_15604, _frontier_15472, _frontier_alt_15483, _unvisited_alt_15499, _unvisited_in_dense_15502, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_7ccf2abaa9cf4d0898f6e8b05c23920f(__frontier_alt_15483_size_15570, __unvisited_alt_15499_size_15571, __frontier_alt_15483_size_15572, _G_size_15573, _G_stored_15574, __unvisited_alt_15499_stored_15575, ___frontier_15472_alt_15547_size_15568, ___frontier_15472_alt_15547_size_15569, __frontier_15472_alt_15547, _G_stored_15559, _G_stored_15589, _G_stored_15604, _frontier_15472, _frontier_alt_15483, _unvisited_alt_15499, _unvisited_in_dense_15502, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_15472_est_15576, __frontier_15472_use_dense_15567)
                ___frontier_15472_alt_15547_size_15568 = glam_release!(___frontier_15472_alt_15547_size_15568, glam_args)
                ___frontier_15472_alt_15547_size_15569 = glam_release!(___frontier_15472_alt_15547_size_15569, glam_args)
                __frontier_15472_est_15576 = glam_release!(__frontier_15472_est_15576, glam_args)
                __frontier_alt_15483_size_15570 = glam_release!(__frontier_alt_15483_size_15570, glam_args)
                __frontier_alt_15483_size_15572 = glam_release!(__frontier_alt_15483_size_15572, glam_args)
                __unvisited_alt_15499_size_15571 = glam_release!(__unvisited_alt_15499_size_15571, glam_args)
                __unvisited_alt_15499_stored_15575 = glam_release!(__unvisited_alt_15499_stored_15575, glam_args)
                _G_size_15573 = glam_release!(_G_size_15573, glam_args)
                if __frontier_15472_use_dense_15567[]
                    ___frontier_15472_alt_15547_nnz_count_15551 = glam_release!(___frontier_15472_alt_15547_nnz_count_15551, glam_args)
                    __frontier_15472_alt_15547 = glam_release!(__frontier_15472_alt_15547, glam_args)
                    __frontier_15472_alt_15547 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_frontier_alt_15483, 0), finch_size(G, 1), ))
                    ___frontier_15472_alt_15547_nnz_count_15551 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    ____frontier_15472_alt_15547_nnz_count_15551_local_17421 = Finch.Scalar{0, Int64}(0)
                    (__frontier_15472_alt_15547, _G_stored_15559, _G_stored_15574, _G_stored_15589, _G_stored_15604, _frontier_15472, _frontier_alt_15483, _unvisited_alt_15499, _unvisited_in_dense_15502, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ___frontier_15472_alt_15547_nnz_count_15551, ) = kernel_3b7a8f5fa8be49fe844c86231aa84bbb(_frontier_alt_15483, G, _unvisited_alt_15499, _G_stored_15559, _G_stored_15574, _G_stored_15589, _G_stored_15604, _frontier_15472, _unvisited_in_dense_15502, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_15472_alt_15547, ___frontier_15472_alt_15547_nnz_count_15551, ____frontier_15472_alt_15547_nnz_count_15551_local_17421, finch_size(_frontier_alt_15483, 0), finch_size(_frontier_alt_15483, 1), finch_size(G, 1))
                    ____frontier_15472_alt_15547_nnz_count_15551_local_17421 = glam_release!(____frontier_15472_alt_15547_nnz_count_15551_local_17421, glam_args)
                    __frontier_15472_use_dense_15567 = glam_release!(__frontier_15472_use_dense_15567, glam_args)
                    ___frontier_15472_alt_15547_stored_15577 = glam_nnz(__frontier_15472_alt_15547, ___frontier_15472_alt_15547_nnz_count_15551, 0)
                    ___frontier_15472_alt_15547_stored_15578 = glam_nnz(__frontier_15472_alt_15547, ___frontier_15472_alt_15547_nnz_count_15551, 1)
                    ___frontier_15472_alt_15547_size_15579 = glam_size(__frontier_15472_alt_15547, 0)
                    ___frontier_15472_alt_15547_size_15580 = glam_size(__frontier_15472_alt_15547, 1)
                    __frontier_15472_use_dense_15567 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __frontier_15472_to_sparse_15581 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__frontier_15472_alt_15547, __frontier_15472_to_sparse_15581, __frontier_15472_use_dense_15567, _G_stored_15559, _G_stored_15574, _G_stored_15589, _G_stored_15604, _frontier_15472, _frontier_alt_15483, _unvisited_alt_15499, _unvisited_in_dense_15502, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_caa95a7ed75d42a59ad01913b9f8f3fb(___frontier_15472_alt_15547_stored_15577, ___frontier_15472_alt_15547_stored_15578, ___frontier_15472_alt_15547_size_15579, ___frontier_15472_alt_15547_size_15580, __frontier_15472_alt_15547, _G_stored_15559, _G_stored_15574, _G_stored_15589, _G_stored_15604, _frontier_15472, _frontier_alt_15483, _unvisited_alt_15499, _unvisited_in_dense_15502, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_15472_use_dense_15567, __frontier_15472_to_sparse_15581)
                    ___frontier_15472_alt_15547_size_15579 = glam_release!(___frontier_15472_alt_15547_size_15579, glam_args)
                    ___frontier_15472_alt_15547_size_15580 = glam_release!(___frontier_15472_alt_15547_size_15580, glam_args)
                    ___frontier_15472_alt_15547_stored_15577 = glam_release!(___frontier_15472_alt_15547_stored_15577, glam_args)
                    ___frontier_15472_alt_15547_stored_15578 = glam_release!(___frontier_15472_alt_15547_stored_15578, glam_args)
                    if __frontier_15472_to_sparse_15581[]
                        __frontier_15472_to_sparse_15581 = glam_release!(__frontier_15472_to_sparse_15581, glam_args)
                        _frontier_15472 = glam_release!(_frontier_15472, glam_args)
                        _frontier_15472 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_15472_alt_15547, 0), finch_size(__frontier_15472_alt_15547, 1), ))
                        (__frontier_15472_alt_15547, __frontier_15472_use_dense_15567, _G_stored_15559, _G_stored_15574, _G_stored_15589, _G_stored_15604, _frontier_15472, _frontier_alt_15483, _unvisited_alt_15499, _unvisited_in_dense_15502, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_5e6ec9447a3148f88ed978fcd729a4bd(__frontier_15472_alt_15547, __frontier_15472_use_dense_15567, _G_stored_15559, _G_stored_15574, _G_stored_15589, _G_stored_15604, _frontier_alt_15483, _unvisited_alt_15499, _unvisited_in_dense_15502, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_15472, finch_size(__frontier_15472_alt_15547, 0), finch_size(__frontier_15472_alt_15547, 1))
                    else
                        __frontier_15472_to_sparse_15581 = glam_release!(__frontier_15472_to_sparse_15581, glam_args)
                    end
                else
                    _frontier_15472 = glam_release!(_frontier_15472, glam_args)
                    _frontier_15472 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_frontier_alt_15483, 0), finch_size(G, 1), ))
                    (__frontier_15472_alt_15547, __frontier_15472_use_dense_15567, _G_stored_15559, _G_stored_15574, _G_stored_15589, _G_stored_15604, _frontier_15472, _frontier_alt_15483, _unvisited_alt_15499, _unvisited_in_dense_15502, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_4133eab1db964c4798fe589cb3612466(_frontier_alt_15483, G, _unvisited_alt_15499, __frontier_15472_alt_15547, __frontier_15472_use_dense_15567, _G_stored_15559, _G_stored_15574, _G_stored_15589, _G_stored_15604, _unvisited_in_dense_15502, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_15472, finch_size(_frontier_alt_15483, 0), finch_size(_frontier_alt_15483, 1), finch_size(G, 1))
                end
                __frontier_15472_in_dense_15550 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_15472_alt_15547, __frontier_15472_in_dense_15550, _G_stored_15559, _G_stored_15574, _G_stored_15589, _G_stored_15604, _frontier_15472, _frontier_alt_15483, _unvisited_alt_15499, _unvisited_in_dense_15502, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_e04c7f9461cf4e35a62d4d1e3510e48e(__frontier_15472_use_dense_15567, __frontier_15472_alt_15547, _G_stored_15559, _G_stored_15574, _G_stored_15589, _G_stored_15604, _frontier_15472, _frontier_alt_15483, _unvisited_alt_15499, _unvisited_in_dense_15502, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_15472_in_dense_15550)
                __frontier_15472_use_dense_15567 = glam_release!(__frontier_15472_use_dense_15567, glam_args)
            end
        else
            _frontier_in_dense_15486 = glam_release!(_frontier_in_dense_15486, glam_args)
            _init_arg_15479 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            __init_arg_15479_local_16078 = Finch.Scalar{0, Int64}(0)
            (__frontier_15472_alt_15547, _G_stored_15559, _G_stored_15574, _G_stored_15589, _G_stored_15604, _frontier_15472, _frontier_alt_15483, _unvisited_alt_15499, _unvisited_in_dense_15502, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_4c3c39157d4b4000a3d3a88f2851994f(paths, frontier, d, H, __frontier_15472_alt_15547, _G_stored_15559, _G_stored_15574, _G_stored_15589, _G_stored_15604, _frontier_15472, _frontier_alt_15483, _unvisited_alt_15499, _unvisited_in_dense_15502, G, W, bc_update, nS0, unvisited, upd, _init_arg_15479, __init_arg_15479_local_16078, finch_size(paths, 0), finch_size(paths, 1))
            __init_arg_15479_local_16078 = glam_release!(__init_arg_15479_local_16078, glam_args)
            _init_arg_15479 = glam_release!(_init_arg_15479, glam_args)
            if _unvisited_in_dense_15502[]
                _unvisited_in_dense_15502 = glam_release!(_unvisited_in_dense_15502, glam_args)
                _unvisited_size_15526 = glam_size(unvisited, 0)
                _unvisited_size_15527 = glam_size(unvisited, 1)
                _unvisited_stored_15528 = glam_nnz(unvisited, _unvisited_nnz_count_15503, 0)
                _unvisited_stored_15529 = glam_nnz(unvisited, _unvisited_nnz_count_15503, 1)
                _unvisited_est_15530 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _unvisited_use_dense_15525 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_15472_alt_15547, _G_stored_15559, _G_stored_15574, _G_stored_15589, _G_stored_15604, _frontier_15472, _frontier_alt_15483, _unvisited_alt_15499, _unvisited_use_dense_15525, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_fb72810676b04723bf1e90f6cb8bd24c(_unvisited_stored_15528, _unvisited_stored_15529, _unvisited_size_15526, _unvisited_size_15527, __frontier_15472_alt_15547, _G_stored_15559, _G_stored_15574, _G_stored_15589, _G_stored_15604, _frontier_15472, _frontier_alt_15483, _unvisited_alt_15499, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_est_15530, _unvisited_use_dense_15525)
                _unvisited_est_15530 = glam_release!(_unvisited_est_15530, glam_args)
                _unvisited_size_15526 = glam_release!(_unvisited_size_15526, glam_args)
                _unvisited_size_15527 = glam_release!(_unvisited_size_15527, glam_args)
                _unvisited_stored_15528 = glam_release!(_unvisited_stored_15528, glam_args)
                _unvisited_stored_15529 = glam_release!(_unvisited_stored_15529, glam_args)
                if _unvisited_use_dense_15525[]
                    _unvisited_nnz_delta_17839 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    __unvisited_nnz_delta_17839_local_17909 = Finch.Scalar{0, Int64}(0)
                    (__frontier_15472_alt_15547, _G_stored_15559, _G_stored_15574, _G_stored_15589, _G_stored_15604, _frontier_15472, _frontier_alt_15483, _unvisited_alt_15499, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_nnz_count_15503, ) = kernel_d696148b338f4f3e93e5f4c953510f46(unvisited, frontier, __frontier_15472_alt_15547, _G_stored_15559, _G_stored_15574, _G_stored_15589, _G_stored_15604, _frontier_15472, _frontier_alt_15483, _unvisited_alt_15499, G, H, W, bc_update, d, nS0, paths, upd, _unvisited_nnz_count_15503, _unvisited_nnz_delta_17839, __unvisited_nnz_delta_17839_local_17909, finch_size(unvisited, 0), finch_size(unvisited, 1))
                    __unvisited_nnz_delta_17839_local_17909 = glam_release!(__unvisited_nnz_delta_17839_local_17909, glam_args)
                    _unvisited_nnz_delta_17839 = glam_release!(_unvisited_nnz_delta_17839, glam_args)
                    _unvisited_use_dense_15525 = glam_release!(_unvisited_use_dense_15525, glam_args)
                    _unvisited_stored_15531 = glam_nnz(unvisited, _unvisited_nnz_count_15503, 0)
                    _unvisited_stored_15532 = glam_nnz(unvisited, _unvisited_nnz_count_15503, 1)
                    _unvisited_size_15533 = glam_size(unvisited, 0)
                    _unvisited_size_15534 = glam_size(unvisited, 1)
                    _unvisited_use_dense_15525 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _unvisited_to_sparse_15535 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__frontier_15472_alt_15547, _G_stored_15559, _G_stored_15574, _G_stored_15589, _G_stored_15604, _frontier_15472, _frontier_alt_15483, _unvisited_alt_15499, _unvisited_to_sparse_15535, _unvisited_use_dense_15525, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_ecc59ca6b37b474c8f216ca6c0bcdc4e(_unvisited_stored_15531, _unvisited_stored_15532, _unvisited_size_15533, _unvisited_size_15534, __frontier_15472_alt_15547, _G_stored_15559, _G_stored_15574, _G_stored_15589, _G_stored_15604, _frontier_15472, _frontier_alt_15483, _unvisited_alt_15499, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_use_dense_15525, _unvisited_to_sparse_15535)
                    _unvisited_size_15533 = glam_release!(_unvisited_size_15533, glam_args)
                    _unvisited_size_15534 = glam_release!(_unvisited_size_15534, glam_args)
                    _unvisited_stored_15531 = glam_release!(_unvisited_stored_15531, glam_args)
                    _unvisited_stored_15532 = glam_release!(_unvisited_stored_15532, glam_args)
                    if _unvisited_to_sparse_15535[]
                        _unvisited_to_sparse_15535 = glam_release!(_unvisited_to_sparse_15535, glam_args)
                        _unvisited_alt_15499 = glam_release!(_unvisited_alt_15499, glam_args)
                        _unvisited_alt_15499 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(unvisited, 0), finch_size(unvisited, 1), ))
                        (__frontier_15472_alt_15547, _G_stored_15559, _G_stored_15574, _G_stored_15589, _G_stored_15604, _frontier_15472, _frontier_alt_15483, _unvisited_alt_15499, _unvisited_use_dense_15525, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_2d3846244e5a42e19b495c9d6d4475fb(unvisited, __frontier_15472_alt_15547, _G_stored_15559, _G_stored_15574, _G_stored_15589, _G_stored_15604, _frontier_15472, _frontier_alt_15483, _unvisited_use_dense_15525, G, H, W, bc_update, d, frontier, nS0, paths, upd, _unvisited_alt_15499, finch_size(unvisited, 0), finch_size(unvisited, 1))
                    else
                        _unvisited_to_sparse_15535 = glam_release!(_unvisited_to_sparse_15535, glam_args)
                    end
                else
                    _unvisited_alt_15499 = glam_release!(_unvisited_alt_15499, glam_args)
                    _unvisited_alt_15499 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(unvisited, 0), finch_size(unvisited, 1), ))
                    (__frontier_15472_alt_15547, _G_stored_15559, _G_stored_15574, _G_stored_15589, _G_stored_15604, _frontier_15472, _frontier_alt_15483, _unvisited_alt_15499, _unvisited_use_dense_15525, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_bad4d766e23542889da28a936b6b70c1(unvisited, frontier, __frontier_15472_alt_15547, _G_stored_15559, _G_stored_15574, _G_stored_15589, _G_stored_15604, _frontier_15472, _frontier_alt_15483, _unvisited_use_dense_15525, G, H, W, bc_update, d, nS0, paths, upd, _unvisited_alt_15499, finch_size(unvisited, 0), finch_size(unvisited, 1))
                end
            else
                _unvisited_in_dense_15502 = glam_release!(_unvisited_in_dense_15502, glam_args)
                _unvisited_size_15536 = glam_size(unvisited, 0)
                _unvisited_size_15537 = glam_size(unvisited, 1)
                __unvisited_alt_15499_stored_15538 = glam_dimension_size(_unvisited_alt_15499, 0)
                __unvisited_alt_15499_stored_15539 = glam_dimension_size(_unvisited_alt_15499, 1)
                _unvisited_est_15540 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _unvisited_use_dense_15525 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_15472_alt_15547, _G_stored_15559, _G_stored_15574, _G_stored_15589, _G_stored_15604, _frontier_15472, _frontier_alt_15483, _unvisited_alt_15499, _unvisited_use_dense_15525, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_fb72810676b04723bf1e90f6cb8bd24c(__unvisited_alt_15499_stored_15538, __unvisited_alt_15499_stored_15539, _unvisited_size_15536, _unvisited_size_15537, __frontier_15472_alt_15547, _G_stored_15559, _G_stored_15574, _G_stored_15589, _G_stored_15604, _frontier_15472, _frontier_alt_15483, _unvisited_alt_15499, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_est_15540, _unvisited_use_dense_15525)
                __unvisited_alt_15499_stored_15538 = glam_release!(__unvisited_alt_15499_stored_15538, glam_args)
                __unvisited_alt_15499_stored_15539 = glam_release!(__unvisited_alt_15499_stored_15539, glam_args)
                _unvisited_est_15540 = glam_release!(_unvisited_est_15540, glam_args)
                _unvisited_size_15536 = glam_release!(_unvisited_size_15536, glam_args)
                _unvisited_size_15537 = glam_release!(_unvisited_size_15537, glam_args)
                if _unvisited_use_dense_15525[]
                    _unvisited_nnz_count_15503 = glam_release!(_unvisited_nnz_count_15503, glam_args)
                    unvisited = glam_release!(unvisited, glam_args)
                    unvisited = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_unvisited_alt_15499, 0), finch_size(_unvisited_alt_15499, 1), ))
                    _unvisited_nnz_count_15503 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    __unvisited_nnz_count_15503_local_18253 = Finch.Scalar{0, Int64}(0)
                    (__frontier_15472_alt_15547, _G_stored_15559, _G_stored_15574, _G_stored_15589, _G_stored_15604, _frontier_15472, _frontier_alt_15483, _unvisited_alt_15499, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_nnz_count_15503, ) = kernel_4539673d96134766835bcf1650804bc8(_unvisited_alt_15499, frontier, __frontier_15472_alt_15547, _G_stored_15559, _G_stored_15574, _G_stored_15589, _G_stored_15604, _frontier_15472, _frontier_alt_15483, G, H, W, bc_update, d, nS0, paths, upd, unvisited, _unvisited_nnz_count_15503, __unvisited_nnz_count_15503_local_18253, finch_size(_unvisited_alt_15499, 0), finch_size(_unvisited_alt_15499, 1))
                    __unvisited_nnz_count_15503_local_18253 = glam_release!(__unvisited_nnz_count_15503_local_18253, glam_args)
                    _unvisited_use_dense_15525 = glam_release!(_unvisited_use_dense_15525, glam_args)
                    _unvisited_stored_15541 = glam_nnz(unvisited, _unvisited_nnz_count_15503, 0)
                    _unvisited_stored_15542 = glam_nnz(unvisited, _unvisited_nnz_count_15503, 1)
                    _unvisited_size_15543 = glam_size(unvisited, 0)
                    _unvisited_size_15544 = glam_size(unvisited, 1)
                    _unvisited_use_dense_15525 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _unvisited_to_sparse_15545 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__frontier_15472_alt_15547, _G_stored_15559, _G_stored_15574, _G_stored_15589, _G_stored_15604, _frontier_15472, _frontier_alt_15483, _unvisited_alt_15499, _unvisited_to_sparse_15545, _unvisited_use_dense_15525, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_ecc59ca6b37b474c8f216ca6c0bcdc4e(_unvisited_stored_15541, _unvisited_stored_15542, _unvisited_size_15543, _unvisited_size_15544, __frontier_15472_alt_15547, _G_stored_15559, _G_stored_15574, _G_stored_15589, _G_stored_15604, _frontier_15472, _frontier_alt_15483, _unvisited_alt_15499, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_use_dense_15525, _unvisited_to_sparse_15545)
                    _unvisited_size_15543 = glam_release!(_unvisited_size_15543, glam_args)
                    _unvisited_size_15544 = glam_release!(_unvisited_size_15544, glam_args)
                    _unvisited_stored_15541 = glam_release!(_unvisited_stored_15541, glam_args)
                    _unvisited_stored_15542 = glam_release!(_unvisited_stored_15542, glam_args)
                    if _unvisited_to_sparse_15545[]
                        _unvisited_to_sparse_15545 = glam_release!(_unvisited_to_sparse_15545, glam_args)
                        _unvisited_alt_15499 = glam_release!(_unvisited_alt_15499, glam_args)
                        _unvisited_alt_15499 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(unvisited, 0), finch_size(unvisited, 1), ))
                        (__frontier_15472_alt_15547, _G_stored_15559, _G_stored_15574, _G_stored_15589, _G_stored_15604, _frontier_15472, _frontier_alt_15483, _unvisited_alt_15499, _unvisited_use_dense_15525, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_2d3846244e5a42e19b495c9d6d4475fb(unvisited, __frontier_15472_alt_15547, _G_stored_15559, _G_stored_15574, _G_stored_15589, _G_stored_15604, _frontier_15472, _frontier_alt_15483, _unvisited_use_dense_15525, G, H, W, bc_update, d, frontier, nS0, paths, upd, _unvisited_alt_15499, finch_size(unvisited, 0), finch_size(unvisited, 1))
                    else
                        _unvisited_to_sparse_15545 = glam_release!(_unvisited_to_sparse_15545, glam_args)
                    end
                else
                    (__frontier_15472_alt_15547, _G_stored_15559, _G_stored_15574, _G_stored_15589, _G_stored_15604, _frontier_15472, _frontier_alt_15483, _unvisited_alt_15499, _unvisited_use_dense_15525, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_ec8d96a4c9e64be1880e053f7121d075(_unvisited_alt_15499, frontier, __frontier_15472_alt_15547, _G_stored_15559, _G_stored_15574, _G_stored_15589, _G_stored_15604, _frontier_15472, _frontier_alt_15483, _unvisited_use_dense_15525, G, H, W, bc_update, d, nS0, paths, unvisited, upd, finch_size(_unvisited_alt_15499, 0), finch_size(_unvisited_alt_15499, 1))
                end
            end
            _unvisited_in_dense_15502 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__frontier_15472_alt_15547, _G_stored_15559, _G_stored_15574, _G_stored_15589, _G_stored_15604, _frontier_15472, _frontier_alt_15483, _unvisited_alt_15499, _unvisited_in_dense_15502, _unvisited_use_dense_15525, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_bd8fbcd87f0f4fadab8aaf507be85f47(_unvisited_use_dense_15525, __frontier_15472_alt_15547, _G_stored_15559, _G_stored_15574, _G_stored_15589, _G_stored_15604, _frontier_15472, _frontier_alt_15483, _unvisited_alt_15499, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_in_dense_15502)
            if _unvisited_use_dense_15525[]
                _unvisited_use_dense_15525 = glam_release!(_unvisited_use_dense_15525, glam_args)
                ___frontier_15472_alt_15547_size_15583 = glam_size(__frontier_15472_alt_15547, 0)
                ___frontier_15472_alt_15547_size_15584 = glam_size(__frontier_15472_alt_15547, 1)
                _frontier_stored_15585 = glam_dimension_size(frontier, 0)
                _unvisited_stored_15586 = glam_nnz(unvisited, _unvisited_nnz_count_15503, 0)
                _frontier_stored_15587 = glam_dimension_size(frontier, 1)
                _G_size_15588 = glam_size(G, 0)
                _unvisited_stored_15590 = glam_nnz(unvisited, _unvisited_nnz_count_15503, 1)
                __frontier_15472_est_15591 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                __frontier_15472_use_dense_15582 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_15472_alt_15547, __frontier_15472_use_dense_15582, _G_stored_15559, _G_stored_15574, _G_stored_15589, _G_stored_15604, _frontier_15472, _frontier_alt_15483, _unvisited_alt_15499, _unvisited_in_dense_15502, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_867161c8224b4755ad2715ace534ffdb(_frontier_stored_15585, _unvisited_stored_15586, _frontier_stored_15587, _G_size_15588, _G_stored_15589, _unvisited_stored_15590, ___frontier_15472_alt_15547_size_15583, ___frontier_15472_alt_15547_size_15584, __frontier_15472_alt_15547, _G_stored_15559, _G_stored_15574, _G_stored_15604, _frontier_15472, _frontier_alt_15483, _unvisited_alt_15499, _unvisited_in_dense_15502, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_15472_est_15591, __frontier_15472_use_dense_15582)
                ___frontier_15472_alt_15547_size_15583 = glam_release!(___frontier_15472_alt_15547_size_15583, glam_args)
                ___frontier_15472_alt_15547_size_15584 = glam_release!(___frontier_15472_alt_15547_size_15584, glam_args)
                __frontier_15472_est_15591 = glam_release!(__frontier_15472_est_15591, glam_args)
                _G_size_15588 = glam_release!(_G_size_15588, glam_args)
                _frontier_stored_15585 = glam_release!(_frontier_stored_15585, glam_args)
                _frontier_stored_15587 = glam_release!(_frontier_stored_15587, glam_args)
                _unvisited_stored_15586 = glam_release!(_unvisited_stored_15586, glam_args)
                _unvisited_stored_15590 = glam_release!(_unvisited_stored_15590, glam_args)
                if __frontier_15472_use_dense_15582[]
                    ___frontier_15472_alt_15547_nnz_count_15551 = glam_release!(___frontier_15472_alt_15547_nnz_count_15551, glam_args)
                    __frontier_15472_alt_15547 = glam_release!(__frontier_15472_alt_15547, glam_args)
                    __frontier_15472_alt_15547 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(frontier, 0), finch_size(G, 1), ))
                    ___frontier_15472_alt_15547_nnz_count_15551 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    ____frontier_15472_alt_15547_nnz_count_15551_local_18610 = Finch.Scalar{0, Int64}(0)
                    (__frontier_15472_alt_15547, _G_stored_15559, _G_stored_15574, _G_stored_15589, _G_stored_15604, _frontier_15472, _frontier_alt_15483, _unvisited_alt_15499, _unvisited_in_dense_15502, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ___frontier_15472_alt_15547_nnz_count_15551, ) = kernel_9892a3cc4b194160970e6ac368227b5f(frontier, G, unvisited, _G_stored_15559, _G_stored_15574, _G_stored_15589, _G_stored_15604, _frontier_15472, _frontier_alt_15483, _unvisited_alt_15499, _unvisited_in_dense_15502, H, W, bc_update, d, nS0, paths, upd, __frontier_15472_alt_15547, ___frontier_15472_alt_15547_nnz_count_15551, ____frontier_15472_alt_15547_nnz_count_15551_local_18610, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(G, 1))
                    ____frontier_15472_alt_15547_nnz_count_15551_local_18610 = glam_release!(____frontier_15472_alt_15547_nnz_count_15551_local_18610, glam_args)
                    __frontier_15472_use_dense_15582 = glam_release!(__frontier_15472_use_dense_15582, glam_args)
                    ___frontier_15472_alt_15547_stored_15592 = glam_nnz(__frontier_15472_alt_15547, ___frontier_15472_alt_15547_nnz_count_15551, 0)
                    ___frontier_15472_alt_15547_stored_15593 = glam_nnz(__frontier_15472_alt_15547, ___frontier_15472_alt_15547_nnz_count_15551, 1)
                    ___frontier_15472_alt_15547_size_15594 = glam_size(__frontier_15472_alt_15547, 0)
                    ___frontier_15472_alt_15547_size_15595 = glam_size(__frontier_15472_alt_15547, 1)
                    __frontier_15472_use_dense_15582 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __frontier_15472_to_sparse_15596 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__frontier_15472_alt_15547, __frontier_15472_to_sparse_15596, __frontier_15472_use_dense_15582, _G_stored_15559, _G_stored_15574, _G_stored_15589, _G_stored_15604, _frontier_15472, _frontier_alt_15483, _unvisited_alt_15499, _unvisited_in_dense_15502, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_caa95a7ed75d42a59ad01913b9f8f3fb(___frontier_15472_alt_15547_stored_15592, ___frontier_15472_alt_15547_stored_15593, ___frontier_15472_alt_15547_size_15594, ___frontier_15472_alt_15547_size_15595, __frontier_15472_alt_15547, _G_stored_15559, _G_stored_15574, _G_stored_15589, _G_stored_15604, _frontier_15472, _frontier_alt_15483, _unvisited_alt_15499, _unvisited_in_dense_15502, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_15472_use_dense_15582, __frontier_15472_to_sparse_15596)
                    ___frontier_15472_alt_15547_size_15594 = glam_release!(___frontier_15472_alt_15547_size_15594, glam_args)
                    ___frontier_15472_alt_15547_size_15595 = glam_release!(___frontier_15472_alt_15547_size_15595, glam_args)
                    ___frontier_15472_alt_15547_stored_15592 = glam_release!(___frontier_15472_alt_15547_stored_15592, glam_args)
                    ___frontier_15472_alt_15547_stored_15593 = glam_release!(___frontier_15472_alt_15547_stored_15593, glam_args)
                    if __frontier_15472_to_sparse_15596[]
                        __frontier_15472_to_sparse_15596 = glam_release!(__frontier_15472_to_sparse_15596, glam_args)
                        _frontier_15472 = glam_release!(_frontier_15472, glam_args)
                        _frontier_15472 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_15472_alt_15547, 0), finch_size(__frontier_15472_alt_15547, 1), ))
                        (__frontier_15472_alt_15547, __frontier_15472_use_dense_15582, _G_stored_15559, _G_stored_15574, _G_stored_15589, _G_stored_15604, _frontier_15472, _frontier_alt_15483, _unvisited_alt_15499, _unvisited_in_dense_15502, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_5e6ec9447a3148f88ed978fcd729a4bd(__frontier_15472_alt_15547, __frontier_15472_use_dense_15582, _G_stored_15559, _G_stored_15574, _G_stored_15589, _G_stored_15604, _frontier_alt_15483, _unvisited_alt_15499, _unvisited_in_dense_15502, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_15472, finch_size(__frontier_15472_alt_15547, 0), finch_size(__frontier_15472_alt_15547, 1))
                    else
                        __frontier_15472_to_sparse_15596 = glam_release!(__frontier_15472_to_sparse_15596, glam_args)
                    end
                else
                    _frontier_15472 = glam_release!(_frontier_15472, glam_args)
                    _frontier_15472 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(frontier, 0), finch_size(G, 1), ))
                    (__frontier_15472_alt_15547, __frontier_15472_use_dense_15582, _G_stored_15559, _G_stored_15574, _G_stored_15589, _G_stored_15604, _frontier_15472, _frontier_alt_15483, _unvisited_alt_15499, _unvisited_in_dense_15502, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_1746f57ac224478088e25d6258641443(frontier, G, unvisited, __frontier_15472_alt_15547, __frontier_15472_use_dense_15582, _G_stored_15559, _G_stored_15574, _G_stored_15589, _G_stored_15604, _frontier_alt_15483, _unvisited_alt_15499, _unvisited_in_dense_15502, H, W, bc_update, d, nS0, paths, upd, _frontier_15472, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(G, 1))
                end
                __frontier_15472_in_dense_15550 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_15472_alt_15547, __frontier_15472_in_dense_15550, _G_stored_15559, _G_stored_15574, _G_stored_15589, _G_stored_15604, _frontier_15472, _frontier_alt_15483, _unvisited_alt_15499, _unvisited_in_dense_15502, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_e04c7f9461cf4e35a62d4d1e3510e48e(__frontier_15472_use_dense_15582, __frontier_15472_alt_15547, _G_stored_15559, _G_stored_15574, _G_stored_15589, _G_stored_15604, _frontier_15472, _frontier_alt_15483, _unvisited_alt_15499, _unvisited_in_dense_15502, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_15472_in_dense_15550)
                __frontier_15472_use_dense_15582 = glam_release!(__frontier_15472_use_dense_15582, glam_args)
            else
                _unvisited_use_dense_15525 = glam_release!(_unvisited_use_dense_15525, glam_args)
                ___frontier_15472_alt_15547_size_15598 = glam_size(__frontier_15472_alt_15547, 0)
                ___frontier_15472_alt_15547_size_15599 = glam_size(__frontier_15472_alt_15547, 1)
                _frontier_stored_15600 = glam_dimension_size(frontier, 0)
                __unvisited_alt_15499_size_15601 = glam_size(_unvisited_alt_15499, 0)
                _frontier_stored_15602 = glam_dimension_size(frontier, 1)
                _G_size_15603 = glam_size(G, 0)
                __unvisited_alt_15499_stored_15605 = glam_dimension_size(_unvisited_alt_15499, 1)
                __frontier_15472_est_15606 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                __frontier_15472_use_dense_15597 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_15472_alt_15547, __frontier_15472_use_dense_15597, _G_stored_15559, _G_stored_15574, _G_stored_15589, _G_stored_15604, _frontier_15472, _frontier_alt_15483, _unvisited_alt_15499, _unvisited_in_dense_15502, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_26bcc79c974048ad803476a385453031(_frontier_stored_15600, __unvisited_alt_15499_size_15601, _frontier_stored_15602, _G_size_15603, _G_stored_15604, __unvisited_alt_15499_stored_15605, ___frontier_15472_alt_15547_size_15598, ___frontier_15472_alt_15547_size_15599, __frontier_15472_alt_15547, _G_stored_15559, _G_stored_15574, _G_stored_15589, _frontier_15472, _frontier_alt_15483, _unvisited_alt_15499, _unvisited_in_dense_15502, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_15472_est_15606, __frontier_15472_use_dense_15597)
                ___frontier_15472_alt_15547_size_15598 = glam_release!(___frontier_15472_alt_15547_size_15598, glam_args)
                ___frontier_15472_alt_15547_size_15599 = glam_release!(___frontier_15472_alt_15547_size_15599, glam_args)
                __frontier_15472_est_15606 = glam_release!(__frontier_15472_est_15606, glam_args)
                __unvisited_alt_15499_size_15601 = glam_release!(__unvisited_alt_15499_size_15601, glam_args)
                __unvisited_alt_15499_stored_15605 = glam_release!(__unvisited_alt_15499_stored_15605, glam_args)
                _G_size_15603 = glam_release!(_G_size_15603, glam_args)
                _frontier_stored_15600 = glam_release!(_frontier_stored_15600, glam_args)
                _frontier_stored_15602 = glam_release!(_frontier_stored_15602, glam_args)
                if __frontier_15472_use_dense_15597[]
                    ___frontier_15472_alt_15547_nnz_count_15551 = glam_release!(___frontier_15472_alt_15547_nnz_count_15551, glam_args)
                    __frontier_15472_alt_15547 = glam_release!(__frontier_15472_alt_15547, glam_args)
                    __frontier_15472_alt_15547 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(frontier, 0), finch_size(G, 1), ))
                    ___frontier_15472_alt_15547_nnz_count_15551 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    ____frontier_15472_alt_15547_nnz_count_15551_local_19041 = Finch.Scalar{0, Int64}(0)
                    (__frontier_15472_alt_15547, _G_stored_15559, _G_stored_15574, _G_stored_15589, _G_stored_15604, _frontier_15472, _frontier_alt_15483, _unvisited_alt_15499, _unvisited_in_dense_15502, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ___frontier_15472_alt_15547_nnz_count_15551, ) = kernel_f9f17d76935d4a959c3964ba698946b3(frontier, G, _unvisited_alt_15499, _G_stored_15559, _G_stored_15574, _G_stored_15589, _G_stored_15604, _frontier_15472, _frontier_alt_15483, _unvisited_in_dense_15502, H, W, bc_update, d, nS0, paths, unvisited, upd, __frontier_15472_alt_15547, ___frontier_15472_alt_15547_nnz_count_15551, ____frontier_15472_alt_15547_nnz_count_15551_local_19041, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(G, 1))
                    ____frontier_15472_alt_15547_nnz_count_15551_local_19041 = glam_release!(____frontier_15472_alt_15547_nnz_count_15551_local_19041, glam_args)
                    __frontier_15472_use_dense_15597 = glam_release!(__frontier_15472_use_dense_15597, glam_args)
                    ___frontier_15472_alt_15547_stored_15607 = glam_nnz(__frontier_15472_alt_15547, ___frontier_15472_alt_15547_nnz_count_15551, 0)
                    ___frontier_15472_alt_15547_stored_15608 = glam_nnz(__frontier_15472_alt_15547, ___frontier_15472_alt_15547_nnz_count_15551, 1)
                    ___frontier_15472_alt_15547_size_15609 = glam_size(__frontier_15472_alt_15547, 0)
                    ___frontier_15472_alt_15547_size_15610 = glam_size(__frontier_15472_alt_15547, 1)
                    __frontier_15472_use_dense_15597 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __frontier_15472_to_sparse_15611 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__frontier_15472_alt_15547, __frontier_15472_to_sparse_15611, __frontier_15472_use_dense_15597, _G_stored_15559, _G_stored_15574, _G_stored_15589, _G_stored_15604, _frontier_15472, _frontier_alt_15483, _unvisited_alt_15499, _unvisited_in_dense_15502, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_caa95a7ed75d42a59ad01913b9f8f3fb(___frontier_15472_alt_15547_stored_15607, ___frontier_15472_alt_15547_stored_15608, ___frontier_15472_alt_15547_size_15609, ___frontier_15472_alt_15547_size_15610, __frontier_15472_alt_15547, _G_stored_15559, _G_stored_15574, _G_stored_15589, _G_stored_15604, _frontier_15472, _frontier_alt_15483, _unvisited_alt_15499, _unvisited_in_dense_15502, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_15472_use_dense_15597, __frontier_15472_to_sparse_15611)
                    ___frontier_15472_alt_15547_size_15609 = glam_release!(___frontier_15472_alt_15547_size_15609, glam_args)
                    ___frontier_15472_alt_15547_size_15610 = glam_release!(___frontier_15472_alt_15547_size_15610, glam_args)
                    ___frontier_15472_alt_15547_stored_15607 = glam_release!(___frontier_15472_alt_15547_stored_15607, glam_args)
                    ___frontier_15472_alt_15547_stored_15608 = glam_release!(___frontier_15472_alt_15547_stored_15608, glam_args)
                    if __frontier_15472_to_sparse_15611[]
                        __frontier_15472_to_sparse_15611 = glam_release!(__frontier_15472_to_sparse_15611, glam_args)
                        _frontier_15472 = glam_release!(_frontier_15472, glam_args)
                        _frontier_15472 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_15472_alt_15547, 0), finch_size(__frontier_15472_alt_15547, 1), ))
                        (__frontier_15472_alt_15547, __frontier_15472_use_dense_15597, _G_stored_15559, _G_stored_15574, _G_stored_15589, _G_stored_15604, _frontier_15472, _frontier_alt_15483, _unvisited_alt_15499, _unvisited_in_dense_15502, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_5e6ec9447a3148f88ed978fcd729a4bd(__frontier_15472_alt_15547, __frontier_15472_use_dense_15597, _G_stored_15559, _G_stored_15574, _G_stored_15589, _G_stored_15604, _frontier_alt_15483, _unvisited_alt_15499, _unvisited_in_dense_15502, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_15472, finch_size(__frontier_15472_alt_15547, 0), finch_size(__frontier_15472_alt_15547, 1))
                    else
                        __frontier_15472_to_sparse_15611 = glam_release!(__frontier_15472_to_sparse_15611, glam_args)
                    end
                else
                    _frontier_15472 = glam_release!(_frontier_15472, glam_args)
                    _frontier_15472 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(frontier, 0), finch_size(G, 1), ))
                    (__frontier_15472_alt_15547, __frontier_15472_use_dense_15597, _G_stored_15559, _G_stored_15574, _G_stored_15589, _G_stored_15604, _frontier_15472, _frontier_alt_15483, _unvisited_alt_15499, _unvisited_in_dense_15502, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_df6e818dc053427885fa58cf5f6f9876(frontier, G, _unvisited_alt_15499, __frontier_15472_alt_15547, __frontier_15472_use_dense_15597, _G_stored_15559, _G_stored_15574, _G_stored_15589, _G_stored_15604, _frontier_alt_15483, _unvisited_in_dense_15502, H, W, bc_update, d, nS0, paths, unvisited, upd, _frontier_15472, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(G, 1))
                end
                __frontier_15472_in_dense_15550 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_15472_alt_15547, __frontier_15472_in_dense_15550, _G_stored_15559, _G_stored_15574, _G_stored_15589, _G_stored_15604, _frontier_15472, _frontier_alt_15483, _unvisited_alt_15499, _unvisited_in_dense_15502, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_e04c7f9461cf4e35a62d4d1e3510e48e(__frontier_15472_use_dense_15597, __frontier_15472_alt_15547, _G_stored_15559, _G_stored_15574, _G_stored_15589, _G_stored_15604, _frontier_15472, _frontier_alt_15483, _unvisited_alt_15499, _unvisited_in_dense_15502, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_15472_in_dense_15550)
                __frontier_15472_use_dense_15597 = glam_release!(__frontier_15472_use_dense_15597, glam_args)
            end
        end
        __frontier_alt_15483_size_15489 = glam_size(_frontier_alt_15483, 0)
        __frontier_alt_15483_size_15490 = glam_size(_frontier_alt_15483, 1)
        if __frontier_15472_in_dense_15550[]
            __frontier_15472_stored_15491 = glam_nnz(__frontier_15472_alt_15547, ___frontier_15472_alt_15547_nnz_count_15551, 0)
            __frontier_15472_stored_15492 = glam_nnz(__frontier_15472_alt_15547, ___frontier_15472_alt_15547_nnz_count_15551, 1)
            _frontier_est_15493 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _frontier_use_dense_15488 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__frontier_15472_alt_15547, __frontier_15472_in_dense_15550, _G_stored_15559, _G_stored_15574, _G_stored_15589, _G_stored_15604, _frontier_15472, _frontier_alt_15483, _frontier_use_dense_15488, _unvisited_alt_15499, _unvisited_in_dense_15502, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_e3984e28f9724d2c989b1e532a20ab86(__frontier_15472_stored_15491, __frontier_15472_stored_15492, __frontier_alt_15483_size_15489, __frontier_alt_15483_size_15490, __frontier_15472_alt_15547, __frontier_15472_in_dense_15550, _G_stored_15559, _G_stored_15574, _G_stored_15589, _G_stored_15604, _frontier_15472, _frontier_alt_15483, _unvisited_alt_15499, _unvisited_in_dense_15502, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_est_15493, _frontier_use_dense_15488)
            __frontier_15472_stored_15491 = glam_release!(__frontier_15472_stored_15491, glam_args)
            __frontier_15472_stored_15492 = glam_release!(__frontier_15472_stored_15492, glam_args)
            __frontier_alt_15483_size_15489 = glam_release!(__frontier_alt_15483_size_15489, glam_args)
            __frontier_alt_15483_size_15490 = glam_release!(__frontier_alt_15483_size_15490, glam_args)
            _frontier_est_15493 = glam_release!(_frontier_est_15493, glam_args)
            if _frontier_use_dense_15488[]
                _frontier_alt_15483 = glam_release!(_frontier_alt_15483, glam_args)
                _frontier_alt_15483 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__frontier_15472_alt_15547, 0), finch_size(__frontier_15472_alt_15547, 1), ))
                __frontier_alt_15483_nnz_count_15487 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                ___frontier_alt_15483_nnz_count_15487_local_19536 = Finch.Scalar{0, Int64}(0)
                (__frontier_15472_alt_15547, __frontier_15472_in_dense_15550, _G_stored_15559, _G_stored_15574, _G_stored_15589, _G_stored_15604, _frontier_15472, _frontier_alt_15483, _unvisited_alt_15499, _unvisited_in_dense_15502, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_alt_15483_nnz_count_15487, ) = kernel_be1357d020da49f397b5f5e265f99f22(__frontier_15472_alt_15547, __frontier_15472_in_dense_15550, _G_stored_15559, _G_stored_15574, _G_stored_15589, _G_stored_15604, _frontier_15472, _unvisited_alt_15499, _unvisited_in_dense_15502, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_alt_15483, __frontier_alt_15483_nnz_count_15487, ___frontier_alt_15483_nnz_count_15487_local_19536, finch_size(__frontier_15472_alt_15547, 0), finch_size(__frontier_15472_alt_15547, 1))
                ___frontier_alt_15483_nnz_count_15487_local_19536 = glam_release!(___frontier_alt_15483_nnz_count_15487_local_19536, glam_args)
                _frontier_use_dense_15488 = glam_release!(_frontier_use_dense_15488, glam_args)
                __frontier_alt_15483_stored_15494 = glam_nnz(_frontier_alt_15483, __frontier_alt_15483_nnz_count_15487, 0)
                __frontier_alt_15483_stored_15495 = glam_nnz(_frontier_alt_15483, __frontier_alt_15483_nnz_count_15487, 1)
                __frontier_alt_15483_nnz_count_15487 = glam_release!(__frontier_alt_15483_nnz_count_15487, glam_args)
                __frontier_alt_15483_size_15496 = glam_size(_frontier_alt_15483, 0)
                __frontier_alt_15483_size_15497 = glam_size(_frontier_alt_15483, 1)
                _frontier_use_dense_15488 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _frontier_to_sparse_15498 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_15472_alt_15547, __frontier_15472_in_dense_15550, _G_stored_15559, _G_stored_15574, _G_stored_15589, _G_stored_15604, _frontier_15472, _frontier_alt_15483, _frontier_to_sparse_15498, _frontier_use_dense_15488, _unvisited_alt_15499, _unvisited_in_dense_15502, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_324ad479fc5c408c895bde7c57c570d8(__frontier_alt_15483_stored_15494, __frontier_alt_15483_stored_15495, __frontier_alt_15483_size_15496, __frontier_alt_15483_size_15497, __frontier_15472_alt_15547, __frontier_15472_in_dense_15550, _G_stored_15559, _G_stored_15574, _G_stored_15589, _G_stored_15604, _frontier_15472, _frontier_alt_15483, _unvisited_alt_15499, _unvisited_in_dense_15502, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_use_dense_15488, _frontier_to_sparse_15498)
                __frontier_alt_15483_size_15496 = glam_release!(__frontier_alt_15483_size_15496, glam_args)
                __frontier_alt_15483_size_15497 = glam_release!(__frontier_alt_15483_size_15497, glam_args)
                __frontier_alt_15483_stored_15494 = glam_release!(__frontier_alt_15483_stored_15494, glam_args)
                __frontier_alt_15483_stored_15495 = glam_release!(__frontier_alt_15483_stored_15495, glam_args)
                if _frontier_to_sparse_15498[]
                    _frontier_to_sparse_15498 = glam_release!(_frontier_to_sparse_15498, glam_args)
                    frontier = glam_release!(frontier, glam_args)
                    frontier = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_15472_alt_15547, 0), finch_size(__frontier_15472_alt_15547, 1), ))
                    (__frontier_15472_alt_15547, __frontier_15472_in_dense_15550, _G_stored_15559, _G_stored_15574, _G_stored_15589, _G_stored_15604, _frontier_15472, _frontier_alt_15483, _frontier_use_dense_15488, _unvisited_alt_15499, _unvisited_in_dense_15502, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_2b9c217d9163484cadecd0e6c48d672a(__frontier_15472_alt_15547, __frontier_15472_in_dense_15550, _G_stored_15559, _G_stored_15574, _G_stored_15589, _G_stored_15604, _frontier_15472, _frontier_alt_15483, _frontier_use_dense_15488, _unvisited_alt_15499, _unvisited_in_dense_15502, G, H, W, bc_update, d, nS0, paths, unvisited, upd, frontier, finch_size(__frontier_15472_alt_15547, 0), finch_size(__frontier_15472_alt_15547, 1))
                else
                    _frontier_to_sparse_15498 = glam_release!(_frontier_to_sparse_15498, glam_args)
                end
            else
                frontier = glam_release!(frontier, glam_args)
                frontier = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_15472_alt_15547, 0), finch_size(__frontier_15472_alt_15547, 1), ))
                (__frontier_15472_alt_15547, __frontier_15472_in_dense_15550, _G_stored_15559, _G_stored_15574, _G_stored_15589, _G_stored_15604, _frontier_15472, _frontier_alt_15483, _frontier_use_dense_15488, _unvisited_alt_15499, _unvisited_in_dense_15502, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_2b9c217d9163484cadecd0e6c48d672a(__frontier_15472_alt_15547, __frontier_15472_in_dense_15550, _G_stored_15559, _G_stored_15574, _G_stored_15589, _G_stored_15604, _frontier_15472, _frontier_alt_15483, _frontier_use_dense_15488, _unvisited_alt_15499, _unvisited_in_dense_15502, G, H, W, bc_update, d, nS0, paths, unvisited, upd, frontier, finch_size(__frontier_15472_alt_15547, 0), finch_size(__frontier_15472_alt_15547, 1))
            end
        else
            __frontier_15472_stored_15491 = glam_dimension_size(_frontier_15472, 0)
            __frontier_15472_stored_15492 = glam_dimension_size(_frontier_15472, 1)
            _frontier_est_15493 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _frontier_use_dense_15488 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__frontier_15472_alt_15547, __frontier_15472_in_dense_15550, _G_stored_15559, _G_stored_15574, _G_stored_15589, _G_stored_15604, _frontier_15472, _frontier_alt_15483, _frontier_use_dense_15488, _unvisited_alt_15499, _unvisited_in_dense_15502, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_e3984e28f9724d2c989b1e532a20ab86(__frontier_15472_stored_15491, __frontier_15472_stored_15492, __frontier_alt_15483_size_15489, __frontier_alt_15483_size_15490, __frontier_15472_alt_15547, __frontier_15472_in_dense_15550, _G_stored_15559, _G_stored_15574, _G_stored_15589, _G_stored_15604, _frontier_15472, _frontier_alt_15483, _unvisited_alt_15499, _unvisited_in_dense_15502, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_est_15493, _frontier_use_dense_15488)
            __frontier_15472_stored_15491 = glam_release!(__frontier_15472_stored_15491, glam_args)
            __frontier_15472_stored_15492 = glam_release!(__frontier_15472_stored_15492, glam_args)
            __frontier_alt_15483_size_15489 = glam_release!(__frontier_alt_15483_size_15489, glam_args)
            __frontier_alt_15483_size_15490 = glam_release!(__frontier_alt_15483_size_15490, glam_args)
            _frontier_est_15493 = glam_release!(_frontier_est_15493, glam_args)
            if _frontier_use_dense_15488[]
                _frontier_alt_15483 = glam_release!(_frontier_alt_15483, glam_args)
                _frontier_alt_15483 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_frontier_15472, 0), finch_size(_frontier_15472, 1), ))
                __frontier_alt_15483_nnz_count_15487 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                ___frontier_alt_15483_nnz_count_15487_local_19900 = Finch.Scalar{0, Int64}(0)
                (__frontier_15472_alt_15547, __frontier_15472_in_dense_15550, _G_stored_15559, _G_stored_15574, _G_stored_15589, _G_stored_15604, _frontier_15472, _frontier_alt_15483, _unvisited_alt_15499, _unvisited_in_dense_15502, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_alt_15483_nnz_count_15487, ) = kernel_daa6c48c5c844e469078bee414e4dde2(_frontier_15472, __frontier_15472_alt_15547, __frontier_15472_in_dense_15550, _G_stored_15559, _G_stored_15574, _G_stored_15589, _G_stored_15604, _unvisited_alt_15499, _unvisited_in_dense_15502, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_alt_15483, __frontier_alt_15483_nnz_count_15487, ___frontier_alt_15483_nnz_count_15487_local_19900, finch_size(_frontier_15472, 0), finch_size(_frontier_15472, 1))
                ___frontier_alt_15483_nnz_count_15487_local_19900 = glam_release!(___frontier_alt_15483_nnz_count_15487_local_19900, glam_args)
                _frontier_use_dense_15488 = glam_release!(_frontier_use_dense_15488, glam_args)
                __frontier_alt_15483_stored_15494 = glam_nnz(_frontier_alt_15483, __frontier_alt_15483_nnz_count_15487, 0)
                __frontier_alt_15483_stored_15495 = glam_nnz(_frontier_alt_15483, __frontier_alt_15483_nnz_count_15487, 1)
                __frontier_alt_15483_nnz_count_15487 = glam_release!(__frontier_alt_15483_nnz_count_15487, glam_args)
                __frontier_alt_15483_size_15496 = glam_size(_frontier_alt_15483, 0)
                __frontier_alt_15483_size_15497 = glam_size(_frontier_alt_15483, 1)
                _frontier_use_dense_15488 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _frontier_to_sparse_15498 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_15472_alt_15547, __frontier_15472_in_dense_15550, _G_stored_15559, _G_stored_15574, _G_stored_15589, _G_stored_15604, _frontier_15472, _frontier_alt_15483, _frontier_to_sparse_15498, _frontier_use_dense_15488, _unvisited_alt_15499, _unvisited_in_dense_15502, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_324ad479fc5c408c895bde7c57c570d8(__frontier_alt_15483_stored_15494, __frontier_alt_15483_stored_15495, __frontier_alt_15483_size_15496, __frontier_alt_15483_size_15497, __frontier_15472_alt_15547, __frontier_15472_in_dense_15550, _G_stored_15559, _G_stored_15574, _G_stored_15589, _G_stored_15604, _frontier_15472, _frontier_alt_15483, _unvisited_alt_15499, _unvisited_in_dense_15502, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_use_dense_15488, _frontier_to_sparse_15498)
                __frontier_alt_15483_size_15496 = glam_release!(__frontier_alt_15483_size_15496, glam_args)
                __frontier_alt_15483_size_15497 = glam_release!(__frontier_alt_15483_size_15497, glam_args)
                __frontier_alt_15483_stored_15494 = glam_release!(__frontier_alt_15483_stored_15494, glam_args)
                __frontier_alt_15483_stored_15495 = glam_release!(__frontier_alt_15483_stored_15495, glam_args)
                if _frontier_to_sparse_15498[]
                    _frontier_to_sparse_15498 = glam_release!(_frontier_to_sparse_15498, glam_args)
                    frontier = glam_release!(frontier, glam_args)
                    frontier = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_frontier_alt_15483, 0), finch_size(_frontier_alt_15483, 1), ))
                    (__frontier_15472_alt_15547, __frontier_15472_in_dense_15550, _G_stored_15559, _G_stored_15574, _G_stored_15589, _G_stored_15604, _frontier_15472, _frontier_alt_15483, _frontier_use_dense_15488, _unvisited_alt_15499, _unvisited_in_dense_15502, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_7b738c1d87f24f59956f5a5a4e0955e0(_frontier_alt_15483, __frontier_15472_alt_15547, __frontier_15472_in_dense_15550, _G_stored_15559, _G_stored_15574, _G_stored_15589, _G_stored_15604, _frontier_15472, _frontier_use_dense_15488, _unvisited_alt_15499, _unvisited_in_dense_15502, G, H, W, bc_update, d, nS0, paths, unvisited, upd, frontier, finch_size(_frontier_alt_15483, 0), finch_size(_frontier_alt_15483, 1))
                else
                    _frontier_to_sparse_15498 = glam_release!(_frontier_to_sparse_15498, glam_args)
                end
            else
                frontier = glam_release!(frontier, glam_args)
                frontier = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_frontier_15472, 0), finch_size(_frontier_15472, 1), ))
                (__frontier_15472_alt_15547, __frontier_15472_in_dense_15550, _G_stored_15559, _G_stored_15574, _G_stored_15589, _G_stored_15604, _frontier_15472, _frontier_alt_15483, _frontier_use_dense_15488, _unvisited_alt_15499, _unvisited_in_dense_15502, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_e8730b3184ea44998a09af5ccd7ed546(_frontier_15472, __frontier_15472_alt_15547, __frontier_15472_in_dense_15550, _G_stored_15559, _G_stored_15574, _G_stored_15589, _G_stored_15604, _frontier_alt_15483, _frontier_use_dense_15488, _unvisited_alt_15499, _unvisited_in_dense_15502, G, H, W, bc_update, d, nS0, paths, unvisited, upd, frontier, finch_size(_frontier_15472, 0), finch_size(_frontier_15472, 1))
            end
        end
        _frontier_in_dense_15486 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (__frontier_15472_alt_15547, __frontier_15472_in_dense_15550, _G_stored_15559, _G_stored_15574, _G_stored_15589, _G_stored_15604, _frontier_15472, _frontier_alt_15483, _frontier_in_dense_15486, _frontier_use_dense_15488, _unvisited_alt_15499, _unvisited_in_dense_15502, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_7548b357f6df48feaf641debe50df273(_frontier_use_dense_15488, __frontier_15472_alt_15547, __frontier_15472_in_dense_15550, _G_stored_15559, _G_stored_15574, _G_stored_15589, _G_stored_15604, _frontier_15472, _frontier_alt_15483, _unvisited_alt_15499, _unvisited_in_dense_15502, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_in_dense_15486)
        if _frontier_use_dense_15488[]
            _frontier_use_dense_15488 = glam_release!(_frontier_use_dense_15488, glam_args)
            nonempty = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            _nonempty_local_20189 = Finch.Scalar{false, Bool}(false)
            (__frontier_15472_alt_15547, __frontier_15472_in_dense_15550, _G_stored_15559, _G_stored_15574, _G_stored_15589, _G_stored_15604, _frontier_15472, _frontier_alt_15483, _frontier_in_dense_15486, _unvisited_alt_15499, _unvisited_in_dense_15502, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, ) = kernel_abc6c3a955da426b84588be77e713d25(_frontier_alt_15483, __frontier_15472_alt_15547, __frontier_15472_in_dense_15550, _G_stored_15559, _G_stored_15574, _G_stored_15589, _G_stored_15604, _frontier_15472, _frontier_in_dense_15486, _unvisited_alt_15499, _unvisited_in_dense_15502, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, nonempty, _nonempty_local_20189, finch_size(_frontier_alt_15483, 0), finch_size(_frontier_alt_15483, 1))
            _nonempty_local_20189 = glam_release!(_nonempty_local_20189, glam_args)
        else
            _frontier_use_dense_15488 = glam_release!(_frontier_use_dense_15488, glam_args)
            nonempty = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            _nonempty_local_20263 = Finch.Scalar{false, Bool}(false)
            (__frontier_15472_alt_15547, __frontier_15472_in_dense_15550, _G_stored_15559, _G_stored_15574, _G_stored_15589, _G_stored_15604, _frontier_15472, _frontier_alt_15483, _frontier_in_dense_15486, _unvisited_alt_15499, _unvisited_in_dense_15502, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, ) = kernel_cc0dda6881fe4c7bb085869862eabcfc(frontier, __frontier_15472_alt_15547, __frontier_15472_in_dense_15550, _G_stored_15559, _G_stored_15574, _G_stored_15589, _G_stored_15604, _frontier_15472, _frontier_alt_15483, _frontier_in_dense_15486, _unvisited_alt_15499, _unvisited_in_dense_15502, G, H, W, bc_update, d, nS0, paths, unvisited, upd, nonempty, _nonempty_local_20263, finch_size(frontier, 0), finch_size(frontier, 1))
            _nonempty_local_20263 = glam_release!(_nonempty_local_20263, glam_args)
        end
    end
    nonempty = glam_release!(nonempty, glam_args)
    ___frontier_15472_alt_15547_nnz_count_15551 = glam_release!(___frontier_15472_alt_15547_nnz_count_15551, glam_args)
    __frontier_15472_alt_15547 = glam_release!(__frontier_15472_alt_15547, glam_args)
    _G_stored_15559 = glam_release!(_G_stored_15559, glam_args)
    _G_stored_15574 = glam_release!(_G_stored_15574, glam_args)
    _G_stored_15589 = glam_release!(_G_stored_15589, glam_args)
    _G_stored_15604 = glam_release!(_G_stored_15604, glam_args)
    _frontier_15472 = glam_release!(_frontier_15472, glam_args)
    _frontier_alt_15483 = glam_release!(_frontier_alt_15483, glam_args)
    _unvisited_alt_15499 = glam_release!(_unvisited_alt_15499, glam_args)
    _unvisited_nnz_count_15503 = glam_release!(_unvisited_nnz_count_15503, glam_args)
    frontier = glam_release!(frontier, glam_args)
    unvisited = glam_release!(unvisited, glam_args)
    if _frontier_in_dense_15486[]
        _frontier_in_dense_15486 = glam_release!(_frontier_in_dense_15486, glam_args)
    else
        _frontier_in_dense_15486 = glam_release!(_frontier_in_dense_15486, glam_args)
    end
    _unvisited_in_alt_15546 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (__frontier_15472_in_dense_15550, _unvisited_in_alt_15546, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_7f2f62a5306a454082a16e7cb2c49c32(_unvisited_in_dense_15502, __frontier_15472_in_dense_15550, G, H, W, bc_update, d, nS0, paths, upd, _unvisited_in_alt_15546)
    _unvisited_in_dense_15502 = glam_release!(_unvisited_in_dense_15502, glam_args)
    if _unvisited_in_alt_15546[]
        _unvisited_in_alt_15546 = glam_release!(_unvisited_in_alt_15546, glam_args)
    else
        _unvisited_in_alt_15546 = glam_release!(_unvisited_in_alt_15546, glam_args)
    end
    if __frontier_15472_in_dense_15550[]
        __frontier_15472_in_dense_15550 = glam_release!(__frontier_15472_in_dense_15550, glam_args)
    else
        __frontier_15472_in_dense_15550 = glam_release!(__frontier_15472_in_dense_15550, glam_args)
    end
    _condition_15480 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (_condition_15480, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_c24f6f1af59c4165a280eda8896377af(bc_update, d, G, H, W, nS0, paths, upd, _condition_15480, finch_size(bc_update, 0), finch_size(bc_update, 1))
    _init_arg_15613 = glam_size(W, 0)
    _init_arg_15614 = glam_size(W, 1)
    _W_alt_15612 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(_init_arg_15613[]) * Int(_init_arg_15614[]))), Int(_init_arg_15614[])), Int(_init_arg_15613[])))
    _init_arg_15613 = glam_release!(_init_arg_15613, glam_args)
    _init_arg_15614 = glam_release!(_init_arg_15614, glam_args)
    __W_alt_15612_nnz_count_15616 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
    __W_alt_15612_nnz_count_15616 = glam_release!(__W_alt_15612_nnz_count_15616, glam_args)
    _W_in_dense_15615 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (_W_alt_15612, _W_in_dense_15615, _condition_15480, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_a2655471af344e96b2973fa192c6cc2c(_W_alt_15612, _condition_15480, G, H, W, bc_update, d, nS0, paths, upd, _W_in_dense_15615)
    _init_arg_15629 = glam_size(upd, 0)
    _init_arg_15630 = glam_size(upd, 1)
    _upd_alt_15628 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(_init_arg_15629[]) * Int(_init_arg_15630[]))), Int(_init_arg_15630[])), Int(_init_arg_15629[])))
    _init_arg_15629 = glam_release!(_init_arg_15629, glam_args)
    _init_arg_15630 = glam_release!(_init_arg_15630, glam_args)
    __upd_alt_15628_nnz_count_15632 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
    __upd_alt_15628_nnz_count_15632 = glam_release!(__upd_alt_15628_nnz_count_15632, glam_args)
    _upd_in_dense_15631 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (_W_alt_15612, _W_in_dense_15615, _condition_15480, _upd_alt_15628, _upd_in_dense_15631, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_f2de81c54e044555a6ebb63182e6f2eb(_W_alt_15612, _W_in_dense_15615, _condition_15480, _upd_alt_15628, G, H, W, bc_update, d, nS0, paths, upd, _upd_in_dense_15631)
    while _condition_15480[]
        _condition_15480 = glam_release!(_condition_15480, glam_args)
        _H_size_15467 = glam_size(H, 1)
        _W_in_dense_15615 = glam_release!(_W_in_dense_15615, glam_args)
        _upd_in_dense_15631 = glam_release!(_upd_in_dense_15631, glam_args)
        _H_size_15468 = glam_size(H, 2)
        _H_slice_15466 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, fill(Bool(false), 0)), Int(_H_size_15468[]), Finch.PlusOneVector(zeros(Int64, Int(_H_size_15467[]) + 1)), Finch.PlusOneVector(Int64[])), Int(_H_size_15467[])))
        _init_arg_15481 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        __init_arg_15481_local_20463 = Finch.Scalar{0, Int64}(0)
        (_H_size_15467, _H_size_15468, _H_slice_15466, _W_alt_15612, _upd_alt_15628, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_a5547f2d0ddb4dc89b560bcb0821fd61(d, _H_slice_15466, H, _H_size_15467, _H_size_15468, _W_alt_15612, _upd_alt_15628, G, W, bc_update, nS0, paths, upd, _init_arg_15481, __init_arg_15481_local_20463, finch_size(H, 1), finch_size(H, 2))
        __init_arg_15481_local_20463 = glam_release!(__init_arg_15481_local_20463, glam_args)
        _init_arg_15481 = glam_release!(_init_arg_15481, glam_args)
        __W_alt_15612_size_15618 = glam_size(_W_alt_15612, 0)
        __W_alt_15612_size_15619 = glam_size(_W_alt_15612, 1)
        __H_slice_15466_stored_15620 = glam_dimension_size(_H_slice_15466, 0)
        __H_slice_15466_stored_15621 = glam_dimension_size(_H_slice_15466, 1)
        _W_est_15622 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        _W_use_dense_15617 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (_H_size_15467, _H_size_15468, _H_slice_15466, _W_alt_15612, _W_use_dense_15617, _upd_alt_15628, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_b1ed4f238f61457fb40b6703245d39c9(__H_slice_15466_stored_15620, __H_slice_15466_stored_15621, __W_alt_15612_size_15618, __W_alt_15612_size_15619, _H_size_15467, _H_size_15468, _H_slice_15466, _W_alt_15612, _upd_alt_15628, G, H, W, bc_update, d, nS0, paths, upd, _W_est_15622, _W_use_dense_15617)
        __H_slice_15466_stored_15620 = glam_release!(__H_slice_15466_stored_15620, glam_args)
        __H_slice_15466_stored_15621 = glam_release!(__H_slice_15466_stored_15621, glam_args)
        __W_alt_15612_size_15618 = glam_release!(__W_alt_15612_size_15618, glam_args)
        __W_alt_15612_size_15619 = glam_release!(__W_alt_15612_size_15619, glam_args)
        _W_est_15622 = glam_release!(_W_est_15622, glam_args)
        if _W_use_dense_15617[]
            _W_alt_15612 = glam_release!(_W_alt_15612, glam_args)
            _W_alt_15612 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_H_slice_15466, 0), finch_size(_H_slice_15466, 1), ))
            __W_alt_15612_nnz_count_15616 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            ___W_alt_15612_nnz_count_15616_local_20572 = Finch.Scalar{0, Int64}(0)
            (_H_size_15467, _H_size_15468, _W_alt_15612, _upd_alt_15628, G, H, W, bc_update, d, nS0, paths, upd, __W_alt_15612_nnz_count_15616, ) = kernel_236447dbaa0c4918adac325311cfd793(_H_slice_15466, bc_update, paths, _H_size_15467, _H_size_15468, _upd_alt_15628, G, H, W, d, nS0, upd, _W_alt_15612, __W_alt_15612_nnz_count_15616, ___W_alt_15612_nnz_count_15616_local_20572, finch_size(_H_slice_15466, 0), finch_size(_H_slice_15466, 1))
            ___W_alt_15612_nnz_count_15616_local_20572 = glam_release!(___W_alt_15612_nnz_count_15616_local_20572, glam_args)
            _H_slice_15466 = glam_release!(_H_slice_15466, glam_args)
            _W_use_dense_15617 = glam_release!(_W_use_dense_15617, glam_args)
            __W_alt_15612_stored_15623 = glam_nnz(_W_alt_15612, __W_alt_15612_nnz_count_15616, 0)
            __W_alt_15612_stored_15624 = glam_nnz(_W_alt_15612, __W_alt_15612_nnz_count_15616, 1)
            __W_alt_15612_nnz_count_15616 = glam_release!(__W_alt_15612_nnz_count_15616, glam_args)
            __W_alt_15612_size_15625 = glam_size(_W_alt_15612, 0)
            __W_alt_15612_size_15626 = glam_size(_W_alt_15612, 1)
            _W_use_dense_15617 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            _W_to_sparse_15627 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_H_size_15467, _H_size_15468, _W_alt_15612, _W_to_sparse_15627, _W_use_dense_15617, _upd_alt_15628, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_d82e94577ad949379dccb7c662bdc1d6(__W_alt_15612_stored_15623, __W_alt_15612_stored_15624, __W_alt_15612_size_15625, __W_alt_15612_size_15626, _H_size_15467, _H_size_15468, _W_alt_15612, _upd_alt_15628, G, H, W, bc_update, d, nS0, paths, upd, _W_use_dense_15617, _W_to_sparse_15627)
            __W_alt_15612_size_15625 = glam_release!(__W_alt_15612_size_15625, glam_args)
            __W_alt_15612_size_15626 = glam_release!(__W_alt_15612_size_15626, glam_args)
            __W_alt_15612_stored_15623 = glam_release!(__W_alt_15612_stored_15623, glam_args)
            __W_alt_15612_stored_15624 = glam_release!(__W_alt_15612_stored_15624, glam_args)
            if _W_to_sparse_15627[]
                _W_to_sparse_15627 = glam_release!(_W_to_sparse_15627, glam_args)
                W = glam_release!(W, glam_args)
                W = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_W_alt_15612, 0), finch_size(_W_alt_15612, 1), ))
                (_H_size_15467, _H_size_15468, _W_alt_15612, _W_use_dense_15617, _upd_alt_15628, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_6d343298d9b84c0a9dab0e7bf0394145(_W_alt_15612, _H_size_15467, _H_size_15468, _W_use_dense_15617, _upd_alt_15628, G, H, bc_update, d, nS0, paths, upd, W, finch_size(_W_alt_15612, 0), finch_size(_W_alt_15612, 1))
            else
                _W_to_sparse_15627 = glam_release!(_W_to_sparse_15627, glam_args)
            end
        else
            W = glam_release!(W, glam_args)
            W = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_H_slice_15466, 0), finch_size(_H_slice_15466, 1), ))
            (_H_size_15467, _H_size_15468, _W_alt_15612, _W_use_dense_15617, _upd_alt_15628, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_fb0698ec9bbc4fcb9f4676ed4d8d3b07(_H_slice_15466, bc_update, paths, _H_size_15467, _H_size_15468, _W_alt_15612, _W_use_dense_15617, _upd_alt_15628, G, H, d, nS0, upd, W, finch_size(_H_slice_15466, 0), finch_size(_H_slice_15466, 1))
            _H_slice_15466 = glam_release!(_H_slice_15466, glam_args)
        end
        _W_in_dense_15615 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (_H_size_15467, _H_size_15468, _W_alt_15612, _W_in_dense_15615, _W_use_dense_15617, _upd_alt_15628, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_1898102e1eed4c89a92e932dced6a290(_W_use_dense_15617, _H_size_15467, _H_size_15468, _W_alt_15612, _upd_alt_15628, G, H, W, bc_update, d, nS0, paths, upd, _W_in_dense_15615)
        _H_slice_15469 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, fill(Bool(false), 0)), Int(_H_size_15468[]), Finch.PlusOneVector(zeros(Int64, Int(_H_size_15467[]) + 1)), Finch.PlusOneVector(Int64[])), Int(_H_size_15467[])))
        _H_size_15467 = glam_release!(_H_size_15467, glam_args)
        _H_size_15468 = glam_release!(_H_size_15468, glam_args)
        _init_arg_15482 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        __init_arg_15482_local_20816 = Finch.Scalar{0, Int64}(0)
        (_H_slice_15469, _W_alt_15612, _W_in_dense_15615, _W_use_dense_15617, _upd_alt_15628, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_ce269aedaeb74e1eb6bcb012c8ebda45(d, _H_slice_15469, H, _W_alt_15612, _W_in_dense_15615, _W_use_dense_15617, _upd_alt_15628, G, W, bc_update, nS0, paths, upd, _init_arg_15482, __init_arg_15482_local_20816, finch_size(H, 1), finch_size(H, 2))
        __init_arg_15482_local_20816 = glam_release!(__init_arg_15482_local_20816, glam_args)
        _init_arg_15482 = glam_release!(_init_arg_15482, glam_args)
        if _W_use_dense_15617[]
            _W_use_dense_15617 = glam_release!(_W_use_dense_15617, glam_args)
            __upd_alt_15628_size_15634 = glam_size(_upd_alt_15628, 0)
            __upd_alt_15628_size_15635 = glam_size(_upd_alt_15628, 1)
            __H_slice_15469_stored_15636 = glam_dimension_size(_H_slice_15469, 0)
            __H_slice_15469_stored_15637 = glam_dimension_size(_H_slice_15469, 1)
            _upd_est_15638 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _upd_use_dense_15633 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_H_slice_15469, _W_alt_15612, _W_in_dense_15615, _upd_alt_15628, _upd_use_dense_15633, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_d642ece9a27d4be0a8cae9dc65f0410e(__H_slice_15469_stored_15636, __H_slice_15469_stored_15637, __upd_alt_15628_size_15634, __upd_alt_15628_size_15635, _H_slice_15469, _W_alt_15612, _W_in_dense_15615, _upd_alt_15628, G, H, W, bc_update, d, nS0, paths, upd, _upd_est_15638, _upd_use_dense_15633)
            __H_slice_15469_stored_15636 = glam_release!(__H_slice_15469_stored_15636, glam_args)
            __H_slice_15469_stored_15637 = glam_release!(__H_slice_15469_stored_15637, glam_args)
            __upd_alt_15628_size_15634 = glam_release!(__upd_alt_15628_size_15634, glam_args)
            __upd_alt_15628_size_15635 = glam_release!(__upd_alt_15628_size_15635, glam_args)
            _upd_est_15638 = glam_release!(_upd_est_15638, glam_args)
            if _upd_use_dense_15633[]
                _upd_alt_15628 = glam_release!(_upd_alt_15628, glam_args)
                _upd_alt_15628 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_H_slice_15469, 0), finch_size(_H_slice_15469, 1), ))
                __upd_alt_15628_nnz_count_15632 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                ___upd_alt_15628_nnz_count_15632_local_20924 = Finch.Scalar{0, Int64}(0)
                (_W_alt_15612, _W_in_dense_15615, _upd_alt_15628, G, H, W, bc_update, d, nS0, paths, upd, __upd_alt_15628_nnz_count_15632, ) = kernel_4d90ad63a18a4667a14d19f785b86db5(_H_slice_15469, G, _W_alt_15612, _W_in_dense_15615, H, W, bc_update, d, nS0, paths, upd, _upd_alt_15628, __upd_alt_15628_nnz_count_15632, ___upd_alt_15628_nnz_count_15632_local_20924, finch_size(_H_slice_15469, 0), finch_size(_H_slice_15469, 1), finch_size(G, 1))
                ___upd_alt_15628_nnz_count_15632_local_20924 = glam_release!(___upd_alt_15628_nnz_count_15632_local_20924, glam_args)
                _H_slice_15469 = glam_release!(_H_slice_15469, glam_args)
                _upd_use_dense_15633 = glam_release!(_upd_use_dense_15633, glam_args)
                __upd_alt_15628_stored_15639 = glam_nnz(_upd_alt_15628, __upd_alt_15628_nnz_count_15632, 0)
                __upd_alt_15628_stored_15640 = glam_nnz(_upd_alt_15628, __upd_alt_15628_nnz_count_15632, 1)
                __upd_alt_15628_nnz_count_15632 = glam_release!(__upd_alt_15628_nnz_count_15632, glam_args)
                __upd_alt_15628_size_15641 = glam_size(_upd_alt_15628, 0)
                __upd_alt_15628_size_15642 = glam_size(_upd_alt_15628, 1)
                _upd_use_dense_15633 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _upd_to_sparse_15643 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_W_alt_15612, _W_in_dense_15615, _upd_alt_15628, _upd_to_sparse_15643, _upd_use_dense_15633, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_9a6c660204dd46338dd4698416dd44d0(__upd_alt_15628_stored_15639, __upd_alt_15628_stored_15640, __upd_alt_15628_size_15641, __upd_alt_15628_size_15642, _W_alt_15612, _W_in_dense_15615, _upd_alt_15628, G, H, W, bc_update, d, nS0, paths, upd, _upd_use_dense_15633, _upd_to_sparse_15643)
                __upd_alt_15628_size_15641 = glam_release!(__upd_alt_15628_size_15641, glam_args)
                __upd_alt_15628_size_15642 = glam_release!(__upd_alt_15628_size_15642, glam_args)
                __upd_alt_15628_stored_15639 = glam_release!(__upd_alt_15628_stored_15639, glam_args)
                __upd_alt_15628_stored_15640 = glam_release!(__upd_alt_15628_stored_15640, glam_args)
                if _upd_to_sparse_15643[]
                    _upd_to_sparse_15643 = glam_release!(_upd_to_sparse_15643, glam_args)
                    upd = glam_release!(upd, glam_args)
                    upd = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_upd_alt_15628, 0), finch_size(_upd_alt_15628, 1), ))
                    (_W_alt_15612, _W_in_dense_15615, _upd_alt_15628, _upd_use_dense_15633, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_e38817cefd44456b99b2afe2ecfe98fe(_upd_alt_15628, _W_alt_15612, _W_in_dense_15615, _upd_use_dense_15633, G, H, W, bc_update, d, nS0, paths, upd, finch_size(_upd_alt_15628, 0), finch_size(_upd_alt_15628, 1))
                else
                    _upd_to_sparse_15643 = glam_release!(_upd_to_sparse_15643, glam_args)
                end
            else
                upd = glam_release!(upd, glam_args)
                upd = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_H_slice_15469, 0), finch_size(_H_slice_15469, 1), ))
                (_W_alt_15612, _W_in_dense_15615, _upd_alt_15628, _upd_use_dense_15633, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_1688acd18915457bbc9cd6af692b8fc7(_H_slice_15469, G, _W_alt_15612, _W_in_dense_15615, _upd_alt_15628, _upd_use_dense_15633, H, W, bc_update, d, nS0, paths, upd, finch_size(_H_slice_15469, 0), finch_size(_H_slice_15469, 1), finch_size(G, 1))
                _H_slice_15469 = glam_release!(_H_slice_15469, glam_args)
            end
            _upd_in_dense_15631 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_W_alt_15612, _W_in_dense_15615, _upd_alt_15628, _upd_in_dense_15631, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_be53c7062ce5497b914efe55d2ee6886(_upd_use_dense_15633, _W_alt_15612, _W_in_dense_15615, _upd_alt_15628, G, H, W, bc_update, d, nS0, paths, upd, _upd_in_dense_15631)
            _upd_use_dense_15633 = glam_release!(_upd_use_dense_15633, glam_args)
        else
            _W_use_dense_15617 = glam_release!(_W_use_dense_15617, glam_args)
            __upd_alt_15628_size_15645 = glam_size(_upd_alt_15628, 0)
            __upd_alt_15628_size_15646 = glam_size(_upd_alt_15628, 1)
            __H_slice_15469_stored_15647 = glam_dimension_size(_H_slice_15469, 0)
            __H_slice_15469_stored_15648 = glam_dimension_size(_H_slice_15469, 1)
            _upd_est_15649 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _upd_use_dense_15644 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_H_slice_15469, _W_alt_15612, _W_in_dense_15615, _upd_alt_15628, _upd_use_dense_15644, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_d642ece9a27d4be0a8cae9dc65f0410e(__H_slice_15469_stored_15647, __H_slice_15469_stored_15648, __upd_alt_15628_size_15645, __upd_alt_15628_size_15646, _H_slice_15469, _W_alt_15612, _W_in_dense_15615, _upd_alt_15628, G, H, W, bc_update, d, nS0, paths, upd, _upd_est_15649, _upd_use_dense_15644)
            __H_slice_15469_stored_15647 = glam_release!(__H_slice_15469_stored_15647, glam_args)
            __H_slice_15469_stored_15648 = glam_release!(__H_slice_15469_stored_15648, glam_args)
            __upd_alt_15628_size_15645 = glam_release!(__upd_alt_15628_size_15645, glam_args)
            __upd_alt_15628_size_15646 = glam_release!(__upd_alt_15628_size_15646, glam_args)
            _upd_est_15649 = glam_release!(_upd_est_15649, glam_args)
            if _upd_use_dense_15644[]
                _upd_alt_15628 = glam_release!(_upd_alt_15628, glam_args)
                _upd_alt_15628 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_H_slice_15469, 0), finch_size(_H_slice_15469, 1), ))
                __upd_alt_15628_nnz_count_15632 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                ___upd_alt_15628_nnz_count_15632_local_21217 = Finch.Scalar{0, Int64}(0)
                (_W_alt_15612, _W_in_dense_15615, _upd_alt_15628, G, H, W, bc_update, d, nS0, paths, upd, __upd_alt_15628_nnz_count_15632, ) = kernel_8b02fea59ba243d4b72c7e7bb9b3d0f3(_H_slice_15469, G, W, _W_alt_15612, _W_in_dense_15615, H, bc_update, d, nS0, paths, upd, _upd_alt_15628, __upd_alt_15628_nnz_count_15632, ___upd_alt_15628_nnz_count_15632_local_21217, finch_size(_H_slice_15469, 0), finch_size(_H_slice_15469, 1), finch_size(G, 1))
                ___upd_alt_15628_nnz_count_15632_local_21217 = glam_release!(___upd_alt_15628_nnz_count_15632_local_21217, glam_args)
                _H_slice_15469 = glam_release!(_H_slice_15469, glam_args)
                _upd_use_dense_15644 = glam_release!(_upd_use_dense_15644, glam_args)
                __upd_alt_15628_stored_15650 = glam_nnz(_upd_alt_15628, __upd_alt_15628_nnz_count_15632, 0)
                __upd_alt_15628_stored_15651 = glam_nnz(_upd_alt_15628, __upd_alt_15628_nnz_count_15632, 1)
                __upd_alt_15628_nnz_count_15632 = glam_release!(__upd_alt_15628_nnz_count_15632, glam_args)
                __upd_alt_15628_size_15652 = glam_size(_upd_alt_15628, 0)
                __upd_alt_15628_size_15653 = glam_size(_upd_alt_15628, 1)
                _upd_use_dense_15644 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _upd_to_sparse_15654 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_W_alt_15612, _W_in_dense_15615, _upd_alt_15628, _upd_to_sparse_15654, _upd_use_dense_15644, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_9a6c660204dd46338dd4698416dd44d0(__upd_alt_15628_stored_15650, __upd_alt_15628_stored_15651, __upd_alt_15628_size_15652, __upd_alt_15628_size_15653, _W_alt_15612, _W_in_dense_15615, _upd_alt_15628, G, H, W, bc_update, d, nS0, paths, upd, _upd_use_dense_15644, _upd_to_sparse_15654)
                __upd_alt_15628_size_15652 = glam_release!(__upd_alt_15628_size_15652, glam_args)
                __upd_alt_15628_size_15653 = glam_release!(__upd_alt_15628_size_15653, glam_args)
                __upd_alt_15628_stored_15650 = glam_release!(__upd_alt_15628_stored_15650, glam_args)
                __upd_alt_15628_stored_15651 = glam_release!(__upd_alt_15628_stored_15651, glam_args)
                if _upd_to_sparse_15654[]
                    _upd_to_sparse_15654 = glam_release!(_upd_to_sparse_15654, glam_args)
                    upd = glam_release!(upd, glam_args)
                    upd = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_upd_alt_15628, 0), finch_size(_upd_alt_15628, 1), ))
                    (_W_alt_15612, _W_in_dense_15615, _upd_alt_15628, _upd_use_dense_15644, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_e38817cefd44456b99b2afe2ecfe98fe(_upd_alt_15628, _W_alt_15612, _W_in_dense_15615, _upd_use_dense_15644, G, H, W, bc_update, d, nS0, paths, upd, finch_size(_upd_alt_15628, 0), finch_size(_upd_alt_15628, 1))
                else
                    _upd_to_sparse_15654 = glam_release!(_upd_to_sparse_15654, glam_args)
                end
            else
                upd = glam_release!(upd, glam_args)
                upd = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_H_slice_15469, 0), finch_size(_H_slice_15469, 1), ))
                (_W_alt_15612, _W_in_dense_15615, _upd_alt_15628, _upd_use_dense_15644, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_9b2ec61f821f4e89b208bfd281638fe5(_H_slice_15469, G, W, _W_alt_15612, _W_in_dense_15615, _upd_alt_15628, _upd_use_dense_15644, H, bc_update, d, nS0, paths, upd, finch_size(_H_slice_15469, 0), finch_size(_H_slice_15469, 1), finch_size(G, 1))
                _H_slice_15469 = glam_release!(_H_slice_15469, glam_args)
            end
            _upd_in_dense_15631 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_W_alt_15612, _W_in_dense_15615, _upd_alt_15628, _upd_in_dense_15631, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_be53c7062ce5497b914efe55d2ee6886(_upd_use_dense_15644, _W_alt_15612, _W_in_dense_15615, _upd_alt_15628, G, H, W, bc_update, d, nS0, paths, upd, _upd_in_dense_15631)
            _upd_use_dense_15644 = glam_release!(_upd_use_dense_15644, glam_args)
        end
        if _upd_in_dense_15631[]
            (_W_alt_15612, _W_in_dense_15615, _upd_alt_15628, _upd_in_dense_15631, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_970e7f92deff4b8cabec2dd74a0a38e4(bc_update, _upd_alt_15628, paths, _W_alt_15612, _W_in_dense_15615, _upd_in_dense_15631, G, H, W, d, nS0, upd, finch_size(bc_update, 0), finch_size(bc_update, 1))
        else
            (_W_alt_15612, _W_in_dense_15615, _upd_alt_15628, _upd_in_dense_15631, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_03791ca024f643ef8c8d122594cb2ebf(bc_update, upd, paths, _W_alt_15612, _W_in_dense_15615, _upd_alt_15628, _upd_in_dense_15631, G, H, W, d, nS0, finch_size(bc_update, 0), finch_size(bc_update, 1))
        end
        _d_15477 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        _condition_15480 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        glam_release!(d, glam_args)
        (_W_alt_15612, _W_in_dense_15615, _condition_15480, _upd_alt_15628, _upd_in_dense_15631, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_bb7e591815a84aab87e553a6d0b2c413(d, _W_alt_15612, _W_in_dense_15615, _upd_alt_15628, _upd_in_dense_15631, G, H, W, bc_update, nS0, paths, upd, _d_15477, _condition_15480)
    end
    _condition_15480 = glam_release!(_condition_15480, glam_args)
    _W_alt_15612 = glam_release!(_W_alt_15612, glam_args)
    _upd_alt_15628 = glam_release!(_upd_alt_15628, glam_args)
    H = glam_release!(H, glam_args)
    W = glam_release!(W, glam_args)
    d = glam_release!(d, glam_args)
    paths = glam_release!(paths, glam_args)
    upd = glam_release!(upd, glam_args)
    if _W_in_dense_15615[]
        _W_in_dense_15615 = glam_release!(_W_in_dense_15615, glam_args)
    else
        _W_in_dense_15615 = glam_release!(_W_in_dense_15615, glam_args)
    end
    if _upd_in_dense_15631[]
        _upd_in_dense_15631 = glam_release!(_upd_in_dense_15631, glam_args)
    else
        _upd_in_dense_15631 = glam_release!(_upd_in_dense_15631, glam_args)
    end
    centrality = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(bc_update, 1), ))
    _centrality_15475 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(bc_update, 1), ))
    _nS0_local_21551 = Finch.Scalar{0, Int64}(0)
    glam_release!(centrality, glam_args)
    (centrality, ) = kernel_a19b5771afaf4fcc9cf7dfd62fba9f6c(bc_update, nS0, centrality, _centrality_15475, _nS0_local_21551, finch_size(bc_update, 0), finch_size(bc_update, 1))
    _nS0_local_21551 = glam_release!(_nS0_local_21551, glam_args)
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
