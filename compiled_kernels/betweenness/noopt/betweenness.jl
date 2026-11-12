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
# arguments: S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_nnz_count#18369 :: FiberTensorFType(ElementLevelFType(fv=0)), ##unvisited_nnz_count#18369_local#18570 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, #unvisited_nnz_count#18369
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
    Finch.@finch_kernel function kernel_728b7f84b7db460892b07f1cbdb467c5(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v18,v19)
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
# arguments: #frontier#18338 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#18349 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_in_dense#18352 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #frontier#18338, #frontier_alt#18349, #frontier_in_dense#18352, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_4849ba0ae1f0421a97bb27f6098c9ccd(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v13[] := false
        return v0,v1,v13,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12
    end
end)

# block kernel 2
# arguments: #frontier#18338 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#18349 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_in_dense#18352 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#18365 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_dense#18368 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #frontier#18338, #frontier_alt#18349, #frontier_in_dense#18352, #unvisited_alt#18365, #unvisited_in_dense#18368, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_8cecd848e94845428ac59a469da299ae(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v15[] := true
        return v0,v1,v2,v3,v15,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 3
# arguments: ##frontier#18338_alt#18413 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier#18338 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#18349 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_in_dense#18352 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#18365 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#18368 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#18338_in_dense#18416 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#18338_alt#18413, ##frontier#18338_in_dense#18416, #frontier#18338, #frontier_alt#18349, #frontier_in_dense#18352, #unvisited_alt#18365, #unvisited_in_dense#18368, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_f6ef360aa64f446685976a2169e53cd3(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v17[] := false
        return v0,v17,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16
    end
end)

# block kernel 4
# arguments: d :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#18338_alt#18413 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#18424 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18425 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18439 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18440 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18454 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18455 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18469 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18470 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#18338 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#18349 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_in_dense#18352 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#18365 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#18368 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##frontier#18338_alt#18413, #G_stored#18424, #G_stored#18425, #G_stored#18439, #G_stored#18440, #G_stored#18454, #G_stored#18455, #G_stored#18469, #G_stored#18470, #frontier#18338, #frontier_alt#18349, #frontier_in_dense#18352, #unvisited_alt#18365, #unvisited_in_dense#18368, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v20 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
    Finch.@finch_kernel function kernel_bc5eef152637444182d2e2e7c14d7ce4(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
        v0[] += 1
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v0,v19,v20,v21,v22,v23
    end
end)

# block kernel 5
# arguments: paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#18349 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), ##frontier#18338_alt#18413 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#18424 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18425 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18439 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18440 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18454 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18455 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18469 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18470 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#18338 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#18365 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#18368 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #init_arg#18345 :: FiberTensorFType(ElementLevelFType(fv=0)), ##init_arg#18345_local#18888 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##frontier#18338_alt#18413, #G_stored#18424, #G_stored#18425, #G_stored#18439, #G_stored#18440, #G_stored#18454, #G_stored#18455, #G_stored#18469, #G_stored#18470, #frontier#18338, #frontier_alt#18349, #unvisited_alt#18365, #unvisited_in_dense#18368, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v20 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v23 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v24 = Finch.Scalar{0, Int64}(0)
        v25 = 1
        v26 = 1
    Finch.@finch_kernel function kernel_578dfee39b34496890868f531a205adb(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26)
        v24 .= 0
        v24[] := v23[]
        for v50 = 1:v25
            for v51 = 1:v26
                v0[v51,v50] += v1[v51,v50]
            end
        end
        v24[] := (v2[] - 1)
        for v52 = 1:v25
            for v53 = 1:v26
                let v54 = v1[v53,v52]
                    if !isequal((v54 > 0.0),false)
                        v3[v53,v52,identity(v24[] + 1)] <<Finch.initwrite(false)>>= (v54 > 0.0)
                    end
                end
            end
        end
        return v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v1,v14,v15,v16,v3,v17,v18,v2,v19,v20,v0,v21,v22
    end
end)

# block kernel 6
# arguments: #unvisited_stored#18373 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#18374 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#18371 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#18372 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#18338_alt#18413 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#18424 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18425 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18439 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18440 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18454 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18455 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18469 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18470 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#18338 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#18349 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#18365 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_est#18375 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_use_dense#18370 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#18338_alt#18413, #G_stored#18424, #G_stored#18425, #G_stored#18439, #G_stored#18440, #G_stored#18454, #G_stored#18455, #G_stored#18469, #G_stored#18470, #frontier#18338, #frontier_alt#18349, #unvisited_alt#18365, #unvisited_use_dense#18370, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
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
    Finch.@finch_kernel function kernel_303e08bccf534c6c80c4252d66b87ef5(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27)
        v26[] := min((v0[] * v1[]),(v2[] * v3[]))
        v27[] := (v26[] > (0.04 * (v2[] * v3[])))
        return v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v27,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25
    end
end)

# block kernel 7
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#18349 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#18338_alt#18413 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#18424 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18425 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18439 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18440 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18454 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18455 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18469 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18470 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#18338 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#18365 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_nnz_count#18369 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_nnz_delta#19125 :: FiberTensorFType(ElementLevelFType(fv=0)), ##unvisited_nnz_delta#19125_local#19203 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##frontier#18338_alt#18413, #G_stored#18424, #G_stored#18425, #G_stored#18439, #G_stored#18440, #G_stored#18454, #G_stored#18455, #G_stored#18469, #G_stored#18470, #frontier#18338, #frontier_alt#18349, #unvisited_alt#18365, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, #unvisited_nnz_count#18369
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v22 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v23 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v24 = Finch.Scalar{0, Int64}(0)
        v25 = 1
        v26 = 1
    Finch.@finch_kernel function kernel_b09bc6dc65254c079f149619257b50a8(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26)
        v24 .= 0
        for v50 = 1:v25
            for v51 = 1:v26
                v24[] += Finch.and(v0[v51,v50],!(isequal(v1[v51,v50],0.0)))
            end
        end
        v22[] += -(v24[])
        for v52 = 1:v25
            for v53 = 1:v26
                v0[v53,v52] &= isequal(v1[v53,v52],0.0)
            end
        end
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v1,v12,v13,v14,v15,v16,v17,v18,v19,v20,v0,v21,v22
    end
end)

# block kernel 8
# arguments: #unvisited_stored#18376 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#18377 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#18378 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#18379 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#18338_alt#18413 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#18424 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18425 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18439 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18440 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18454 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18455 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18469 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18470 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#18338 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#18349 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#18365 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#18370 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_to_sparse#18380 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#18338_alt#18413, #G_stored#18424, #G_stored#18425, #G_stored#18439, #G_stored#18440, #G_stored#18454, #G_stored#18455, #G_stored#18469, #G_stored#18470, #frontier#18338, #frontier_alt#18349, #unvisited_alt#18365, #unvisited_to_sparse#18380, #unvisited_use_dense#18370, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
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
        v26 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v27 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_4498db7a544048ff9cd74f52a5249a56(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27)
        v26[] := ((v0[] * v1[]) > (0.04 * (v2[] * v3[])))
        v27 .= false
        v27[] <<Finch.initwrite(false)>>= !(v26[])
        return v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v27,v26,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25
    end
end)

# block kernel 9
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#18338_alt#18413 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#18424 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18425 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18439 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18440 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18454 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18455 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18469 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18470 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#18338 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#18349 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#18370 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#18365 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#18338_alt#18413, #G_stored#18424, #G_stored#18425, #G_stored#18439, #G_stored#18440, #G_stored#18454, #G_stored#18455, #G_stored#18469, #G_stored#18470, #frontier#18338, #frontier_alt#18349, #unvisited_alt#18365, #unvisited_use_dense#18370, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v23 = 1
        v24 = 1
    Finch.@finch_kernel function kernel_3cd67bddfbda4ce7b04d6374c69517ce(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
        v22 .= false
        for v48 = 1:v23
            for v49 = 1:v24
                let v50 = v0[v49,v48]
                    if !isequal(v50,false)
                        v22[v49,v48] <<Finch.initwrite(false)>>= v50
                    end
                end
            end
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v22,v12,v13,v14,v15,v16,v17,v18,v19,v20,v0,v21
    end
end)

# block kernel 10
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#18349 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#18338_alt#18413 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#18424 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18425 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18439 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18440 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18454 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18455 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18469 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18470 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#18338 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#18370 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#18365 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#18338_alt#18413, #G_stored#18424, #G_stored#18425, #G_stored#18439, #G_stored#18440, #G_stored#18454, #G_stored#18455, #G_stored#18469, #G_stored#18470, #frontier#18338, #frontier_alt#18349, #unvisited_alt#18365, #unvisited_use_dense#18370, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v23 = 1
        v24 = 1
    Finch.@finch_kernel function kernel_29d6823061c4459bb50b840936e6410c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
        v22 .= false
        for v48 = 1:v23
            for v49 = 1:v24
                let v50 = v1[v49,v48]
                    let v51 = v0[v49,v48]
                        if !isequal(Finch.and(v51,isequal(v50,0.0)),false)
                            v22[v49,v48] <<Finch.initwrite(false)>>= Finch.and(v51,isequal(v50,0.0))
                        end
                    end
                end
            end
        end
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v1,v22,v12,v13,v14,v15,v16,v17,v18,v19,v20,v0,v21
    end
end)

# block kernel 11
# arguments: ##unvisited_alt#18365_stored#18383 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##unvisited_alt#18365_stored#18384 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#18381 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#18382 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#18338_alt#18413 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#18424 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18425 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18439 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18440 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18454 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18455 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18469 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18470 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#18338 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#18349 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#18365 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_est#18385 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_use_dense#18370 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#18338_alt#18413, #G_stored#18424, #G_stored#18425, #G_stored#18439, #G_stored#18440, #G_stored#18454, #G_stored#18455, #G_stored#18469, #G_stored#18470, #frontier#18338, #frontier_alt#18349, #unvisited_alt#18365, #unvisited_use_dense#18370, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_303e08bccf534c6c80c4252d66b87ef5

# block kernel 12
# arguments: #unvisited_alt#18365 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#18349 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#18338_alt#18413 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#18424 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18425 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18439 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18440 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18454 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18455 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18469 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18470 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#18338 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #unvisited_nnz_count#18369 :: FiberTensorFType(ElementLevelFType(fv=0)), ##unvisited_nnz_count#18369_local#19587 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##frontier#18338_alt#18413, #G_stored#18424, #G_stored#18425, #G_stored#18439, #G_stored#18440, #G_stored#18454, #G_stored#18455, #G_stored#18469, #G_stored#18470, #frontier#18338, #frontier_alt#18349, #unvisited_alt#18365, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, #unvisited_nnz_count#18369
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v22 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v23 = Finch.Scalar{0, Int64}(0)
        v24 = 1
        v25 = 1
    Finch.@finch_kernel function kernel_17a1387665fa4a82b75e17e5a01ef260(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25)
        v21 .= false
        v23 .= 0
        for v49 = 1:v24
            for v50 = 1:v25
                let v51 = v1[v50,v49]
                    let v52 = v0[v50,v49]
                        v21[v50,v49] <<Finch.initwrite(false)>>= Finch.and(v52,isequal(v51,0.0))
                        v23[] += !isequal(Finch.and(v52,isequal(v51,0.0)),false)
                    end
                end
            end
        end
        v22 .= 0
        v22[] := v23[]
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v1,v0,v12,v13,v14,v15,v16,v17,v18,v19,v21,v20,v22
    end
end)

# block kernel 13
# arguments: #unvisited_stored#18386 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#18387 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#18388 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#18389 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#18338_alt#18413 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#18424 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18425 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18439 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18440 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18454 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18455 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18469 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18470 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#18338 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#18349 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#18365 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#18370 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_to_sparse#18390 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#18338_alt#18413, #G_stored#18424, #G_stored#18425, #G_stored#18439, #G_stored#18440, #G_stored#18454, #G_stored#18455, #G_stored#18469, #G_stored#18470, #frontier#18338, #frontier_alt#18349, #unvisited_alt#18365, #unvisited_to_sparse#18390, #unvisited_use_dense#18370, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_4498db7a544048ff9cd74f52a5249a56

# block kernel 14
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#18338_alt#18413 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#18424 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18425 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18439 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18440 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18454 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18455 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18469 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18470 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#18338 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#18349 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#18370 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#18365 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#18338_alt#18413, #G_stored#18424, #G_stored#18425, #G_stored#18439, #G_stored#18440, #G_stored#18454, #G_stored#18455, #G_stored#18469, #G_stored#18470, #frontier#18338, #frontier_alt#18349, #unvisited_alt#18365, #unvisited_use_dense#18370, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_3cd67bddfbda4ce7b04d6374c69517ce

# block kernel 15
# arguments: #unvisited_alt#18365 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#18349 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#18338_alt#18413 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#18424 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18425 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18439 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18440 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18454 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18455 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18469 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18470 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#18338 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#18370 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##frontier#18338_alt#18413, #G_stored#18424, #G_stored#18425, #G_stored#18439, #G_stored#18440, #G_stored#18454, #G_stored#18455, #G_stored#18469, #G_stored#18470, #frontier#18338, #frontier_alt#18349, #unvisited_alt#18365, #unvisited_use_dense#18370, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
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
        v23 = 1
        v24 = 1
    Finch.@finch_kernel function kernel_cd40974c557d4c669ed523d51e7db446(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
        for v48 = 1:v23
            for v49 = 1:v24
                v0[v49,v48] &= isequal(v1[v49,v48],0.0)
            end
        end
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v1,v0,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22
    end
end)

# block kernel 16
# arguments: #unvisited_use_dense#18370 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#18338_alt#18413 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#18424 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18425 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18439 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18440 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18454 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18455 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18469 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18470 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#18338 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#18349 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#18365 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_dense#18368 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#18338_alt#18413, #G_stored#18424, #G_stored#18425, #G_stored#18439, #G_stored#18440, #G_stored#18454, #G_stored#18455, #G_stored#18469, #G_stored#18470, #frontier#18338, #frontier_alt#18349, #unvisited_alt#18365, #unvisited_in_dense#18368, #unvisited_use_dense#18370, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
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
    Finch.@finch_kernel function kernel_9d1a25756475423fa923e7795334c1fb(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
        v23 .= false
        v23[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v23,v0,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22
    end
end)

# block kernel 17
# arguments: ##frontier_alt#18349_stored#18421 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#18422 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#18349_stored#18423 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18424 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18425 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#18426 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#18338_alt#18413_size#18419 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#18338_alt#18413_size#18420 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#18338_alt#18413 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#18439 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18440 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18454 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18455 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18469 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18470 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#18338 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#18349 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#18365 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#18368 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#18338_est#18427 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#18338_use_dense#18418 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#18338_alt#18413, ##frontier#18338_use_dense#18418, #G_stored#18424, #G_stored#18425, #G_stored#18439, #G_stored#18440, #G_stored#18454, #G_stored#18455, #G_stored#18469, #G_stored#18470, #frontier#18338, #frontier_alt#18349, #unvisited_alt#18365, #unvisited_in_dense#18368, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v20 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v23 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v25 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v27 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v28 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v29 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v30 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_eaccdbf45bef4e57b5b78fa7f5dd439e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30)
        v29[] := min(((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)) * max(min(v4[],v5[]),1)),(v6[] * v7[]))
        v30[] := (v29[] > (0.04 * (v6[] * v7[])))
        return v8,v30,v3,v4,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28
    end
end)

# block kernel 18
# arguments: #frontier_alt#18349 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_stored#18424 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18425 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18439 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18440 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18454 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18455 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18469 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18470 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#18338 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#18365 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#18368 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#18338_alt#18413 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ###frontier#18338_alt#18413_nnz_count#18417 :: FiberTensorFType(ElementLevelFType(fv=0)), ####frontier#18338_alt#18413_nnz_count#18417_local#19982 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##frontier#18338_alt#18413, #G_stored#18424, #G_stored#18425, #G_stored#18439, #G_stored#18440, #G_stored#18454, #G_stored#18455, #G_stored#18469, #G_stored#18470, #frontier#18338, #frontier_alt#18349, #unvisited_alt#18365, #unvisited_in_dense#18368, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ###frontier#18338_alt#18413_nnz_count#18417
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v23 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v24 = Finch.Scalar{0, Int64}(0)
        v25 = 1
        v26 = 1
        v28 = 1
    Finch.@finch_kernel function kernel_7043fb6c27714d3e909559662ea0d19a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v28)
        v22 .= 0.0
        for v50 = 1:v25
            for v51 = 1:v26
                let v52 = v0[v51,v50]
                    if !isequal(v52,0.0)
                        for v53 = 1:v28
                            v22[v53,v50] += ((v52 * v1[v53,v51]) * v2[v53,v50])
                        end
                    end
                end
            end
        end
        v24 .= 0
        for v54 = 1:v25
            for v55 = 1:v28
                v24[] += !isequal(v22[v55,v54],0.0)
            end
        end
        v23 .= 0
        v23[] := v24[]
        return v22,v3,v4,v5,v6,v7,v8,v9,v10,v11,v0,v12,v13,v1,v14,v15,v16,v17,v18,v19,v20,v2,v21,v23
    end
end)

# block kernel 19
# arguments: ###frontier#18338_alt#18413_stored#18428 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#18338_alt#18413_stored#18429 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#18338_alt#18413_size#18430 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#18338_alt#18413_size#18431 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#18338_alt#18413 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#18424 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18425 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18439 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18440 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18454 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18455 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18469 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18470 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#18338 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#18349 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#18365 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#18368 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#18338_use_dense#18418 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#18338_to_sparse#18432 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#18338_alt#18413, ##frontier#18338_to_sparse#18432, ##frontier#18338_use_dense#18418, #G_stored#18424, #G_stored#18425, #G_stored#18439, #G_stored#18440, #G_stored#18454, #G_stored#18455, #G_stored#18469, #G_stored#18470, #frontier#18338, #frontier_alt#18349, #unvisited_alt#18365, #unvisited_in_dense#18368, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v21 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v23 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v27 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v28 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_74441285443040c5874489f6ece96adf(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28)
        v27[] := ((v0[] * v1[]) > (0.04 * (v2[] * v3[])))
        v28 .= false
        v28[] <<Finch.initwrite(false)>>= !(v27[])
        return v4,v28,v27,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26
    end
end)

# block kernel 20
# arguments: ##frontier#18338_alt#18413 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#18338_use_dense#18418 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#18424 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18425 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18439 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18440 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18454 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18455 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18469 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18470 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#18349 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#18365 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#18368 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#18338 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##frontier#18338_alt#18413, ##frontier#18338_use_dense#18418, #G_stored#18424, #G_stored#18425, #G_stored#18439, #G_stored#18440, #G_stored#18454, #G_stored#18455, #G_stored#18469, #G_stored#18470, #frontier#18338, #frontier_alt#18349, #unvisited_alt#18365, #unvisited_in_dense#18368, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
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
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v24 = 1
        v25 = 1
    Finch.@finch_kernel function kernel_0032e8882b944539b78d5f9aee862743(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25)
        v23 .= 0.0
        for v49 = 1:v24
            for v50 = 1:v25
                let v51 = v0[v50,v49]
                    if !isequal(v51,0.0)
                        v23[v50,v49] <<Finch.initwrite(0.0)>>= v51
                    end
                end
            end
        end
        return v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v23,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22
    end
end)

# block kernel 21
# arguments: #frontier_alt#18349 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#18338_alt#18413 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#18338_use_dense#18418 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#18424 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18425 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18439 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18440 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18454 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18455 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18469 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18470 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_alt#18365 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#18368 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#18338 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##frontier#18338_alt#18413, ##frontier#18338_use_dense#18418, #G_stored#18424, #G_stored#18425, #G_stored#18439, #G_stored#18440, #G_stored#18454, #G_stored#18455, #G_stored#18469, #G_stored#18470, #frontier#18338, #frontier_alt#18349, #unvisited_alt#18365, #unvisited_in_dense#18368, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v20 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v24 = 1
        v25 = 1
        v27 = 1
    Finch.@finch_kernel function kernel_a0bf0c9931064587b1963bdd3948f11c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v27)
        v23 .= 0.0
        for v49 = 1:v24
            for v50 = 1:v25
                let v51 = v0[v50,v49]
                    if !isequal(v51,0.0)
                        for v52 = 1:v27
                            let v53 = v2[v52,v49]
                                let v54 = v1[v52,v50]
                                    if !isequal(((v51 * v54) * v53),0.0)
                                        v23[v52,v49] += ((v51 * v54) * v53)
                                    end
                                end
                            end
                        end
                    end
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v23,v0,v13,v14,v1,v15,v16,v17,v18,v19,v20,v21,v2,v22
    end
end)

# block kernel 22
# arguments: ##frontier#18338_use_dense#18418 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#18338_alt#18413 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#18424 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18425 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18439 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18440 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18454 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18455 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18469 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18470 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#18338 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#18349 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#18365 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#18368 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#18338_in_dense#18416 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#18338_alt#18413, ##frontier#18338_in_dense#18416, #G_stored#18424, #G_stored#18425, #G_stored#18439, #G_stored#18440, #G_stored#18454, #G_stored#18455, #G_stored#18469, #G_stored#18470, #frontier#18338, #frontier_alt#18349, #unvisited_alt#18365, #unvisited_in_dense#18368, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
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
    Finch.@finch_kernel function kernel_20825f1d6df64d2895411e86b8c7b8f1(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
        v24 .= false
        v24[] <<Finch.initwrite(false)>>= v0[]
        return v1,v24,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23
    end
end)

# block kernel 23
# arguments: ##frontier_alt#18349_stored#18436 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##unvisited_alt#18365_stored#18437 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#18349_stored#18438 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18439 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18440 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##unvisited_alt#18365_stored#18441 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#18338_alt#18413_size#18434 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#18338_alt#18413_size#18435 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#18338_alt#18413 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#18424 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18425 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18454 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18455 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18469 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18470 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#18338 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#18349 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#18365 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#18368 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#18338_est#18442 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#18338_use_dense#18433 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#18338_alt#18413, ##frontier#18338_use_dense#18433, #G_stored#18424, #G_stored#18425, #G_stored#18439, #G_stored#18440, #G_stored#18454, #G_stored#18455, #G_stored#18469, #G_stored#18470, #frontier#18338, #frontier_alt#18349, #unvisited_alt#18365, #unvisited_in_dense#18368, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v20 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v23 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v25 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v27 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v28 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v29 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v30 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_4d8cd514e06c47c1b2949f9d75f419c6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30)
        v29[] := min(((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)) * max(min(v4[],v5[]),1)),(v6[] * v7[]))
        v30[] := (v29[] > (0.04 * (v6[] * v7[])))
        return v8,v30,v9,v10,v3,v4,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28
    end
end)

# block kernel 24
# arguments: #frontier_alt#18349 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#18365 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #G_stored#18424 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18425 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18439 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18440 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18454 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18455 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18469 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18470 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#18338 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_dense#18368 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#18338_alt#18413 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ###frontier#18338_alt#18413_nnz_count#18417 :: FiberTensorFType(ElementLevelFType(fv=0)), ####frontier#18338_alt#18413_nnz_count#18417_local#20459 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##frontier#18338_alt#18413, #G_stored#18424, #G_stored#18425, #G_stored#18439, #G_stored#18440, #G_stored#18454, #G_stored#18455, #G_stored#18469, #G_stored#18470, #frontier#18338, #frontier_alt#18349, #unvisited_alt#18365, #unvisited_in_dense#18368, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ###frontier#18338_alt#18413_nnz_count#18417
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v23 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v24 = Finch.Scalar{0, Int64}(0)
        v25 = 1
        v26 = 1
        v28 = 1
    Finch.@finch_kernel function kernel_c0e55c13f5f5486ba6633ac912ae7588(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v28)
        v22 .= 0.0
        for v50 = 1:v25
            for v51 = 1:v26
                let v52 = v0[v51,v50]
                    if !isequal(v52,0.0)
                        for v53 = 1:v28
                            v22[v53,v50] += ((v52 * v1[v53,v51]) * v2[Finch.follow(v53),v50])
                        end
                    end
                end
            end
        end
        v24 .= 0
        for v54 = 1:v25
            for v55 = 1:v28
                v24[] += !isequal(v22[v55,v54],0.0)
            end
        end
        v23 .= 0
        v23[] := v24[]
        return v22,v3,v4,v5,v6,v7,v8,v9,v10,v11,v0,v2,v12,v1,v13,v14,v15,v16,v17,v18,v19,v20,v21,v23
    end
end)

# block kernel 25
# arguments: ###frontier#18338_alt#18413_stored#18443 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#18338_alt#18413_stored#18444 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#18338_alt#18413_size#18445 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#18338_alt#18413_size#18446 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#18338_alt#18413 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#18424 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18425 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18439 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18440 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18454 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18455 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18469 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18470 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#18338 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#18349 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#18365 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#18368 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#18338_use_dense#18433 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#18338_to_sparse#18447 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#18338_alt#18413, ##frontier#18338_to_sparse#18447, ##frontier#18338_use_dense#18433, #G_stored#18424, #G_stored#18425, #G_stored#18439, #G_stored#18440, #G_stored#18454, #G_stored#18455, #G_stored#18469, #G_stored#18470, #frontier#18338, #frontier_alt#18349, #unvisited_alt#18365, #unvisited_in_dense#18368, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_74441285443040c5874489f6ece96adf

# block kernel 26
# arguments: ##frontier#18338_alt#18413 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#18338_use_dense#18433 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#18424 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18425 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18439 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18440 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18454 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18455 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18469 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18470 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#18349 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#18365 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#18368 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#18338 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##frontier#18338_alt#18413, ##frontier#18338_use_dense#18433, #G_stored#18424, #G_stored#18425, #G_stored#18439, #G_stored#18440, #G_stored#18454, #G_stored#18455, #G_stored#18469, #G_stored#18470, #frontier#18338, #frontier_alt#18349, #unvisited_alt#18365, #unvisited_in_dense#18368, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_0032e8882b944539b78d5f9aee862743

# block kernel 27
# arguments: #frontier_alt#18349 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#18365 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#18338_alt#18413 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#18338_use_dense#18433 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#18424 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18425 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18439 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18440 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18454 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18455 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18469 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18470 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_in_dense#18368 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#18338 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##frontier#18338_alt#18413, ##frontier#18338_use_dense#18433, #G_stored#18424, #G_stored#18425, #G_stored#18439, #G_stored#18440, #G_stored#18454, #G_stored#18455, #G_stored#18469, #G_stored#18470, #frontier#18338, #frontier_alt#18349, #unvisited_alt#18365, #unvisited_in_dense#18368, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v24 = 1
        v25 = 1
        v27 = 1
    Finch.@finch_kernel function kernel_7d7a40a97f8a4e6f80a4026211a933b6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v27)
        v23 .= 0.0
        for v49 = 1:v24
            for v50 = 1:v25
                let v51 = v0[v50,v49]
                    if !isequal(v51,0.0)
                        for v52 = 1:v27
                            let v53 = v2[Finch.follow(v52),v49]
                                let v54 = v1[v52,v50]
                                    if !isequal(((v51 * v54) * v53),0.0)
                                        v23[v52,v49] += ((v51 * v54) * v53)
                                    end
                                end
                            end
                        end
                    end
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v23,v0,v2,v13,v1,v14,v15,v16,v17,v18,v19,v20,v21,v22
    end
end)

# block kernel 28
# arguments: ##frontier#18338_use_dense#18433 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#18338_alt#18413 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#18424 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18425 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18439 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18440 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18454 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18455 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18469 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18470 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#18338 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#18349 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#18365 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#18368 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#18338_in_dense#18416 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#18338_alt#18413, ##frontier#18338_in_dense#18416, #G_stored#18424, #G_stored#18425, #G_stored#18439, #G_stored#18440, #G_stored#18454, #G_stored#18455, #G_stored#18469, #G_stored#18470, #frontier#18338, #frontier_alt#18349, #unvisited_alt#18365, #unvisited_in_dense#18368, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_20825f1d6df64d2895411e86b8c7b8f1

# block kernel 29
# arguments: paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), ##frontier#18338_alt#18413 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#18424 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18425 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18439 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18440 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18454 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18455 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18469 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18470 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#18338 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#18349 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#18365 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#18368 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #init_arg#18345 :: FiberTensorFType(ElementLevelFType(fv=0)), ##init_arg#18345_local#18968 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##frontier#18338_alt#18413, #G_stored#18424, #G_stored#18425, #G_stored#18439, #G_stored#18440, #G_stored#18454, #G_stored#18455, #G_stored#18469, #G_stored#18470, #frontier#18338, #frontier_alt#18349, #unvisited_alt#18365, #unvisited_in_dense#18368, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v20 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v23 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v24 = Finch.Scalar{0, Int64}(0)
        v25 = 1
        v26 = 1
    Finch.@finch_kernel function kernel_9dfb509d830944db902805f58522b90c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26)
        v24 .= 0
        v24[] := v23[]
        for v50 = 1:v25
            for v51 = 1:v26
                v0[v51,v50] += v1[v51,v50]
            end
        end
        v24[] := (v2[] - 1)
        for v52 = 1:v25
            for v53 = 1:v26
                let v54 = v1[v53,v52]
                    if !isequal((v54 > 0.0),false)
                        v3[v53,v52,identity(v24[] + 1)] <<Finch.initwrite(false)>>= (v54 > 0.0)
                    end
                end
            end
        end
        return v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v3,v18,v19,v2,v1,v20,v0,v21,v22
    end
end)

# block kernel 30
# arguments: #unvisited_stored#18394 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#18395 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#18392 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#18393 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#18338_alt#18413 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#18424 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18425 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18439 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18440 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18454 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18455 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18469 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18470 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#18338 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#18349 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#18365 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_est#18396 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_use_dense#18391 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#18338_alt#18413, #G_stored#18424, #G_stored#18425, #G_stored#18439, #G_stored#18440, #G_stored#18454, #G_stored#18455, #G_stored#18469, #G_stored#18470, #frontier#18338, #frontier_alt#18349, #unvisited_alt#18365, #unvisited_use_dense#18391, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_303e08bccf534c6c80c4252d66b87ef5

# block kernel 31
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#18338_alt#18413 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#18424 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18425 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18439 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18440 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18454 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18455 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18469 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18470 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#18338 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#18349 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#18365 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_nnz_count#18369 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_nnz_delta#20925 :: FiberTensorFType(ElementLevelFType(fv=0)), ##unvisited_nnz_delta#20925_local#21003 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##frontier#18338_alt#18413, #G_stored#18424, #G_stored#18425, #G_stored#18439, #G_stored#18440, #G_stored#18454, #G_stored#18455, #G_stored#18469, #G_stored#18470, #frontier#18338, #frontier_alt#18349, #unvisited_alt#18365, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, #unvisited_nnz_count#18369
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v22 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v23 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v24 = Finch.Scalar{0, Int64}(0)
        v25 = 1
        v26 = 1
    Finch.@finch_kernel function kernel_abaef773d6f54b70b46a99e5ea05663e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26)
        v24 .= 0
        for v50 = 1:v25
            for v51 = 1:v26
                v24[] += Finch.and(v0[v51,v50],!(isequal(v1[v51,v50],0.0)))
            end
        end
        v22[] += -(v24[])
        for v52 = 1:v25
            for v53 = 1:v26
                v0[v53,v52] &= isequal(v1[v53,v52],0.0)
            end
        end
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v1,v19,v20,v0,v21,v22
    end
end)

# block kernel 32
# arguments: #unvisited_stored#18397 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#18398 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#18399 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#18400 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#18338_alt#18413 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#18424 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18425 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18439 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18440 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18454 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18455 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18469 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18470 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#18338 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#18349 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#18365 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#18391 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_to_sparse#18401 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#18338_alt#18413, #G_stored#18424, #G_stored#18425, #G_stored#18439, #G_stored#18440, #G_stored#18454, #G_stored#18455, #G_stored#18469, #G_stored#18470, #frontier#18338, #frontier_alt#18349, #unvisited_alt#18365, #unvisited_to_sparse#18401, #unvisited_use_dense#18391, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_4498db7a544048ff9cd74f52a5249a56

# block kernel 33
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#18338_alt#18413 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#18424 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18425 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18439 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18440 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18454 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18455 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18469 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18470 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#18338 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#18349 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#18391 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#18365 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#18338_alt#18413, #G_stored#18424, #G_stored#18425, #G_stored#18439, #G_stored#18440, #G_stored#18454, #G_stored#18455, #G_stored#18469, #G_stored#18470, #frontier#18338, #frontier_alt#18349, #unvisited_alt#18365, #unvisited_use_dense#18391, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_3cd67bddfbda4ce7b04d6374c69517ce

# block kernel 34
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#18338_alt#18413 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#18424 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18425 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18439 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18440 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18454 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18455 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18469 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18470 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#18338 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#18349 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#18391 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#18365 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#18338_alt#18413, #G_stored#18424, #G_stored#18425, #G_stored#18439, #G_stored#18440, #G_stored#18454, #G_stored#18455, #G_stored#18469, #G_stored#18470, #frontier#18338, #frontier_alt#18349, #unvisited_alt#18365, #unvisited_use_dense#18391, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v23 = 1
        v24 = 1
    Finch.@finch_kernel function kernel_094ba969a7cc4ab9bc0999e25d46965d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
        v22 .= false
        for v48 = 1:v23
            for v49 = 1:v24
                let v50 = v1[v49,v48]
                    let v51 = v0[v49,v48]
                        if !isequal(Finch.and(v51,isequal(v50,0.0)),false)
                            v22[v49,v48] <<Finch.initwrite(false)>>= Finch.and(v51,isequal(v50,0.0))
                        end
                    end
                end
            end
        end
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v22,v13,v14,v15,v16,v17,v18,v1,v19,v20,v0,v21
    end
end)

# block kernel 35
# arguments: ##unvisited_alt#18365_stored#18404 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##unvisited_alt#18365_stored#18405 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#18402 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#18403 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#18338_alt#18413 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#18424 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18425 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18439 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18440 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18454 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18455 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18469 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18470 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#18338 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#18349 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#18365 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_est#18406 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_use_dense#18391 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#18338_alt#18413, #G_stored#18424, #G_stored#18425, #G_stored#18439, #G_stored#18440, #G_stored#18454, #G_stored#18455, #G_stored#18469, #G_stored#18470, #frontier#18338, #frontier_alt#18349, #unvisited_alt#18365, #unvisited_use_dense#18391, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_303e08bccf534c6c80c4252d66b87ef5

# block kernel 36
# arguments: #unvisited_alt#18365 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#18338_alt#18413 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#18424 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18425 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18439 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18440 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18454 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18455 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18469 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18470 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#18338 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#18349 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #unvisited_nnz_count#18369 :: FiberTensorFType(ElementLevelFType(fv=0)), ##unvisited_nnz_count#18369_local#21387 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##frontier#18338_alt#18413, #G_stored#18424, #G_stored#18425, #G_stored#18439, #G_stored#18440, #G_stored#18454, #G_stored#18455, #G_stored#18469, #G_stored#18470, #frontier#18338, #frontier_alt#18349, #unvisited_alt#18365, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, #unvisited_nnz_count#18369
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v22 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v23 = Finch.Scalar{0, Int64}(0)
        v24 = 1
        v25 = 1
    Finch.@finch_kernel function kernel_e360decbdae64073bdd477751a1e7339(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25)
        v21 .= false
        v23 .= 0
        for v49 = 1:v24
            for v50 = 1:v25
                let v51 = v1[v50,v49]
                    let v52 = v0[v50,v49]
                        v21[v50,v49] <<Finch.initwrite(false)>>= Finch.and(v52,isequal(v51,0.0))
                        v23[] += !isequal(Finch.and(v52,isequal(v51,0.0)),false)
                    end
                end
            end
        end
        v22 .= 0
        v22[] := v23[]
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v0,v13,v14,v15,v16,v17,v1,v18,v19,v21,v20,v22
    end
end)

# block kernel 37
# arguments: #unvisited_stored#18407 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#18408 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#18409 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#18410 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#18338_alt#18413 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#18424 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18425 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18439 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18440 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18454 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18455 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18469 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18470 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#18338 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#18349 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#18365 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#18391 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_to_sparse#18411 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#18338_alt#18413, #G_stored#18424, #G_stored#18425, #G_stored#18439, #G_stored#18440, #G_stored#18454, #G_stored#18455, #G_stored#18469, #G_stored#18470, #frontier#18338, #frontier_alt#18349, #unvisited_alt#18365, #unvisited_to_sparse#18411, #unvisited_use_dense#18391, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_4498db7a544048ff9cd74f52a5249a56

# block kernel 38
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#18338_alt#18413 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#18424 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18425 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18439 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18440 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18454 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18455 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18469 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18470 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#18338 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#18349 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#18391 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#18365 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#18338_alt#18413, #G_stored#18424, #G_stored#18425, #G_stored#18439, #G_stored#18440, #G_stored#18454, #G_stored#18455, #G_stored#18469, #G_stored#18470, #frontier#18338, #frontier_alt#18349, #unvisited_alt#18365, #unvisited_use_dense#18391, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_3cd67bddfbda4ce7b04d6374c69517ce

# block kernel 39
# arguments: #unvisited_alt#18365 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#18338_alt#18413 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#18424 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18425 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18439 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18440 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18454 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18455 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18469 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18470 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#18338 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#18349 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#18391 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##frontier#18338_alt#18413, #G_stored#18424, #G_stored#18425, #G_stored#18439, #G_stored#18440, #G_stored#18454, #G_stored#18455, #G_stored#18469, #G_stored#18470, #frontier#18338, #frontier_alt#18349, #unvisited_alt#18365, #unvisited_use_dense#18391, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v23 = 1
        v24 = 1
    Finch.@finch_kernel function kernel_53e45d2079e54d86baf20be9ad04e66d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
        for v48 = 1:v23
            for v49 = 1:v24
                v0[v49,v48] &= isequal(v1[v49,v48],0.0)
            end
        end
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v0,v13,v14,v15,v16,v17,v18,v1,v19,v20,v21,v22
    end
end)

# block kernel 40
# arguments: #unvisited_use_dense#18391 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#18338_alt#18413 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#18424 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18425 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18439 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18440 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18454 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18455 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18469 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18470 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#18338 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#18349 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#18365 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_dense#18368 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#18338_alt#18413, #G_stored#18424, #G_stored#18425, #G_stored#18439, #G_stored#18440, #G_stored#18454, #G_stored#18455, #G_stored#18469, #G_stored#18470, #frontier#18338, #frontier_alt#18349, #unvisited_alt#18365, #unvisited_in_dense#18368, #unvisited_use_dense#18391, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_9d1a25756475423fa923e7795334c1fb

# block kernel 41
# arguments: #frontier_stored#18451 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#18452 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_stored#18453 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18454 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18455 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#18456 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#18338_alt#18413_size#18449 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#18338_alt#18413_size#18450 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#18338_alt#18413 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#18424 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18425 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18439 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18440 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18469 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18470 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#18338 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#18349 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#18365 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#18368 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#18338_est#18457 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#18338_use_dense#18448 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#18338_alt#18413, ##frontier#18338_use_dense#18448, #G_stored#18424, #G_stored#18425, #G_stored#18439, #G_stored#18440, #G_stored#18454, #G_stored#18455, #G_stored#18469, #G_stored#18470, #frontier#18338, #frontier_alt#18349, #unvisited_alt#18365, #unvisited_in_dense#18368, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v20 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v23 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v25 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v27 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v28 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v29 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v30 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_aa553822154b4b768401108abc069d4f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30)
        v29[] := min(((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)) * max(min(v4[],v5[]),1)),(v6[] * v7[]))
        v30[] := (v29[] > (0.04 * (v6[] * v7[])))
        return v8,v30,v9,v10,v11,v12,v3,v4,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28
    end
end)

# block kernel 42
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_stored#18424 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18425 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18439 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18440 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18454 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18455 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18469 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18470 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#18338 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#18349 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#18365 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#18368 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#18338_alt#18413 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ###frontier#18338_alt#18413_nnz_count#18417 :: FiberTensorFType(ElementLevelFType(fv=0)), ####frontier#18338_alt#18413_nnz_count#18417_local#21782 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##frontier#18338_alt#18413, #G_stored#18424, #G_stored#18425, #G_stored#18439, #G_stored#18440, #G_stored#18454, #G_stored#18455, #G_stored#18469, #G_stored#18470, #frontier#18338, #frontier_alt#18349, #unvisited_alt#18365, #unvisited_in_dense#18368, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ###frontier#18338_alt#18413_nnz_count#18417
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v23 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v24 = Finch.Scalar{0, Int64}(0)
        v25 = 1
        v26 = 1
        v28 = 1
    Finch.@finch_kernel function kernel_e55aeca77d974c2cba024b07a06fffac(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v28)
        v22 .= 0.0
        for v50 = 1:v25
            for v51 = 1:v26
                let v52 = v0[v51,v50]
                    if !isequal(v52,0.0)
                        for v53 = 1:v28
                            v22[v53,v50] += ((v52 * v1[v53,v51]) * v2[v53,v50])
                        end
                    end
                end
            end
        end
        v24 .= 0
        for v54 = 1:v25
            for v55 = 1:v28
                v24[] += !isequal(v22[v55,v54],0.0)
            end
        end
        v23 .= 0
        v23[] := v24[]
        return v22,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v1,v15,v16,v17,v18,v0,v19,v20,v2,v21,v23
    end
end)

# block kernel 43
# arguments: ###frontier#18338_alt#18413_stored#18458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#18338_alt#18413_stored#18459 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#18338_alt#18413_size#18460 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#18338_alt#18413_size#18461 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#18338_alt#18413 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#18424 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18425 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18439 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18440 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18454 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18455 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18469 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18470 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#18338 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#18349 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#18365 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#18368 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#18338_use_dense#18448 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#18338_to_sparse#18462 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#18338_alt#18413, ##frontier#18338_to_sparse#18462, ##frontier#18338_use_dense#18448, #G_stored#18424, #G_stored#18425, #G_stored#18439, #G_stored#18440, #G_stored#18454, #G_stored#18455, #G_stored#18469, #G_stored#18470, #frontier#18338, #frontier_alt#18349, #unvisited_alt#18365, #unvisited_in_dense#18368, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_74441285443040c5874489f6ece96adf

# block kernel 44
# arguments: ##frontier#18338_alt#18413 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#18338_use_dense#18448 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#18424 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18425 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18439 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18440 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18454 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18455 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18469 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18470 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#18349 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#18365 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#18368 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#18338 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##frontier#18338_alt#18413, ##frontier#18338_use_dense#18448, #G_stored#18424, #G_stored#18425, #G_stored#18439, #G_stored#18440, #G_stored#18454, #G_stored#18455, #G_stored#18469, #G_stored#18470, #frontier#18338, #frontier_alt#18349, #unvisited_alt#18365, #unvisited_in_dense#18368, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_0032e8882b944539b78d5f9aee862743

# block kernel 45
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#18338_alt#18413 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#18338_use_dense#18448 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#18424 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18425 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18439 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18440 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18454 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18455 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18469 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18470 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#18349 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#18365 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#18368 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#18338 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##frontier#18338_alt#18413, ##frontier#18338_use_dense#18448, #G_stored#18424, #G_stored#18425, #G_stored#18439, #G_stored#18440, #G_stored#18454, #G_stored#18455, #G_stored#18469, #G_stored#18470, #frontier#18338, #frontier_alt#18349, #unvisited_alt#18365, #unvisited_in_dense#18368, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v24 = 1
        v25 = 1
        v27 = 1
    Finch.@finch_kernel function kernel_4504c9955ce44b8d8513dd6309847061(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v27)
        v23 .= 0.0
        for v49 = 1:v24
            for v50 = 1:v25
                let v51 = v0[v50,v49]
                    if !isequal(v51,0.0)
                        for v52 = 1:v27
                            let v53 = v2[v52,v49]
                                let v54 = v1[v52,v50]
                                    if !isequal(((v51 * v54) * v53),0.0)
                                        v23[v52,v49] += ((v51 * v54) * v53)
                                    end
                                end
                            end
                        end
                    end
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v23,v13,v14,v15,v1,v16,v17,v18,v19,v0,v20,v21,v2,v22
    end
end)

# block kernel 46
# arguments: ##frontier#18338_use_dense#18448 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#18338_alt#18413 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#18424 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18425 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18439 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18440 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18454 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18455 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18469 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18470 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#18338 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#18349 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#18365 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#18368 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#18338_in_dense#18416 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#18338_alt#18413, ##frontier#18338_in_dense#18416, #G_stored#18424, #G_stored#18425, #G_stored#18439, #G_stored#18440, #G_stored#18454, #G_stored#18455, #G_stored#18469, #G_stored#18470, #frontier#18338, #frontier_alt#18349, #unvisited_alt#18365, #unvisited_in_dense#18368, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_20825f1d6df64d2895411e86b8c7b8f1

# block kernel 47
# arguments: #frontier_stored#18466 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##unvisited_alt#18365_stored#18467 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_stored#18468 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18469 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18470 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##unvisited_alt#18365_stored#18471 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#18338_alt#18413_size#18464 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#18338_alt#18413_size#18465 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#18338_alt#18413 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#18424 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18425 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18439 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18440 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18454 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18455 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#18338 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#18349 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#18365 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#18368 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#18338_est#18472 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#18338_use_dense#18463 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#18338_alt#18413, ##frontier#18338_use_dense#18463, #G_stored#18424, #G_stored#18425, #G_stored#18439, #G_stored#18440, #G_stored#18454, #G_stored#18455, #G_stored#18469, #G_stored#18470, #frontier#18338, #frontier_alt#18349, #unvisited_alt#18365, #unvisited_in_dense#18368, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v20 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v23 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v25 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v27 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v28 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v29 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v30 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_f0b1436ed4a34ec3b869cc02aa15a545(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30)
        v29[] := min(((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)) * max(min(v4[],v5[]),1)),(v6[] * v7[]))
        v30[] := (v29[] > (0.04 * (v6[] * v7[])))
        return v8,v30,v9,v10,v11,v12,v13,v14,v3,v4,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28
    end
end)

# block kernel 48
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#18365 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #G_stored#18424 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18425 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18439 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18440 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18454 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18455 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18469 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18470 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#18338 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#18349 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_dense#18368 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#18338_alt#18413 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ###frontier#18338_alt#18413_nnz_count#18417 :: FiberTensorFType(ElementLevelFType(fv=0)), ####frontier#18338_alt#18413_nnz_count#18417_local#22259 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##frontier#18338_alt#18413, #G_stored#18424, #G_stored#18425, #G_stored#18439, #G_stored#18440, #G_stored#18454, #G_stored#18455, #G_stored#18469, #G_stored#18470, #frontier#18338, #frontier_alt#18349, #unvisited_alt#18365, #unvisited_in_dense#18368, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ###frontier#18338_alt#18413_nnz_count#18417
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v23 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v24 = Finch.Scalar{0, Int64}(0)
        v25 = 1
        v26 = 1
        v28 = 1
    Finch.@finch_kernel function kernel_163f2ad9c6a34a808dfac57e95389605(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v28)
        v22 .= 0.0
        for v50 = 1:v25
            for v51 = 1:v26
                let v52 = v0[v51,v50]
                    if !isequal(v52,0.0)
                        for v53 = 1:v28
                            v22[v53,v50] += ((v52 * v1[v53,v51]) * v2[Finch.follow(v53),v50])
                        end
                    end
                end
            end
        end
        v24 .= 0
        for v54 = 1:v25
            for v55 = 1:v28
                v24[] += !isequal(v22[v55,v54],0.0)
            end
        end
        v23 .= 0
        v23[] := v24[]
        return v22,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v2,v13,v1,v14,v15,v16,v17,v0,v18,v19,v20,v21,v23
    end
end)

# block kernel 49
# arguments: ###frontier#18338_alt#18413_stored#18473 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#18338_alt#18413_stored#18474 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#18338_alt#18413_size#18475 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#18338_alt#18413_size#18476 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#18338_alt#18413 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#18424 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18425 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18439 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18440 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18454 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18455 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18469 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18470 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#18338 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#18349 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#18365 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#18368 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#18338_use_dense#18463 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#18338_to_sparse#18477 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#18338_alt#18413, ##frontier#18338_to_sparse#18477, ##frontier#18338_use_dense#18463, #G_stored#18424, #G_stored#18425, #G_stored#18439, #G_stored#18440, #G_stored#18454, #G_stored#18455, #G_stored#18469, #G_stored#18470, #frontier#18338, #frontier_alt#18349, #unvisited_alt#18365, #unvisited_in_dense#18368, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_74441285443040c5874489f6ece96adf

# block kernel 50
# arguments: ##frontier#18338_alt#18413 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#18338_use_dense#18463 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#18424 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18425 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18439 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18440 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18454 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18455 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18469 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18470 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#18349 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#18365 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#18368 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#18338 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##frontier#18338_alt#18413, ##frontier#18338_use_dense#18463, #G_stored#18424, #G_stored#18425, #G_stored#18439, #G_stored#18440, #G_stored#18454, #G_stored#18455, #G_stored#18469, #G_stored#18470, #frontier#18338, #frontier_alt#18349, #unvisited_alt#18365, #unvisited_in_dense#18368, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_0032e8882b944539b78d5f9aee862743

# block kernel 51
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#18365 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#18338_alt#18413 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#18338_use_dense#18463 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#18424 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18425 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18439 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18440 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18454 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18455 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18469 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18470 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#18349 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_dense#18368 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#18338 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##frontier#18338_alt#18413, ##frontier#18338_use_dense#18463, #G_stored#18424, #G_stored#18425, #G_stored#18439, #G_stored#18440, #G_stored#18454, #G_stored#18455, #G_stored#18469, #G_stored#18470, #frontier#18338, #frontier_alt#18349, #unvisited_alt#18365, #unvisited_in_dense#18368, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v24 = 1
        v25 = 1
        v27 = 1
    Finch.@finch_kernel function kernel_c405c170a0404f0ca931081876a509c8(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v27)
        v23 .= 0.0
        for v49 = 1:v24
            for v50 = 1:v25
                let v51 = v0[v50,v49]
                    if !isequal(v51,0.0)
                        for v52 = 1:v27
                            let v53 = v2[Finch.follow(v52),v49]
                                let v54 = v1[v52,v50]
                                    if !isequal(((v51 * v54) * v53),0.0)
                                        v23[v52,v49] += ((v51 * v54) * v53)
                                    end
                                end
                            end
                        end
                    end
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v23,v13,v2,v14,v1,v15,v16,v17,v18,v0,v19,v20,v21,v22
    end
end)

# block kernel 52
# arguments: ##frontier#18338_use_dense#18463 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#18338_alt#18413 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#18424 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18425 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18439 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18440 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18454 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18455 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18469 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18470 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#18338 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#18349 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#18365 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#18368 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#18338_in_dense#18416 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#18338_alt#18413, ##frontier#18338_in_dense#18416, #G_stored#18424, #G_stored#18425, #G_stored#18439, #G_stored#18440, #G_stored#18454, #G_stored#18455, #G_stored#18469, #G_stored#18470, #frontier#18338, #frontier_alt#18349, #unvisited_alt#18365, #unvisited_in_dense#18368, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_20825f1d6df64d2895411e86b8c7b8f1

# block kernel 53
# arguments: ##frontier#18338_stored#18357 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#18338_stored#18358 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#18349_size#18355 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier_alt#18349_size#18356 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#18338_alt#18413 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#18338_in_dense#18416 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#18424 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18425 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18439 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18440 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18454 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18455 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18469 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18470 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#18338 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#18349 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#18365 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#18368 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_est#18359 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_use_dense#18354 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#18338_alt#18413, ##frontier#18338_in_dense#18416, #G_stored#18424, #G_stored#18425, #G_stored#18439, #G_stored#18440, #G_stored#18454, #G_stored#18455, #G_stored#18469, #G_stored#18470, #frontier#18338, #frontier_alt#18349, #frontier_use_dense#18354, #unvisited_alt#18365, #unvisited_in_dense#18368, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v22 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v24 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v27 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v28 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v29 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_65e3759df5254b848b41626ffdaa9cd6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29)
        v28[] := min((max(v0[],1) * max(v1[],1)),(v2[] * v3[]))
        v29[] := (v28[] > (0.04 * (v2[] * v3[])))
        return v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v29,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27
    end
end)

# block kernel 54
# arguments: ##frontier#18338_alt#18413 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#18338_in_dense#18416 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#18424 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18425 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18439 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18440 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18454 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18455 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18469 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18470 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#18338 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#18365 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#18368 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#18349 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier_alt#18349_nnz_count#18353 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier_alt#18349_nnz_count#18353_local#22810 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##frontier#18338_alt#18413, ##frontier#18338_in_dense#18416, #G_stored#18424, #G_stored#18425, #G_stored#18439, #G_stored#18440, #G_stored#18454, #G_stored#18455, #G_stored#18469, #G_stored#18470, #frontier#18338, #frontier_alt#18349, #unvisited_alt#18365, #unvisited_in_dense#18368, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ##frontier_alt#18349_nnz_count#18353
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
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
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v24 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v25 = Finch.Scalar{0, Int64}(0)
        v26 = 1
        v27 = 1
    Finch.@finch_kernel function kernel_f1d8b1d1f4f64b35aab7eaaeace75e68(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27)
        v23 .= 0.0
        v25 .= 0
        for v51 = 1:v26
            for v52 = 1:v27
                let v53 = v0[v52,v51]
                    v23[v52,v51] <<Finch.initwrite(0.0)>>= v53
                    v25[] += !isequal(v53,0.0)
                end
            end
        end
        v24 .= 0
        v24[] := v25[]
        return v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v23,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v24
    end
end)

# block kernel 55
# arguments: ##frontier_alt#18349_stored#18360 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#18349_stored#18361 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#18349_size#18362 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier_alt#18349_size#18363 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#18338_alt#18413 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#18338_in_dense#18416 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#18424 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18425 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18439 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18440 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18454 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18455 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18469 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18470 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#18338 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#18349 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#18365 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#18368 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_use_dense#18354 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_to_sparse#18364 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#18338_alt#18413, ##frontier#18338_in_dense#18416, #G_stored#18424, #G_stored#18425, #G_stored#18439, #G_stored#18440, #G_stored#18454, #G_stored#18455, #G_stored#18469, #G_stored#18470, #frontier#18338, #frontier_alt#18349, #frontier_to_sparse#18364, #frontier_use_dense#18354, #unvisited_alt#18365, #unvisited_in_dense#18368, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v22 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v24 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v27 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v28 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v29 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_ddb2c9ed1c484a4ba508746aa64edf6b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29)
        v28[] := ((v0[] * v1[]) > (0.04 * (v2[] * v3[])))
        v29 .= false
        v29[] <<Finch.initwrite(false)>>= !(v28[])
        return v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v29,v28,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27
    end
end)

# block kernel 56
# arguments: ##frontier#18338_alt#18413 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#18338_in_dense#18416 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#18424 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18425 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18439 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18440 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18454 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18455 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18469 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18470 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#18338 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#18349 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_use_dense#18354 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#18365 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#18368 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##frontier#18338_alt#18413, ##frontier#18338_in_dense#18416, #G_stored#18424, #G_stored#18425, #G_stored#18439, #G_stored#18440, #G_stored#18454, #G_stored#18455, #G_stored#18469, #G_stored#18470, #frontier#18338, #frontier_alt#18349, #frontier_use_dense#18354, #unvisited_alt#18365, #unvisited_in_dense#18368, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v25 = 1
        v26 = 1
    Finch.@finch_kernel function kernel_220ab979861346b48aaad5b95cf50c4e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26)
        v24 .= 0.0
        for v50 = 1:v25
            for v51 = 1:v26
                let v52 = v0[v51,v50]
                    if !isequal(v52,0.0)
                        v24[v51,v50] <<Finch.initwrite(0.0)>>= v52
                    end
                end
            end
        end
        return v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v24,v20,v21,v22,v23
    end
end)

# block kernel 57
# arguments: ##frontier#18338_alt#18413 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#18338_in_dense#18416 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#18424 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18425 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18439 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18440 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18454 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18455 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18469 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18470 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#18338 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#18349 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_use_dense#18354 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#18365 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#18368 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##frontier#18338_alt#18413, ##frontier#18338_in_dense#18416, #G_stored#18424, #G_stored#18425, #G_stored#18439, #G_stored#18440, #G_stored#18454, #G_stored#18455, #G_stored#18469, #G_stored#18470, #frontier#18338, #frontier_alt#18349, #frontier_use_dense#18354, #unvisited_alt#18365, #unvisited_in_dense#18368, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_220ab979861346b48aaad5b95cf50c4e

# block kernel 58
# arguments: ##frontier#18338_stored#18357 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#18338_stored#18358 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#18349_size#18355 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier_alt#18349_size#18356 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#18338_alt#18413 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#18338_in_dense#18416 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#18424 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18425 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18439 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18440 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18454 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18455 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18469 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18470 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#18338 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#18349 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#18365 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#18368 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_est#18359 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_use_dense#18354 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#18338_alt#18413, ##frontier#18338_in_dense#18416, #G_stored#18424, #G_stored#18425, #G_stored#18439, #G_stored#18440, #G_stored#18454, #G_stored#18455, #G_stored#18469, #G_stored#18470, #frontier#18338, #frontier_alt#18349, #frontier_use_dense#18354, #unvisited_alt#18365, #unvisited_in_dense#18368, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_65e3759df5254b848b41626ffdaa9cd6

# block kernel 59
# arguments: #frontier#18338 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#18338_alt#18413 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#18338_in_dense#18416 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#18424 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18425 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18439 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18440 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18454 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18455 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18469 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18470 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_alt#18365 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#18368 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#18349 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier_alt#18349_nnz_count#18353 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier_alt#18349_nnz_count#18353_local#23214 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##frontier#18338_alt#18413, ##frontier#18338_in_dense#18416, #G_stored#18424, #G_stored#18425, #G_stored#18439, #G_stored#18440, #G_stored#18454, #G_stored#18455, #G_stored#18469, #G_stored#18470, #frontier#18338, #frontier_alt#18349, #unvisited_alt#18365, #unvisited_in_dense#18368, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ##frontier_alt#18349_nnz_count#18353
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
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
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v24 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v25 = Finch.Scalar{0, Int64}(0)
        v26 = 1
        v27 = 1
    Finch.@finch_kernel function kernel_0d2784a1a0054c52ba5df3d5c09b1919(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27)
        v23 .= 0.0
        v25 .= 0
        for v51 = 1:v26
            for v52 = 1:v27
                let v53 = v0[v52,v51]
                    v23[v52,v51] <<Finch.initwrite(0.0)>>= v53
                    v25[] += !isequal(v53,0.0)
                end
            end
        end
        v24 .= 0
        v24[] := v25[]
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v0,v23,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v24
    end
end)

# block kernel 60
# arguments: ##frontier_alt#18349_stored#18360 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#18349_stored#18361 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#18349_size#18362 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier_alt#18349_size#18363 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#18338_alt#18413 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#18338_in_dense#18416 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#18424 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18425 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18439 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18440 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18454 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18455 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18469 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18470 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#18338 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#18349 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#18365 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#18368 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_use_dense#18354 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_to_sparse#18364 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#18338_alt#18413, ##frontier#18338_in_dense#18416, #G_stored#18424, #G_stored#18425, #G_stored#18439, #G_stored#18440, #G_stored#18454, #G_stored#18455, #G_stored#18469, #G_stored#18470, #frontier#18338, #frontier_alt#18349, #frontier_to_sparse#18364, #frontier_use_dense#18354, #unvisited_alt#18365, #unvisited_in_dense#18368, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_ddb2c9ed1c484a4ba508746aa64edf6b

# block kernel 61
# arguments: #frontier_alt#18349 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#18338_alt#18413 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#18338_in_dense#18416 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#18424 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18425 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18439 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18440 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18454 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18455 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18469 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18470 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#18338 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_use_dense#18354 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#18365 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#18368 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##frontier#18338_alt#18413, ##frontier#18338_in_dense#18416, #G_stored#18424, #G_stored#18425, #G_stored#18439, #G_stored#18440, #G_stored#18454, #G_stored#18455, #G_stored#18469, #G_stored#18470, #frontier#18338, #frontier_alt#18349, #frontier_use_dense#18354, #unvisited_alt#18365, #unvisited_in_dense#18368, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v25 = 1
        v26 = 1
    Finch.@finch_kernel function kernel_ced31ff37bd44873ae6736ddb4dbd9e0(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26)
        v24 .= 0.0
        for v50 = 1:v25
            for v51 = 1:v26
                let v52 = v0[v51,v50]
                    if !isequal(v52,0.0)
                        v24[v51,v50] <<Finch.initwrite(0.0)>>= v52
                    end
                end
            end
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v0,v12,v13,v14,v15,v16,v17,v18,v19,v24,v20,v21,v22,v23
    end
end)

# block kernel 62
# arguments: #frontier#18338 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#18338_alt#18413 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#18338_in_dense#18416 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#18424 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18425 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18439 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18440 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18454 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18455 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18469 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18470 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#18349 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_use_dense#18354 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#18365 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#18368 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##frontier#18338_alt#18413, ##frontier#18338_in_dense#18416, #G_stored#18424, #G_stored#18425, #G_stored#18439, #G_stored#18440, #G_stored#18454, #G_stored#18455, #G_stored#18469, #G_stored#18470, #frontier#18338, #frontier_alt#18349, #frontier_use_dense#18354, #unvisited_alt#18365, #unvisited_in_dense#18368, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v25 = 1
        v26 = 1
    Finch.@finch_kernel function kernel_1b6a427791cb416e8dacdd05f6b9015f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26)
        v24 .= 0.0
        for v50 = 1:v25
            for v51 = 1:v26
                let v52 = v0[v51,v50]
                    if !isequal(v52,0.0)
                        v24[v51,v50] <<Finch.initwrite(0.0)>>= v52
                    end
                end
            end
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v0,v11,v12,v13,v14,v15,v16,v17,v18,v19,v24,v20,v21,v22,v23
    end
end)

# block kernel 63
# arguments: #frontier_use_dense#18354 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#18338_alt#18413 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#18338_in_dense#18416 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#18424 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18425 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18439 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18440 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18454 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18455 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18469 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18470 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#18338 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#18349 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#18365 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#18368 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_in_dense#18352 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#18338_alt#18413, ##frontier#18338_in_dense#18416, #G_stored#18424, #G_stored#18425, #G_stored#18439, #G_stored#18440, #G_stored#18454, #G_stored#18455, #G_stored#18469, #G_stored#18470, #frontier#18338, #frontier_alt#18349, #frontier_in_dense#18352, #frontier_use_dense#18354, #unvisited_alt#18365, #unvisited_in_dense#18368, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v21 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v25 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_6a3056bba0bb443ea4e86f6cce077708(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25)
        v25 .= false
        v25[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v25,v0,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24
    end
end)

# block kernel 64
# arguments: #frontier_alt#18349 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#18338_alt#18413 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#18338_in_dense#18416 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#18424 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18425 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18439 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18440 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18454 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18455 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18469 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18470 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#18338 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_in_dense#18352 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#18365 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#18368 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), #nonempty_local#23535 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool)
# produces: ##frontier#18338_alt#18413, ##frontier#18338_in_dense#18416, #G_stored#18424, #G_stored#18425, #G_stored#18439, #G_stored#18440, #G_stored#18454, #G_stored#18455, #G_stored#18469, #G_stored#18470, #frontier#18338, #frontier_alt#18349, #frontier_in_dense#18352, #unvisited_alt#18365, #unvisited_in_dense#18368, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v21 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v25 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v26 = Finch.Scalar{false, Bool}(false)
        v27 = 1
        v28 = 1
    Finch.@finch_kernel function kernel_e3dc2e3976ef490db4182fe0f2ff794f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28)
        v26 .= false
        for v52 = 1:v27
            for v53 = 1:v28
                v26[] |= (v0[v53,v52] > 0.0)
            end
        end
        v25 .= false
        v25[] := v26[]
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v0,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v25,v22,v23,v24
    end
end)

# block kernel 65
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#18338_alt#18413 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#18338_in_dense#18416 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#18424 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18425 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18439 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18440 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18454 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18455 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18469 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18470 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#18338 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#18349 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_in_dense#18352 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#18365 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#18368 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), #nonempty_local#23617 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool)
# produces: ##frontier#18338_alt#18413, ##frontier#18338_in_dense#18416, #G_stored#18424, #G_stored#18425, #G_stored#18439, #G_stored#18440, #G_stored#18454, #G_stored#18455, #G_stored#18469, #G_stored#18470, #frontier#18338, #frontier_alt#18349, #frontier_in_dense#18352, #unvisited_alt#18365, #unvisited_in_dense#18368, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v20 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v25 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v26 = Finch.Scalar{false, Bool}(false)
        v27 = 1
        v28 = 1
    Finch.@finch_kernel function kernel_5ff9c15d791d473b83560369eca8afa8(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28)
        v26 .= false
        for v52 = 1:v27
            for v53 = 1:v28
                v26[] |= (v0[v53,v52] > 0.0)
            end
        end
        v25 .= false
        v25[] := v26[]
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v0,v21,v25,v22,v23,v24
    end
end)

# block kernel 66
# arguments: #unvisited_in_dense#18368 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#18338_in_dense#18416 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_alt#18412 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#18338_in_dense#18416, #unvisited_in_alt#18412, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_05c23ac960bf476988ad1d06bd348aa6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v10 .= false
        v10[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v10,v2,v3,v4,v5,v6,v7,v8,v9
    end
end)

# block kernel 67
# arguments: bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #condition#18346 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #condition#18346, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_3c0b161e3de142839007e8d79404a60f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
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
# arguments: #W_alt#18478 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #condition#18346 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#18481 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #W_alt#18478, #W_in_dense#18481, #condition#18346, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_0aba5db60bf8413badbcb1ea7a59f855(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v10[] := false
        return v0,v10,v1,v2,v3,v4,v5,v6,v7,v8,v9
    end
end)

# block kernel 69
# arguments: #W_alt#18478 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#18481 :: FiberTensorFType(ElementLevelFType(fv=False)), #condition#18346 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#18494 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_in_dense#18497 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #W_alt#18478, #W_in_dense#18481, #condition#18346, #upd_alt#18494, #upd_in_dense#18497, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_e45e712aee9c4eb8b4d9086b1fd808bb(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12[] := false
        return v0,v1,v2,v3,v12,v4,v5,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 70
# arguments: d :: FiberTensorFType(ElementLevelFType(fv=0)), #H_slice#18332 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), #H_size#18333 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#18334 :: FiberTensorFType(ElementLevelFType(fv=0)), #W_alt#18478 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_alt#18494 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #init_arg#18347 :: FiberTensorFType(ElementLevelFType(fv=0)), ##init_arg#18347_local#23817 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: #H_size#18333, #H_size#18334, #H_slice#18332, #W_alt#18478, #upd_alt#18494, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_9fda4140849844378d4ba7940a7d7bb2(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v18,v19)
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
# arguments: ##H_slice#18332_stored#18486 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##H_slice#18332_stored#18487 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##W_alt#18478_size#18484 :: FiberTensorFType(ElementLevelFType(fv=0)), ##W_alt#18478_size#18485 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#18333 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#18334 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_slice#18332 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #W_alt#18478 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_alt#18494 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #W_est#18488 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #W_use_dense#18483 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #H_size#18333, #H_size#18334, #H_slice#18332, #W_alt#18478, #W_use_dense#18483, #upd_alt#18494, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_bdf1d23935f246eb9195a6006eace93a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v17[] := min((v0[] * v1[]),(v2[] * v3[]))
        v18[] := (v17[] > (0.04 * (v2[] * v3[])))
        return v4,v5,v6,v7,v18,v8,v9,v10,v11,v12,v13,v14,v15,v16
    end
end)

# block kernel 72
# arguments: #H_slice#18332 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #H_size#18333 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#18334 :: FiberTensorFType(ElementLevelFType(fv=0)), #upd_alt#18494 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #W_alt#18478 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##W_alt#18478_nnz_count#18482 :: FiberTensorFType(ElementLevelFType(fv=0)), ###W_alt#18478_nnz_count#18482_local#23926 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: #H_size#18333, #H_size#18334, #W_alt#18478, #upd_alt#18494, G, H, W, bc_update, d, nS0, paths, upd, ##W_alt#18478_nnz_count#18482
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
    Finch.@finch_kernel function kernel_03dc5f73e3ad4b41bdfa47c054be8c49(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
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
# arguments: ##W_alt#18478_stored#18489 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##W_alt#18478_stored#18490 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##W_alt#18478_size#18491 :: FiberTensorFType(ElementLevelFType(fv=0)), ##W_alt#18478_size#18492 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#18333 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#18334 :: FiberTensorFType(ElementLevelFType(fv=0)), #W_alt#18478 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_alt#18494 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #W_use_dense#18483 :: FiberTensorFType(ElementLevelFType(fv=False)), #W_to_sparse#18493 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #H_size#18333, #H_size#18334, #W_alt#18478, #W_to_sparse#18493, #W_use_dense#18483, #upd_alt#18494, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_933fd71ba825499bae80d6e743c87c08(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v16[] := ((v0[] * v1[]) > (0.04 * (v2[] * v3[])))
        v17 .= false
        v17[] <<Finch.initwrite(false)>>= !(v16[])
        return v4,v5,v6,v17,v16,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 74
# arguments: #W_alt#18478 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #H_size#18333 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#18334 :: FiberTensorFType(ElementLevelFType(fv=0)), #W_use_dense#18483 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#18494 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: #H_size#18333, #H_size#18334, #W_alt#18478, #W_use_dense#18483, #upd_alt#18494, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_aec26206ac35422c925559005434203e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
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
# arguments: #H_slice#18332 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #H_size#18333 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#18334 :: FiberTensorFType(ElementLevelFType(fv=0)), #W_alt#18478 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_use_dense#18483 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#18494 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: #H_size#18333, #H_size#18334, #W_alt#18478, #W_use_dense#18483, #upd_alt#18494, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_369e20b62da049d5b885798ef7624456(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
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
# arguments: #W_use_dense#18483 :: FiberTensorFType(ElementLevelFType(fv=False)), #H_size#18333 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#18334 :: FiberTensorFType(ElementLevelFType(fv=0)), #W_alt#18478 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_alt#18494 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#18481 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #H_size#18333, #H_size#18334, #W_alt#18478, #W_in_dense#18481, #W_use_dense#18483, #upd_alt#18494, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_64e359a316ae467e919b962723329c5e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v13,v0,v4,v5,v6,v7,v8,v9,v10,v11,v12
    end
end)

# block kernel 77
# arguments: d :: FiberTensorFType(ElementLevelFType(fv=0)), #H_slice#18335 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), #W_alt#18478 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#18481 :: FiberTensorFType(ElementLevelFType(fv=False)), #W_use_dense#18483 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#18494 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #init_arg#18348 :: FiberTensorFType(ElementLevelFType(fv=0)), ##init_arg#18348_local#24170 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: #H_slice#18335, #W_alt#18478, #W_in_dense#18481, #W_use_dense#18483, #upd_alt#18494, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_198c47945f6848c9985538ae9e749178(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v18,v19)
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
# arguments: ##H_slice#18335_stored#18502 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##H_slice#18335_stored#18503 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##upd_alt#18494_size#18500 :: FiberTensorFType(ElementLevelFType(fv=0)), ##upd_alt#18494_size#18501 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_slice#18335 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #W_alt#18478 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#18481 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#18494 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_est#18504 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #upd_use_dense#18499 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #H_slice#18335, #W_alt#18478, #W_in_dense#18481, #upd_alt#18494, #upd_use_dense#18499, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_eb74757166f84b358c97fffb453167d3(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v16[] := min((v0[] * v1[]),(v2[] * v3[]))
        v17[] := (v16[] > (0.04 * (v2[] * v3[])))
        return v4,v5,v6,v7,v17,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 79
# arguments: #H_slice#18335 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #W_alt#18478 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#18481 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_alt#18494 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##upd_alt#18494_nnz_count#18498 :: FiberTensorFType(ElementLevelFType(fv=0)), ###upd_alt#18494_nnz_count#18498_local#24278 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: #W_alt#18478, #W_in_dense#18481, #upd_alt#18494, G, H, W, bc_update, d, nS0, paths, upd, ##upd_alt#18494_nnz_count#18498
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
    Finch.@finch_kernel function kernel_68a98bbd7e4d461ebcfca8ad69aa47e4(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v17)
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
# arguments: ##upd_alt#18494_stored#18505 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##upd_alt#18494_stored#18506 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##upd_alt#18494_size#18507 :: FiberTensorFType(ElementLevelFType(fv=0)), ##upd_alt#18494_size#18508 :: FiberTensorFType(ElementLevelFType(fv=0)), #W_alt#18478 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#18481 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#18494 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_use_dense#18499 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_to_sparse#18509 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #W_alt#18478, #W_in_dense#18481, #upd_alt#18494, #upd_to_sparse#18509, #upd_use_dense#18499, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_c2faab9eaf074a57b3ccb365d04c9971(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v15[] := ((v0[] * v1[]) > (0.04 * (v2[] * v3[])))
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= !(v15[])
        return v4,v5,v6,v16,v15,v7,v8,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 81
# arguments: #upd_alt#18494 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_alt#18478 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#18481 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_use_dense#18499 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: #W_alt#18478, #W_in_dense#18481, #upd_alt#18494, #upd_use_dense#18499, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_d0b11a1fcf2f4af7a8988e5372dc3a5b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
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
# arguments: #H_slice#18335 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #W_alt#18478 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#18481 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#18494 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_use_dense#18499 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: #W_alt#18478, #W_in_dense#18481, #upd_alt#18494, #upd_use_dense#18499, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_324d911cae2244848fba21b486dec6cb(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v16)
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
# arguments: #upd_use_dense#18499 :: FiberTensorFType(ElementLevelFType(fv=False)), #W_alt#18478 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#18481 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#18494 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_in_dense#18497 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #W_alt#18478, #W_in_dense#18481, #upd_alt#18494, #upd_in_dense#18497, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_daeb0228cdb84fc48a58b1b71cb05189(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v12,v4,v5,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 84
# arguments: ##H_slice#18335_stored#18513 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##H_slice#18335_stored#18514 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##upd_alt#18494_size#18511 :: FiberTensorFType(ElementLevelFType(fv=0)), ##upd_alt#18494_size#18512 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_slice#18335 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #W_alt#18478 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#18481 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#18494 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_est#18515 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #upd_use_dense#18510 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #H_slice#18335, #W_alt#18478, #W_in_dense#18481, #upd_alt#18494, #upd_use_dense#18510, G, H, W, bc_update, d, nS0, paths, upd
# reuses kernel_eb74757166f84b358c97fffb453167d3

# block kernel 85
# arguments: #H_slice#18335 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #W_alt#18478 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#18481 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_alt#18494 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##upd_alt#18494_nnz_count#18498 :: FiberTensorFType(ElementLevelFType(fv=0)), ###upd_alt#18494_nnz_count#18498_local#24571 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: #W_alt#18478, #W_in_dense#18481, #upd_alt#18494, G, H, W, bc_update, d, nS0, paths, upd, ##upd_alt#18494_nnz_count#18498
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
    Finch.@finch_kernel function kernel_0ebb19bad0eb436bb732997bc3425182(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v17)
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
# arguments: ##upd_alt#18494_stored#18516 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##upd_alt#18494_stored#18517 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##upd_alt#18494_size#18518 :: FiberTensorFType(ElementLevelFType(fv=0)), ##upd_alt#18494_size#18519 :: FiberTensorFType(ElementLevelFType(fv=0)), #W_alt#18478 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#18481 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#18494 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_use_dense#18510 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_to_sparse#18520 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #W_alt#18478, #W_in_dense#18481, #upd_alt#18494, #upd_to_sparse#18520, #upd_use_dense#18510, G, H, W, bc_update, d, nS0, paths, upd
# reuses kernel_c2faab9eaf074a57b3ccb365d04c9971

# block kernel 87
# arguments: #upd_alt#18494 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_alt#18478 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#18481 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_use_dense#18510 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: #W_alt#18478, #W_in_dense#18481, #upd_alt#18494, #upd_use_dense#18510, G, H, W, bc_update, d, nS0, paths, upd
# reuses kernel_d0b11a1fcf2f4af7a8988e5372dc3a5b

# block kernel 88
# arguments: #H_slice#18335 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #W_alt#18478 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#18481 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#18494 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_use_dense#18510 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: #W_alt#18478, #W_in_dense#18481, #upd_alt#18494, #upd_use_dense#18510, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_f921b304e07847c7be03235689c816b3(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v16)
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
# arguments: #upd_use_dense#18510 :: FiberTensorFType(ElementLevelFType(fv=False)), #W_alt#18478 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#18481 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#18494 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_in_dense#18497 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #W_alt#18478, #W_in_dense#18481, #upd_alt#18494, #upd_in_dense#18497, G, H, W, bc_update, d, nS0, paths, upd
# reuses kernel_daeb0228cdb84fc48a58b1b71cb05189

# block kernel 90
# arguments: bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_alt#18494 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_alt#18478 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#18481 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_in_dense#18497 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: #W_alt#18478, #W_in_dense#18481, #upd_alt#18494, #upd_in_dense#18497, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_a22cbee4370544e9bf383fa0e314296c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        for v29 = 1:v12
            for v30 = 1:v13
                v0[v30,v29] += (v1[v30,v29] * v2[v30,v29])
            end
        end
        return v3,v4,v1,v5,v6,v7,v8,v0,v9,v10,v2,v11
    end
end)

# block kernel 91
# arguments: bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_alt#18478 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#18481 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#18494 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_in_dense#18497 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #W_alt#18478, #W_in_dense#18481, #upd_alt#18494, #upd_in_dense#18497, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_c9e26a0563d548ed9893ed2fb30da450(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        for v29 = 1:v12
            for v30 = 1:v13
                v0[v30,v29] += (v1[v30,v29] * v2[v30,v29])
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v0,v10,v11,v2,v1
    end
end)

# block kernel 92
# arguments: d :: FiberTensorFType(ElementLevelFType(fv=0)), #W_alt#18478 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#18481 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#18494 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_in_dense#18497 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #d#18343 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#18346 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #W_alt#18478, #W_in_dense#18481, #condition#18346, #upd_alt#18494, #upd_in_dense#18497, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_51224bfe55cc4ebf876e1de426f18146(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v12[] := (v0[] - 1)
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= (v12[] > 2)
        return v1,v2,v13,v3,v4,v5,v6,v7,v8,v12,v9,v10,v11
    end
end)

# block kernel 93
# arguments: bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), centrality :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #centrality#18341 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #nS0_local#24905 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: centrality
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v4 = Finch.Scalar{0, Int64}(0)
        v5 = 1
        v6 = 1
    Finch.@finch_kernel function kernel_f78a79c54982404abcd9f056c33900a0(v0,v1,v2,v3,v4,v5,v6)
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
    local nS0, nG0, paths, H, unvisited, _unvisited_nnz_count_18369, bc_update, W, upd, frontier, d, nonempty, __unvisited_nnz_count_18369_local_18570, _init_arg_18339, _init_arg_18340, _frontier_18338, _init_arg_18350, _init_arg_18351, _frontier_alt_18349, __frontier_alt_18349_nnz_count_18353, _frontier_in_dense_18352, _init_arg_18366, _init_arg_18367, _unvisited_alt_18365, _unvisited_in_dense_18368, _init_arg_18414, _init_arg_18415, __frontier_18338_alt_18413, ___frontier_18338_alt_18413_nnz_count_18417, __frontier_18338_in_dense_18416, _G_stored_18424, _G_stored_18425, _G_stored_18439, _G_stored_18440, _G_stored_18454, _G_stored_18455, _G_stored_18469, _G_stored_18470, _init_arg_18345, __init_arg_18345_local_18888, _unvisited_size_18371, _unvisited_size_18372, _unvisited_stored_18373, _unvisited_stored_18374, _unvisited_est_18375, _unvisited_use_dense_18370, _unvisited_nnz_delta_19125, __unvisited_nnz_delta_19125_local_19203, _unvisited_stored_18376, _unvisited_stored_18377, _unvisited_size_18378, _unvisited_size_18379, _unvisited_to_sparse_18380, _unvisited_size_18381, _unvisited_size_18382, __unvisited_alt_18365_stored_18383, __unvisited_alt_18365_stored_18384, _unvisited_est_18385, __unvisited_nnz_count_18369_local_19587, _unvisited_stored_18386, _unvisited_stored_18387, _unvisited_size_18388, _unvisited_size_18389, _unvisited_to_sparse_18390, ___frontier_18338_alt_18413_size_18419, ___frontier_18338_alt_18413_size_18420, __frontier_alt_18349_stored_18421, _unvisited_stored_18422, __frontier_alt_18349_stored_18423, _unvisited_stored_18426, __frontier_18338_est_18427, __frontier_18338_use_dense_18418, ____frontier_18338_alt_18413_nnz_count_18417_local_19982, ___frontier_18338_alt_18413_stored_18428, ___frontier_18338_alt_18413_stored_18429, ___frontier_18338_alt_18413_size_18430, ___frontier_18338_alt_18413_size_18431, __frontier_18338_to_sparse_18432, ___frontier_18338_alt_18413_size_18434, ___frontier_18338_alt_18413_size_18435, __frontier_alt_18349_stored_18436, __unvisited_alt_18365_stored_18437, __frontier_alt_18349_stored_18438, __unvisited_alt_18365_stored_18441, __frontier_18338_est_18442, __frontier_18338_use_dense_18433, ____frontier_18338_alt_18413_nnz_count_18417_local_20459, ___frontier_18338_alt_18413_stored_18443, ___frontier_18338_alt_18413_stored_18444, ___frontier_18338_alt_18413_size_18445, ___frontier_18338_alt_18413_size_18446, __frontier_18338_to_sparse_18447, __init_arg_18345_local_18968, _unvisited_size_18392, _unvisited_size_18393, _unvisited_stored_18394, _unvisited_stored_18395, _unvisited_est_18396, _unvisited_use_dense_18391, _unvisited_nnz_delta_20925, __unvisited_nnz_delta_20925_local_21003, _unvisited_stored_18397, _unvisited_stored_18398, _unvisited_size_18399, _unvisited_size_18400, _unvisited_to_sparse_18401, _unvisited_size_18402, _unvisited_size_18403, __unvisited_alt_18365_stored_18404, __unvisited_alt_18365_stored_18405, _unvisited_est_18406, __unvisited_nnz_count_18369_local_21387, _unvisited_stored_18407, _unvisited_stored_18408, _unvisited_size_18409, _unvisited_size_18410, _unvisited_to_sparse_18411, ___frontier_18338_alt_18413_size_18449, ___frontier_18338_alt_18413_size_18450, _frontier_stored_18451, _unvisited_stored_18452, _frontier_stored_18453, _unvisited_stored_18456, __frontier_18338_est_18457, __frontier_18338_use_dense_18448, ____frontier_18338_alt_18413_nnz_count_18417_local_21782, ___frontier_18338_alt_18413_stored_18458, ___frontier_18338_alt_18413_stored_18459, ___frontier_18338_alt_18413_size_18460, ___frontier_18338_alt_18413_size_18461, __frontier_18338_to_sparse_18462, ___frontier_18338_alt_18413_size_18464, ___frontier_18338_alt_18413_size_18465, _frontier_stored_18466, __unvisited_alt_18365_stored_18467, _frontier_stored_18468, __unvisited_alt_18365_stored_18471, __frontier_18338_est_18472, __frontier_18338_use_dense_18463, ____frontier_18338_alt_18413_nnz_count_18417_local_22259, ___frontier_18338_alt_18413_stored_18473, ___frontier_18338_alt_18413_stored_18474, ___frontier_18338_alt_18413_size_18475, ___frontier_18338_alt_18413_size_18476, __frontier_18338_to_sparse_18477, __frontier_alt_18349_size_18355, __frontier_alt_18349_size_18356, __frontier_18338_stored_18357, __frontier_18338_stored_18358, _frontier_est_18359, _frontier_use_dense_18354, ___frontier_alt_18349_nnz_count_18353_local_22810, __frontier_alt_18349_stored_18360, __frontier_alt_18349_stored_18361, __frontier_alt_18349_size_18362, __frontier_alt_18349_size_18363, _frontier_to_sparse_18364, ___frontier_alt_18349_nnz_count_18353_local_23214, _nonempty_local_23535, _nonempty_local_23617, _unvisited_in_alt_18412, _condition_18346, _init_arg_18479, _init_arg_18480, _W_alt_18478, __W_alt_18478_nnz_count_18482, _W_in_dense_18481, _init_arg_18495, _init_arg_18496, _upd_alt_18494, __upd_alt_18494_nnz_count_18498, _upd_in_dense_18497, _H_size_18333, _H_size_18334, _H_slice_18332, _init_arg_18347, __init_arg_18347_local_23817, __W_alt_18478_size_18484, __W_alt_18478_size_18485, __H_slice_18332_stored_18486, __H_slice_18332_stored_18487, _W_est_18488, _W_use_dense_18483, ___W_alt_18478_nnz_count_18482_local_23926, __W_alt_18478_stored_18489, __W_alt_18478_stored_18490, __W_alt_18478_size_18491, __W_alt_18478_size_18492, _W_to_sparse_18493, _H_slice_18335, _init_arg_18348, __init_arg_18348_local_24170, __upd_alt_18494_size_18500, __upd_alt_18494_size_18501, __H_slice_18335_stored_18502, __H_slice_18335_stored_18503, _upd_est_18504, _upd_use_dense_18499, ___upd_alt_18494_nnz_count_18498_local_24278, __upd_alt_18494_stored_18505, __upd_alt_18494_stored_18506, __upd_alt_18494_size_18507, __upd_alt_18494_size_18508, _upd_to_sparse_18509, __upd_alt_18494_size_18511, __upd_alt_18494_size_18512, __H_slice_18335_stored_18513, __H_slice_18335_stored_18514, _upd_est_18515, _upd_use_dense_18510, ___upd_alt_18494_nnz_count_18498_local_24571, __upd_alt_18494_stored_18516, __upd_alt_18494_stored_18517, __upd_alt_18494_size_18518, __upd_alt_18494_size_18519, _upd_to_sparse_18520, _d_18343, centrality, _centrality_18341, _nS0_local_24905
    glam_args = (G, S, )
    nS0 = glam_size(S, 0)
    nG0 = glam_size(G, 0)
    paths = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(nS0[]) * Int(nG0[]))), Int(nG0[])), Int(nS0[])))
    H = Finch.Tensor(Finch.SparseHashLevel{Int64}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, fill(Bool(false), 0)), Int(nG0[]), Finch.PlusOneVector(zeros(Int64, 0 * Int(nS0[]) + 1)), Finch.PlusOneVector(Int64[])), Int(nS0[])), Int(nG0[]), 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(zeros(Int64, 2)), UInt8[], Int64[], Tuple{Int64,Int64,UInt8}[], Int64[], zeros(Int, 1)))
    unvisited = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(nS0[]) * Int(nG0[]))), Int(nG0[])), Int(nS0[])))
    _unvisited_nnz_count_18369 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
    _unvisited_nnz_count_18369 = glam_release!(_unvisited_nnz_count_18369, glam_args)
    bc_update = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(nS0[]) * Int(nG0[]))), Int(nG0[])), Int(nS0[])))
    W = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(nS0[]) * Int(nG0[]))), Int(nG0[]), Finch.PlusOneVector(zeros(Int64, Int(nS0[]) + 1)), zeros(Bool, Int(nS0[]) * Int(nG0[])), Finch.PlusOneVector(Int64[])), Int(nS0[])))
    upd = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(nS0[]) * Int(nG0[]))), Int(nG0[]), Finch.PlusOneVector(zeros(Int64, Int(nS0[]) + 1)), zeros(Bool, Int(nS0[]) * Int(nG0[])), Finch.PlusOneVector(Int64[])), Int(nS0[])))
    nG0 = glam_release!(nG0, glam_args)
    frontier = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(S, 0), finch_size(S, 1), ))
    d = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    nonempty = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    _unvisited_nnz_count_18369 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    __unvisited_nnz_count_18369_local_18570 = Finch.Scalar{0, Int64}(0)
    (G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, _unvisited_nnz_count_18369, ) = kernel_728b7f84b7db460892b07f1cbdb467c5(S, paths, unvisited, G, H, W, bc_update, nS0, upd, frontier, d, nonempty, _unvisited_nnz_count_18369, __unvisited_nnz_count_18369_local_18570, finch_size(S, 0), finch_size(S, 1), finch_size(unvisited, 0), finch_size(unvisited, 1))
    __unvisited_nnz_count_18369_local_18570 = glam_release!(__unvisited_nnz_count_18369_local_18570, glam_args)
    _init_arg_18339 = glam_size(frontier, 0)
    _init_arg_18340 = glam_size(frontier, 1)
    _frontier_18338 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(_init_arg_18339[]) * Int(_init_arg_18340[]))), Int(_init_arg_18340[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_18339[]) + 1)), zeros(Bool, Int(_init_arg_18339[]) * Int(_init_arg_18340[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_18339[])))
    _init_arg_18339 = glam_release!(_init_arg_18339, glam_args)
    _init_arg_18340 = glam_release!(_init_arg_18340, glam_args)
    _init_arg_18350 = glam_size(frontier, 0)
    _init_arg_18351 = glam_size(frontier, 1)
    _frontier_alt_18349 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(_init_arg_18350[]) * Int(_init_arg_18351[]))), Int(_init_arg_18351[])), Int(_init_arg_18350[])))
    _init_arg_18350 = glam_release!(_init_arg_18350, glam_args)
    _init_arg_18351 = glam_release!(_init_arg_18351, glam_args)
    __frontier_alt_18349_nnz_count_18353 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
    _frontier_in_dense_18352 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (_frontier_18338, _frontier_alt_18349, _frontier_in_dense_18352, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, ) = kernel_4849ba0ae1f0421a97bb27f6098c9ccd(_frontier_18338, _frontier_alt_18349, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, _frontier_in_dense_18352)
    _init_arg_18366 = glam_size(unvisited, 0)
    _init_arg_18367 = glam_size(unvisited, 1)
    _unvisited_alt_18365 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_18366[]) * Int(_init_arg_18367[]))), Int(_init_arg_18367[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_18366[]) + 1)), zeros(Bool, Int(_init_arg_18366[]) * Int(_init_arg_18367[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_18366[])))
    _init_arg_18366 = glam_release!(_init_arg_18366, glam_args)
    _init_arg_18367 = glam_release!(_init_arg_18367, glam_args)
    _unvisited_in_dense_18368 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (_frontier_18338, _frontier_alt_18349, _frontier_in_dense_18352, _unvisited_alt_18365, _unvisited_in_dense_18368, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, ) = kernel_8cecd848e94845428ac59a469da299ae(_frontier_18338, _frontier_alt_18349, _frontier_in_dense_18352, _unvisited_alt_18365, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, _unvisited_in_dense_18368)
    _init_arg_18414 = glam_size(_frontier_18338, 0)
    _init_arg_18415 = glam_size(_frontier_18338, 1)
    __frontier_18338_alt_18413 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(_init_arg_18414[]) * Int(_init_arg_18415[]))), Int(_init_arg_18415[])), Int(_init_arg_18414[])))
    _init_arg_18414 = glam_release!(_init_arg_18414, glam_args)
    _init_arg_18415 = glam_release!(_init_arg_18415, glam_args)
    ___frontier_18338_alt_18413_nnz_count_18417 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
    __frontier_18338_in_dense_18416 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (__frontier_18338_alt_18413, __frontier_18338_in_dense_18416, _frontier_18338, _frontier_alt_18349, _frontier_in_dense_18352, _unvisited_alt_18365, _unvisited_in_dense_18368, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, ) = kernel_f6ef360aa64f446685976a2169e53cd3(__frontier_18338_alt_18413, _frontier_18338, _frontier_alt_18349, _frontier_in_dense_18352, _unvisited_alt_18365, _unvisited_in_dense_18368, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, __frontier_18338_in_dense_18416)
    _G_stored_18424 = glam_dimension_size(G, 0)
    _G_stored_18425 = glam_dimension_size(G, 1)
    _G_stored_18439 = glam_dimension_size(G, 0)
    _G_stored_18440 = glam_dimension_size(G, 1)
    _G_stored_18454 = glam_dimension_size(G, 0)
    _G_stored_18455 = glam_dimension_size(G, 1)
    _G_stored_18469 = glam_dimension_size(G, 0)
    _G_stored_18470 = glam_dimension_size(G, 1)
    while nonempty[]
        nonempty = glam_release!(nonempty, glam_args)
        (__frontier_18338_alt_18413, _G_stored_18424, _G_stored_18425, _G_stored_18439, _G_stored_18440, _G_stored_18454, _G_stored_18455, _G_stored_18469, _G_stored_18470, _frontier_18338, _frontier_alt_18349, _frontier_in_dense_18352, _unvisited_alt_18365, _unvisited_in_dense_18368, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_bc5eef152637444182d2e2e7c14d7ce4(d, __frontier_18338_alt_18413, _G_stored_18424, _G_stored_18425, _G_stored_18439, _G_stored_18440, _G_stored_18454, _G_stored_18455, _G_stored_18469, _G_stored_18470, _frontier_18338, _frontier_alt_18349, _frontier_in_dense_18352, _unvisited_alt_18365, _unvisited_in_dense_18368, G, H, W, bc_update, frontier, nS0, paths, unvisited, upd)
        __frontier_18338_in_dense_18416 = glam_release!(__frontier_18338_in_dense_18416, glam_args)
        if _frontier_in_dense_18352[]
            _frontier_in_dense_18352 = glam_release!(_frontier_in_dense_18352, glam_args)
            _init_arg_18345 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            __init_arg_18345_local_18888 = Finch.Scalar{0, Int64}(0)
            (__frontier_18338_alt_18413, _G_stored_18424, _G_stored_18425, _G_stored_18439, _G_stored_18440, _G_stored_18454, _G_stored_18455, _G_stored_18469, _G_stored_18470, _frontier_18338, _frontier_alt_18349, _unvisited_alt_18365, _unvisited_in_dense_18368, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_578dfee39b34496890868f531a205adb(paths, _frontier_alt_18349, d, H, __frontier_18338_alt_18413, _G_stored_18424, _G_stored_18425, _G_stored_18439, _G_stored_18440, _G_stored_18454, _G_stored_18455, _G_stored_18469, _G_stored_18470, _frontier_18338, _unvisited_alt_18365, _unvisited_in_dense_18368, G, W, bc_update, frontier, nS0, unvisited, upd, _init_arg_18345, __init_arg_18345_local_18888, finch_size(paths, 0), finch_size(paths, 1))
            __init_arg_18345_local_18888 = glam_release!(__init_arg_18345_local_18888, glam_args)
            _init_arg_18345 = glam_release!(_init_arg_18345, glam_args)
            if _unvisited_in_dense_18368[]
                _unvisited_in_dense_18368 = glam_release!(_unvisited_in_dense_18368, glam_args)
                _unvisited_size_18371 = glam_size(unvisited, 0)
                _unvisited_size_18372 = glam_size(unvisited, 1)
                _unvisited_stored_18373 = glam_nnz(unvisited, _unvisited_nnz_count_18369, 0)
                _unvisited_stored_18374 = glam_nnz(unvisited, _unvisited_nnz_count_18369, 1)
                _unvisited_est_18375 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _unvisited_use_dense_18370 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_18338_alt_18413, _G_stored_18424, _G_stored_18425, _G_stored_18439, _G_stored_18440, _G_stored_18454, _G_stored_18455, _G_stored_18469, _G_stored_18470, _frontier_18338, _frontier_alt_18349, _unvisited_alt_18365, _unvisited_use_dense_18370, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_303e08bccf534c6c80c4252d66b87ef5(_unvisited_stored_18373, _unvisited_stored_18374, _unvisited_size_18371, _unvisited_size_18372, __frontier_18338_alt_18413, _G_stored_18424, _G_stored_18425, _G_stored_18439, _G_stored_18440, _G_stored_18454, _G_stored_18455, _G_stored_18469, _G_stored_18470, _frontier_18338, _frontier_alt_18349, _unvisited_alt_18365, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_est_18375, _unvisited_use_dense_18370)
                _unvisited_est_18375 = glam_release!(_unvisited_est_18375, glam_args)
                _unvisited_size_18371 = glam_release!(_unvisited_size_18371, glam_args)
                _unvisited_size_18372 = glam_release!(_unvisited_size_18372, glam_args)
                _unvisited_stored_18373 = glam_release!(_unvisited_stored_18373, glam_args)
                _unvisited_stored_18374 = glam_release!(_unvisited_stored_18374, glam_args)
                if _unvisited_use_dense_18370[]
                    _unvisited_nnz_delta_19125 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    __unvisited_nnz_delta_19125_local_19203 = Finch.Scalar{0, Int64}(0)
                    (__frontier_18338_alt_18413, _G_stored_18424, _G_stored_18425, _G_stored_18439, _G_stored_18440, _G_stored_18454, _G_stored_18455, _G_stored_18469, _G_stored_18470, _frontier_18338, _frontier_alt_18349, _unvisited_alt_18365, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_nnz_count_18369, ) = kernel_b09bc6dc65254c079f149619257b50a8(unvisited, _frontier_alt_18349, __frontier_18338_alt_18413, _G_stored_18424, _G_stored_18425, _G_stored_18439, _G_stored_18440, _G_stored_18454, _G_stored_18455, _G_stored_18469, _G_stored_18470, _frontier_18338, _unvisited_alt_18365, G, H, W, bc_update, d, frontier, nS0, paths, upd, _unvisited_nnz_count_18369, _unvisited_nnz_delta_19125, __unvisited_nnz_delta_19125_local_19203, finch_size(unvisited, 0), finch_size(unvisited, 1))
                    __unvisited_nnz_delta_19125_local_19203 = glam_release!(__unvisited_nnz_delta_19125_local_19203, glam_args)
                    _unvisited_nnz_delta_19125 = glam_release!(_unvisited_nnz_delta_19125, glam_args)
                    _unvisited_use_dense_18370 = glam_release!(_unvisited_use_dense_18370, glam_args)
                    _unvisited_stored_18376 = glam_nnz(unvisited, _unvisited_nnz_count_18369, 0)
                    _unvisited_stored_18377 = glam_nnz(unvisited, _unvisited_nnz_count_18369, 1)
                    _unvisited_size_18378 = glam_size(unvisited, 0)
                    _unvisited_size_18379 = glam_size(unvisited, 1)
                    _unvisited_use_dense_18370 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _unvisited_to_sparse_18380 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__frontier_18338_alt_18413, _G_stored_18424, _G_stored_18425, _G_stored_18439, _G_stored_18440, _G_stored_18454, _G_stored_18455, _G_stored_18469, _G_stored_18470, _frontier_18338, _frontier_alt_18349, _unvisited_alt_18365, _unvisited_to_sparse_18380, _unvisited_use_dense_18370, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_4498db7a544048ff9cd74f52a5249a56(_unvisited_stored_18376, _unvisited_stored_18377, _unvisited_size_18378, _unvisited_size_18379, __frontier_18338_alt_18413, _G_stored_18424, _G_stored_18425, _G_stored_18439, _G_stored_18440, _G_stored_18454, _G_stored_18455, _G_stored_18469, _G_stored_18470, _frontier_18338, _frontier_alt_18349, _unvisited_alt_18365, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_use_dense_18370, _unvisited_to_sparse_18380)
                    _unvisited_size_18378 = glam_release!(_unvisited_size_18378, glam_args)
                    _unvisited_size_18379 = glam_release!(_unvisited_size_18379, glam_args)
                    _unvisited_stored_18376 = glam_release!(_unvisited_stored_18376, glam_args)
                    _unvisited_stored_18377 = glam_release!(_unvisited_stored_18377, glam_args)
                    if _unvisited_to_sparse_18380[]
                        _unvisited_to_sparse_18380 = glam_release!(_unvisited_to_sparse_18380, glam_args)
                        _unvisited_alt_18365 = glam_release!(_unvisited_alt_18365, glam_args)
                        _unvisited_alt_18365 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(unvisited, 0), finch_size(unvisited, 1), ))
                        (__frontier_18338_alt_18413, _G_stored_18424, _G_stored_18425, _G_stored_18439, _G_stored_18440, _G_stored_18454, _G_stored_18455, _G_stored_18469, _G_stored_18470, _frontier_18338, _frontier_alt_18349, _unvisited_alt_18365, _unvisited_use_dense_18370, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_3cd67bddfbda4ce7b04d6374c69517ce(unvisited, __frontier_18338_alt_18413, _G_stored_18424, _G_stored_18425, _G_stored_18439, _G_stored_18440, _G_stored_18454, _G_stored_18455, _G_stored_18469, _G_stored_18470, _frontier_18338, _frontier_alt_18349, _unvisited_use_dense_18370, G, H, W, bc_update, d, frontier, nS0, paths, upd, _unvisited_alt_18365, finch_size(unvisited, 0), finch_size(unvisited, 1))
                    else
                        _unvisited_to_sparse_18380 = glam_release!(_unvisited_to_sparse_18380, glam_args)
                    end
                else
                    _unvisited_alt_18365 = glam_release!(_unvisited_alt_18365, glam_args)
                    _unvisited_alt_18365 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(unvisited, 0), finch_size(unvisited, 1), ))
                    (__frontier_18338_alt_18413, _G_stored_18424, _G_stored_18425, _G_stored_18439, _G_stored_18440, _G_stored_18454, _G_stored_18455, _G_stored_18469, _G_stored_18470, _frontier_18338, _frontier_alt_18349, _unvisited_alt_18365, _unvisited_use_dense_18370, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_29d6823061c4459bb50b840936e6410c(unvisited, _frontier_alt_18349, __frontier_18338_alt_18413, _G_stored_18424, _G_stored_18425, _G_stored_18439, _G_stored_18440, _G_stored_18454, _G_stored_18455, _G_stored_18469, _G_stored_18470, _frontier_18338, _unvisited_use_dense_18370, G, H, W, bc_update, d, frontier, nS0, paths, upd, _unvisited_alt_18365, finch_size(unvisited, 0), finch_size(unvisited, 1))
                end
            else
                _unvisited_in_dense_18368 = glam_release!(_unvisited_in_dense_18368, glam_args)
                _unvisited_size_18381 = glam_size(unvisited, 0)
                _unvisited_size_18382 = glam_size(unvisited, 1)
                __unvisited_alt_18365_stored_18383 = glam_dimension_size(_unvisited_alt_18365, 0)
                __unvisited_alt_18365_stored_18384 = glam_dimension_size(_unvisited_alt_18365, 1)
                _unvisited_est_18385 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _unvisited_use_dense_18370 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_18338_alt_18413, _G_stored_18424, _G_stored_18425, _G_stored_18439, _G_stored_18440, _G_stored_18454, _G_stored_18455, _G_stored_18469, _G_stored_18470, _frontier_18338, _frontier_alt_18349, _unvisited_alt_18365, _unvisited_use_dense_18370, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_303e08bccf534c6c80c4252d66b87ef5(__unvisited_alt_18365_stored_18383, __unvisited_alt_18365_stored_18384, _unvisited_size_18381, _unvisited_size_18382, __frontier_18338_alt_18413, _G_stored_18424, _G_stored_18425, _G_stored_18439, _G_stored_18440, _G_stored_18454, _G_stored_18455, _G_stored_18469, _G_stored_18470, _frontier_18338, _frontier_alt_18349, _unvisited_alt_18365, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_est_18385, _unvisited_use_dense_18370)
                __unvisited_alt_18365_stored_18383 = glam_release!(__unvisited_alt_18365_stored_18383, glam_args)
                __unvisited_alt_18365_stored_18384 = glam_release!(__unvisited_alt_18365_stored_18384, glam_args)
                _unvisited_est_18385 = glam_release!(_unvisited_est_18385, glam_args)
                _unvisited_size_18381 = glam_release!(_unvisited_size_18381, glam_args)
                _unvisited_size_18382 = glam_release!(_unvisited_size_18382, glam_args)
                if _unvisited_use_dense_18370[]
                    _unvisited_nnz_count_18369 = glam_release!(_unvisited_nnz_count_18369, glam_args)
                    unvisited = glam_release!(unvisited, glam_args)
                    unvisited = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_unvisited_alt_18365, 0), finch_size(_unvisited_alt_18365, 1), ))
                    _unvisited_nnz_count_18369 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    __unvisited_nnz_count_18369_local_19587 = Finch.Scalar{0, Int64}(0)
                    (__frontier_18338_alt_18413, _G_stored_18424, _G_stored_18425, _G_stored_18439, _G_stored_18440, _G_stored_18454, _G_stored_18455, _G_stored_18469, _G_stored_18470, _frontier_18338, _frontier_alt_18349, _unvisited_alt_18365, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_nnz_count_18369, ) = kernel_17a1387665fa4a82b75e17e5a01ef260(_unvisited_alt_18365, _frontier_alt_18349, __frontier_18338_alt_18413, _G_stored_18424, _G_stored_18425, _G_stored_18439, _G_stored_18440, _G_stored_18454, _G_stored_18455, _G_stored_18469, _G_stored_18470, _frontier_18338, G, H, W, bc_update, d, frontier, nS0, paths, upd, unvisited, _unvisited_nnz_count_18369, __unvisited_nnz_count_18369_local_19587, finch_size(_unvisited_alt_18365, 0), finch_size(_unvisited_alt_18365, 1))
                    __unvisited_nnz_count_18369_local_19587 = glam_release!(__unvisited_nnz_count_18369_local_19587, glam_args)
                    _unvisited_use_dense_18370 = glam_release!(_unvisited_use_dense_18370, glam_args)
                    _unvisited_stored_18386 = glam_nnz(unvisited, _unvisited_nnz_count_18369, 0)
                    _unvisited_stored_18387 = glam_nnz(unvisited, _unvisited_nnz_count_18369, 1)
                    _unvisited_size_18388 = glam_size(unvisited, 0)
                    _unvisited_size_18389 = glam_size(unvisited, 1)
                    _unvisited_use_dense_18370 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _unvisited_to_sparse_18390 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__frontier_18338_alt_18413, _G_stored_18424, _G_stored_18425, _G_stored_18439, _G_stored_18440, _G_stored_18454, _G_stored_18455, _G_stored_18469, _G_stored_18470, _frontier_18338, _frontier_alt_18349, _unvisited_alt_18365, _unvisited_to_sparse_18390, _unvisited_use_dense_18370, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_4498db7a544048ff9cd74f52a5249a56(_unvisited_stored_18386, _unvisited_stored_18387, _unvisited_size_18388, _unvisited_size_18389, __frontier_18338_alt_18413, _G_stored_18424, _G_stored_18425, _G_stored_18439, _G_stored_18440, _G_stored_18454, _G_stored_18455, _G_stored_18469, _G_stored_18470, _frontier_18338, _frontier_alt_18349, _unvisited_alt_18365, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_use_dense_18370, _unvisited_to_sparse_18390)
                    _unvisited_size_18388 = glam_release!(_unvisited_size_18388, glam_args)
                    _unvisited_size_18389 = glam_release!(_unvisited_size_18389, glam_args)
                    _unvisited_stored_18386 = glam_release!(_unvisited_stored_18386, glam_args)
                    _unvisited_stored_18387 = glam_release!(_unvisited_stored_18387, glam_args)
                    if _unvisited_to_sparse_18390[]
                        _unvisited_to_sparse_18390 = glam_release!(_unvisited_to_sparse_18390, glam_args)
                        _unvisited_alt_18365 = glam_release!(_unvisited_alt_18365, glam_args)
                        _unvisited_alt_18365 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(unvisited, 0), finch_size(unvisited, 1), ))
                        (__frontier_18338_alt_18413, _G_stored_18424, _G_stored_18425, _G_stored_18439, _G_stored_18440, _G_stored_18454, _G_stored_18455, _G_stored_18469, _G_stored_18470, _frontier_18338, _frontier_alt_18349, _unvisited_alt_18365, _unvisited_use_dense_18370, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_3cd67bddfbda4ce7b04d6374c69517ce(unvisited, __frontier_18338_alt_18413, _G_stored_18424, _G_stored_18425, _G_stored_18439, _G_stored_18440, _G_stored_18454, _G_stored_18455, _G_stored_18469, _G_stored_18470, _frontier_18338, _frontier_alt_18349, _unvisited_use_dense_18370, G, H, W, bc_update, d, frontier, nS0, paths, upd, _unvisited_alt_18365, finch_size(unvisited, 0), finch_size(unvisited, 1))
                    else
                        _unvisited_to_sparse_18390 = glam_release!(_unvisited_to_sparse_18390, glam_args)
                    end
                else
                    (__frontier_18338_alt_18413, _G_stored_18424, _G_stored_18425, _G_stored_18439, _G_stored_18440, _G_stored_18454, _G_stored_18455, _G_stored_18469, _G_stored_18470, _frontier_18338, _frontier_alt_18349, _unvisited_alt_18365, _unvisited_use_dense_18370, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_cd40974c557d4c669ed523d51e7db446(_unvisited_alt_18365, _frontier_alt_18349, __frontier_18338_alt_18413, _G_stored_18424, _G_stored_18425, _G_stored_18439, _G_stored_18440, _G_stored_18454, _G_stored_18455, _G_stored_18469, _G_stored_18470, _frontier_18338, _unvisited_use_dense_18370, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, finch_size(_unvisited_alt_18365, 0), finch_size(_unvisited_alt_18365, 1))
                end
            end
            _unvisited_in_dense_18368 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__frontier_18338_alt_18413, _G_stored_18424, _G_stored_18425, _G_stored_18439, _G_stored_18440, _G_stored_18454, _G_stored_18455, _G_stored_18469, _G_stored_18470, _frontier_18338, _frontier_alt_18349, _unvisited_alt_18365, _unvisited_in_dense_18368, _unvisited_use_dense_18370, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_9d1a25756475423fa923e7795334c1fb(_unvisited_use_dense_18370, __frontier_18338_alt_18413, _G_stored_18424, _G_stored_18425, _G_stored_18439, _G_stored_18440, _G_stored_18454, _G_stored_18455, _G_stored_18469, _G_stored_18470, _frontier_18338, _frontier_alt_18349, _unvisited_alt_18365, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_in_dense_18368)
            if _unvisited_use_dense_18370[]
                _unvisited_use_dense_18370 = glam_release!(_unvisited_use_dense_18370, glam_args)
                ___frontier_18338_alt_18413_size_18419 = glam_size(__frontier_18338_alt_18413, 0)
                ___frontier_18338_alt_18413_size_18420 = glam_size(__frontier_18338_alt_18413, 1)
                __frontier_alt_18349_stored_18421 = glam_nnz(_frontier_alt_18349, __frontier_alt_18349_nnz_count_18353, 0)
                _unvisited_stored_18422 = glam_nnz(unvisited, _unvisited_nnz_count_18369, 0)
                __frontier_alt_18349_stored_18423 = glam_nnz(_frontier_alt_18349, __frontier_alt_18349_nnz_count_18353, 1)
                _unvisited_stored_18426 = glam_nnz(unvisited, _unvisited_nnz_count_18369, 1)
                __frontier_18338_est_18427 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                __frontier_18338_use_dense_18418 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_18338_alt_18413, __frontier_18338_use_dense_18418, _G_stored_18424, _G_stored_18425, _G_stored_18439, _G_stored_18440, _G_stored_18454, _G_stored_18455, _G_stored_18469, _G_stored_18470, _frontier_18338, _frontier_alt_18349, _unvisited_alt_18365, _unvisited_in_dense_18368, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_eaccdbf45bef4e57b5b78fa7f5dd439e(__frontier_alt_18349_stored_18421, _unvisited_stored_18422, __frontier_alt_18349_stored_18423, _G_stored_18424, _G_stored_18425, _unvisited_stored_18426, ___frontier_18338_alt_18413_size_18419, ___frontier_18338_alt_18413_size_18420, __frontier_18338_alt_18413, _G_stored_18439, _G_stored_18440, _G_stored_18454, _G_stored_18455, _G_stored_18469, _G_stored_18470, _frontier_18338, _frontier_alt_18349, _unvisited_alt_18365, _unvisited_in_dense_18368, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_18338_est_18427, __frontier_18338_use_dense_18418)
                ___frontier_18338_alt_18413_size_18419 = glam_release!(___frontier_18338_alt_18413_size_18419, glam_args)
                ___frontier_18338_alt_18413_size_18420 = glam_release!(___frontier_18338_alt_18413_size_18420, glam_args)
                __frontier_18338_est_18427 = glam_release!(__frontier_18338_est_18427, glam_args)
                __frontier_alt_18349_stored_18421 = glam_release!(__frontier_alt_18349_stored_18421, glam_args)
                __frontier_alt_18349_stored_18423 = glam_release!(__frontier_alt_18349_stored_18423, glam_args)
                _unvisited_stored_18422 = glam_release!(_unvisited_stored_18422, glam_args)
                _unvisited_stored_18426 = glam_release!(_unvisited_stored_18426, glam_args)
                if __frontier_18338_use_dense_18418[]
                    ___frontier_18338_alt_18413_nnz_count_18417 = glam_release!(___frontier_18338_alt_18413_nnz_count_18417, glam_args)
                    __frontier_18338_alt_18413 = glam_release!(__frontier_18338_alt_18413, glam_args)
                    __frontier_18338_alt_18413 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_frontier_alt_18349, 0), finch_size(G, 1), ))
                    ___frontier_18338_alt_18413_nnz_count_18417 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    ____frontier_18338_alt_18413_nnz_count_18417_local_19982 = Finch.Scalar{0, Int64}(0)
                    (__frontier_18338_alt_18413, _G_stored_18424, _G_stored_18425, _G_stored_18439, _G_stored_18440, _G_stored_18454, _G_stored_18455, _G_stored_18469, _G_stored_18470, _frontier_18338, _frontier_alt_18349, _unvisited_alt_18365, _unvisited_in_dense_18368, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ___frontier_18338_alt_18413_nnz_count_18417, ) = kernel_7043fb6c27714d3e909559662ea0d19a(_frontier_alt_18349, G, unvisited, _G_stored_18424, _G_stored_18425, _G_stored_18439, _G_stored_18440, _G_stored_18454, _G_stored_18455, _G_stored_18469, _G_stored_18470, _frontier_18338, _unvisited_alt_18365, _unvisited_in_dense_18368, H, W, bc_update, d, frontier, nS0, paths, upd, __frontier_18338_alt_18413, ___frontier_18338_alt_18413_nnz_count_18417, ____frontier_18338_alt_18413_nnz_count_18417_local_19982, finch_size(_frontier_alt_18349, 0), finch_size(_frontier_alt_18349, 1), finch_size(G, 1))
                    ____frontier_18338_alt_18413_nnz_count_18417_local_19982 = glam_release!(____frontier_18338_alt_18413_nnz_count_18417_local_19982, glam_args)
                    __frontier_18338_use_dense_18418 = glam_release!(__frontier_18338_use_dense_18418, glam_args)
                    ___frontier_18338_alt_18413_stored_18428 = glam_nnz(__frontier_18338_alt_18413, ___frontier_18338_alt_18413_nnz_count_18417, 0)
                    ___frontier_18338_alt_18413_stored_18429 = glam_nnz(__frontier_18338_alt_18413, ___frontier_18338_alt_18413_nnz_count_18417, 1)
                    ___frontier_18338_alt_18413_size_18430 = glam_size(__frontier_18338_alt_18413, 0)
                    ___frontier_18338_alt_18413_size_18431 = glam_size(__frontier_18338_alt_18413, 1)
                    __frontier_18338_use_dense_18418 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __frontier_18338_to_sparse_18432 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__frontier_18338_alt_18413, __frontier_18338_to_sparse_18432, __frontier_18338_use_dense_18418, _G_stored_18424, _G_stored_18425, _G_stored_18439, _G_stored_18440, _G_stored_18454, _G_stored_18455, _G_stored_18469, _G_stored_18470, _frontier_18338, _frontier_alt_18349, _unvisited_alt_18365, _unvisited_in_dense_18368, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_74441285443040c5874489f6ece96adf(___frontier_18338_alt_18413_stored_18428, ___frontier_18338_alt_18413_stored_18429, ___frontier_18338_alt_18413_size_18430, ___frontier_18338_alt_18413_size_18431, __frontier_18338_alt_18413, _G_stored_18424, _G_stored_18425, _G_stored_18439, _G_stored_18440, _G_stored_18454, _G_stored_18455, _G_stored_18469, _G_stored_18470, _frontier_18338, _frontier_alt_18349, _unvisited_alt_18365, _unvisited_in_dense_18368, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_18338_use_dense_18418, __frontier_18338_to_sparse_18432)
                    ___frontier_18338_alt_18413_size_18430 = glam_release!(___frontier_18338_alt_18413_size_18430, glam_args)
                    ___frontier_18338_alt_18413_size_18431 = glam_release!(___frontier_18338_alt_18413_size_18431, glam_args)
                    ___frontier_18338_alt_18413_stored_18428 = glam_release!(___frontier_18338_alt_18413_stored_18428, glam_args)
                    ___frontier_18338_alt_18413_stored_18429 = glam_release!(___frontier_18338_alt_18413_stored_18429, glam_args)
                    if __frontier_18338_to_sparse_18432[]
                        __frontier_18338_to_sparse_18432 = glam_release!(__frontier_18338_to_sparse_18432, glam_args)
                        _frontier_18338 = glam_release!(_frontier_18338, glam_args)
                        _frontier_18338 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_18338_alt_18413, 0), finch_size(__frontier_18338_alt_18413, 1), ))
                        (__frontier_18338_alt_18413, __frontier_18338_use_dense_18418, _G_stored_18424, _G_stored_18425, _G_stored_18439, _G_stored_18440, _G_stored_18454, _G_stored_18455, _G_stored_18469, _G_stored_18470, _frontier_18338, _frontier_alt_18349, _unvisited_alt_18365, _unvisited_in_dense_18368, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_0032e8882b944539b78d5f9aee862743(__frontier_18338_alt_18413, __frontier_18338_use_dense_18418, _G_stored_18424, _G_stored_18425, _G_stored_18439, _G_stored_18440, _G_stored_18454, _G_stored_18455, _G_stored_18469, _G_stored_18470, _frontier_alt_18349, _unvisited_alt_18365, _unvisited_in_dense_18368, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_18338, finch_size(__frontier_18338_alt_18413, 0), finch_size(__frontier_18338_alt_18413, 1))
                    else
                        __frontier_18338_to_sparse_18432 = glam_release!(__frontier_18338_to_sparse_18432, glam_args)
                    end
                else
                    _frontier_18338 = glam_release!(_frontier_18338, glam_args)
                    _frontier_18338 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_frontier_alt_18349, 0), finch_size(G, 1), ))
                    (__frontier_18338_alt_18413, __frontier_18338_use_dense_18418, _G_stored_18424, _G_stored_18425, _G_stored_18439, _G_stored_18440, _G_stored_18454, _G_stored_18455, _G_stored_18469, _G_stored_18470, _frontier_18338, _frontier_alt_18349, _unvisited_alt_18365, _unvisited_in_dense_18368, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_a0bf0c9931064587b1963bdd3948f11c(_frontier_alt_18349, G, unvisited, __frontier_18338_alt_18413, __frontier_18338_use_dense_18418, _G_stored_18424, _G_stored_18425, _G_stored_18439, _G_stored_18440, _G_stored_18454, _G_stored_18455, _G_stored_18469, _G_stored_18470, _unvisited_alt_18365, _unvisited_in_dense_18368, H, W, bc_update, d, frontier, nS0, paths, upd, _frontier_18338, finch_size(_frontier_alt_18349, 0), finch_size(_frontier_alt_18349, 1), finch_size(G, 1))
                end
                __frontier_18338_in_dense_18416 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_18338_alt_18413, __frontier_18338_in_dense_18416, _G_stored_18424, _G_stored_18425, _G_stored_18439, _G_stored_18440, _G_stored_18454, _G_stored_18455, _G_stored_18469, _G_stored_18470, _frontier_18338, _frontier_alt_18349, _unvisited_alt_18365, _unvisited_in_dense_18368, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_20825f1d6df64d2895411e86b8c7b8f1(__frontier_18338_use_dense_18418, __frontier_18338_alt_18413, _G_stored_18424, _G_stored_18425, _G_stored_18439, _G_stored_18440, _G_stored_18454, _G_stored_18455, _G_stored_18469, _G_stored_18470, _frontier_18338, _frontier_alt_18349, _unvisited_alt_18365, _unvisited_in_dense_18368, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_18338_in_dense_18416)
                __frontier_18338_use_dense_18418 = glam_release!(__frontier_18338_use_dense_18418, glam_args)
            else
                _unvisited_use_dense_18370 = glam_release!(_unvisited_use_dense_18370, glam_args)
                ___frontier_18338_alt_18413_size_18434 = glam_size(__frontier_18338_alt_18413, 0)
                ___frontier_18338_alt_18413_size_18435 = glam_size(__frontier_18338_alt_18413, 1)
                __frontier_alt_18349_stored_18436 = glam_nnz(_frontier_alt_18349, __frontier_alt_18349_nnz_count_18353, 0)
                __unvisited_alt_18365_stored_18437 = glam_dimension_size(_unvisited_alt_18365, 0)
                __frontier_alt_18349_stored_18438 = glam_nnz(_frontier_alt_18349, __frontier_alt_18349_nnz_count_18353, 1)
                __unvisited_alt_18365_stored_18441 = glam_dimension_size(_unvisited_alt_18365, 1)
                __frontier_18338_est_18442 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                __frontier_18338_use_dense_18433 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_18338_alt_18413, __frontier_18338_use_dense_18433, _G_stored_18424, _G_stored_18425, _G_stored_18439, _G_stored_18440, _G_stored_18454, _G_stored_18455, _G_stored_18469, _G_stored_18470, _frontier_18338, _frontier_alt_18349, _unvisited_alt_18365, _unvisited_in_dense_18368, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_4d8cd514e06c47c1b2949f9d75f419c6(__frontier_alt_18349_stored_18436, __unvisited_alt_18365_stored_18437, __frontier_alt_18349_stored_18438, _G_stored_18439, _G_stored_18440, __unvisited_alt_18365_stored_18441, ___frontier_18338_alt_18413_size_18434, ___frontier_18338_alt_18413_size_18435, __frontier_18338_alt_18413, _G_stored_18424, _G_stored_18425, _G_stored_18454, _G_stored_18455, _G_stored_18469, _G_stored_18470, _frontier_18338, _frontier_alt_18349, _unvisited_alt_18365, _unvisited_in_dense_18368, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_18338_est_18442, __frontier_18338_use_dense_18433)
                ___frontier_18338_alt_18413_size_18434 = glam_release!(___frontier_18338_alt_18413_size_18434, glam_args)
                ___frontier_18338_alt_18413_size_18435 = glam_release!(___frontier_18338_alt_18413_size_18435, glam_args)
                __frontier_18338_est_18442 = glam_release!(__frontier_18338_est_18442, glam_args)
                __frontier_alt_18349_stored_18436 = glam_release!(__frontier_alt_18349_stored_18436, glam_args)
                __frontier_alt_18349_stored_18438 = glam_release!(__frontier_alt_18349_stored_18438, glam_args)
                __unvisited_alt_18365_stored_18437 = glam_release!(__unvisited_alt_18365_stored_18437, glam_args)
                __unvisited_alt_18365_stored_18441 = glam_release!(__unvisited_alt_18365_stored_18441, glam_args)
                if __frontier_18338_use_dense_18433[]
                    ___frontier_18338_alt_18413_nnz_count_18417 = glam_release!(___frontier_18338_alt_18413_nnz_count_18417, glam_args)
                    __frontier_18338_alt_18413 = glam_release!(__frontier_18338_alt_18413, glam_args)
                    __frontier_18338_alt_18413 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_frontier_alt_18349, 0), finch_size(G, 1), ))
                    ___frontier_18338_alt_18413_nnz_count_18417 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    ____frontier_18338_alt_18413_nnz_count_18417_local_20459 = Finch.Scalar{0, Int64}(0)
                    (__frontier_18338_alt_18413, _G_stored_18424, _G_stored_18425, _G_stored_18439, _G_stored_18440, _G_stored_18454, _G_stored_18455, _G_stored_18469, _G_stored_18470, _frontier_18338, _frontier_alt_18349, _unvisited_alt_18365, _unvisited_in_dense_18368, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ___frontier_18338_alt_18413_nnz_count_18417, ) = kernel_c0e55c13f5f5486ba6633ac912ae7588(_frontier_alt_18349, G, _unvisited_alt_18365, _G_stored_18424, _G_stored_18425, _G_stored_18439, _G_stored_18440, _G_stored_18454, _G_stored_18455, _G_stored_18469, _G_stored_18470, _frontier_18338, _unvisited_in_dense_18368, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_18338_alt_18413, ___frontier_18338_alt_18413_nnz_count_18417, ____frontier_18338_alt_18413_nnz_count_18417_local_20459, finch_size(_frontier_alt_18349, 0), finch_size(_frontier_alt_18349, 1), finch_size(G, 1))
                    ____frontier_18338_alt_18413_nnz_count_18417_local_20459 = glam_release!(____frontier_18338_alt_18413_nnz_count_18417_local_20459, glam_args)
                    __frontier_18338_use_dense_18433 = glam_release!(__frontier_18338_use_dense_18433, glam_args)
                    ___frontier_18338_alt_18413_stored_18443 = glam_nnz(__frontier_18338_alt_18413, ___frontier_18338_alt_18413_nnz_count_18417, 0)
                    ___frontier_18338_alt_18413_stored_18444 = glam_nnz(__frontier_18338_alt_18413, ___frontier_18338_alt_18413_nnz_count_18417, 1)
                    ___frontier_18338_alt_18413_size_18445 = glam_size(__frontier_18338_alt_18413, 0)
                    ___frontier_18338_alt_18413_size_18446 = glam_size(__frontier_18338_alt_18413, 1)
                    __frontier_18338_use_dense_18433 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __frontier_18338_to_sparse_18447 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__frontier_18338_alt_18413, __frontier_18338_to_sparse_18447, __frontier_18338_use_dense_18433, _G_stored_18424, _G_stored_18425, _G_stored_18439, _G_stored_18440, _G_stored_18454, _G_stored_18455, _G_stored_18469, _G_stored_18470, _frontier_18338, _frontier_alt_18349, _unvisited_alt_18365, _unvisited_in_dense_18368, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_74441285443040c5874489f6ece96adf(___frontier_18338_alt_18413_stored_18443, ___frontier_18338_alt_18413_stored_18444, ___frontier_18338_alt_18413_size_18445, ___frontier_18338_alt_18413_size_18446, __frontier_18338_alt_18413, _G_stored_18424, _G_stored_18425, _G_stored_18439, _G_stored_18440, _G_stored_18454, _G_stored_18455, _G_stored_18469, _G_stored_18470, _frontier_18338, _frontier_alt_18349, _unvisited_alt_18365, _unvisited_in_dense_18368, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_18338_use_dense_18433, __frontier_18338_to_sparse_18447)
                    ___frontier_18338_alt_18413_size_18445 = glam_release!(___frontier_18338_alt_18413_size_18445, glam_args)
                    ___frontier_18338_alt_18413_size_18446 = glam_release!(___frontier_18338_alt_18413_size_18446, glam_args)
                    ___frontier_18338_alt_18413_stored_18443 = glam_release!(___frontier_18338_alt_18413_stored_18443, glam_args)
                    ___frontier_18338_alt_18413_stored_18444 = glam_release!(___frontier_18338_alt_18413_stored_18444, glam_args)
                    if __frontier_18338_to_sparse_18447[]
                        __frontier_18338_to_sparse_18447 = glam_release!(__frontier_18338_to_sparse_18447, glam_args)
                        _frontier_18338 = glam_release!(_frontier_18338, glam_args)
                        _frontier_18338 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_18338_alt_18413, 0), finch_size(__frontier_18338_alt_18413, 1), ))
                        (__frontier_18338_alt_18413, __frontier_18338_use_dense_18433, _G_stored_18424, _G_stored_18425, _G_stored_18439, _G_stored_18440, _G_stored_18454, _G_stored_18455, _G_stored_18469, _G_stored_18470, _frontier_18338, _frontier_alt_18349, _unvisited_alt_18365, _unvisited_in_dense_18368, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_0032e8882b944539b78d5f9aee862743(__frontier_18338_alt_18413, __frontier_18338_use_dense_18433, _G_stored_18424, _G_stored_18425, _G_stored_18439, _G_stored_18440, _G_stored_18454, _G_stored_18455, _G_stored_18469, _G_stored_18470, _frontier_alt_18349, _unvisited_alt_18365, _unvisited_in_dense_18368, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_18338, finch_size(__frontier_18338_alt_18413, 0), finch_size(__frontier_18338_alt_18413, 1))
                    else
                        __frontier_18338_to_sparse_18447 = glam_release!(__frontier_18338_to_sparse_18447, glam_args)
                    end
                else
                    _frontier_18338 = glam_release!(_frontier_18338, glam_args)
                    _frontier_18338 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_frontier_alt_18349, 0), finch_size(G, 1), ))
                    (__frontier_18338_alt_18413, __frontier_18338_use_dense_18433, _G_stored_18424, _G_stored_18425, _G_stored_18439, _G_stored_18440, _G_stored_18454, _G_stored_18455, _G_stored_18469, _G_stored_18470, _frontier_18338, _frontier_alt_18349, _unvisited_alt_18365, _unvisited_in_dense_18368, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_7d7a40a97f8a4e6f80a4026211a933b6(_frontier_alt_18349, G, _unvisited_alt_18365, __frontier_18338_alt_18413, __frontier_18338_use_dense_18433, _G_stored_18424, _G_stored_18425, _G_stored_18439, _G_stored_18440, _G_stored_18454, _G_stored_18455, _G_stored_18469, _G_stored_18470, _unvisited_in_dense_18368, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_18338, finch_size(_frontier_alt_18349, 0), finch_size(_frontier_alt_18349, 1), finch_size(G, 1))
                end
                __frontier_18338_in_dense_18416 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_18338_alt_18413, __frontier_18338_in_dense_18416, _G_stored_18424, _G_stored_18425, _G_stored_18439, _G_stored_18440, _G_stored_18454, _G_stored_18455, _G_stored_18469, _G_stored_18470, _frontier_18338, _frontier_alt_18349, _unvisited_alt_18365, _unvisited_in_dense_18368, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_20825f1d6df64d2895411e86b8c7b8f1(__frontier_18338_use_dense_18433, __frontier_18338_alt_18413, _G_stored_18424, _G_stored_18425, _G_stored_18439, _G_stored_18440, _G_stored_18454, _G_stored_18455, _G_stored_18469, _G_stored_18470, _frontier_18338, _frontier_alt_18349, _unvisited_alt_18365, _unvisited_in_dense_18368, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_18338_in_dense_18416)
                __frontier_18338_use_dense_18433 = glam_release!(__frontier_18338_use_dense_18433, glam_args)
            end
        else
            _frontier_in_dense_18352 = glam_release!(_frontier_in_dense_18352, glam_args)
            _init_arg_18345 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            __init_arg_18345_local_18968 = Finch.Scalar{0, Int64}(0)
            (__frontier_18338_alt_18413, _G_stored_18424, _G_stored_18425, _G_stored_18439, _G_stored_18440, _G_stored_18454, _G_stored_18455, _G_stored_18469, _G_stored_18470, _frontier_18338, _frontier_alt_18349, _unvisited_alt_18365, _unvisited_in_dense_18368, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_9dfb509d830944db902805f58522b90c(paths, frontier, d, H, __frontier_18338_alt_18413, _G_stored_18424, _G_stored_18425, _G_stored_18439, _G_stored_18440, _G_stored_18454, _G_stored_18455, _G_stored_18469, _G_stored_18470, _frontier_18338, _frontier_alt_18349, _unvisited_alt_18365, _unvisited_in_dense_18368, G, W, bc_update, nS0, unvisited, upd, _init_arg_18345, __init_arg_18345_local_18968, finch_size(paths, 0), finch_size(paths, 1))
            __init_arg_18345_local_18968 = glam_release!(__init_arg_18345_local_18968, glam_args)
            _init_arg_18345 = glam_release!(_init_arg_18345, glam_args)
            if _unvisited_in_dense_18368[]
                _unvisited_in_dense_18368 = glam_release!(_unvisited_in_dense_18368, glam_args)
                _unvisited_size_18392 = glam_size(unvisited, 0)
                _unvisited_size_18393 = glam_size(unvisited, 1)
                _unvisited_stored_18394 = glam_nnz(unvisited, _unvisited_nnz_count_18369, 0)
                _unvisited_stored_18395 = glam_nnz(unvisited, _unvisited_nnz_count_18369, 1)
                _unvisited_est_18396 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _unvisited_use_dense_18391 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_18338_alt_18413, _G_stored_18424, _G_stored_18425, _G_stored_18439, _G_stored_18440, _G_stored_18454, _G_stored_18455, _G_stored_18469, _G_stored_18470, _frontier_18338, _frontier_alt_18349, _unvisited_alt_18365, _unvisited_use_dense_18391, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_303e08bccf534c6c80c4252d66b87ef5(_unvisited_stored_18394, _unvisited_stored_18395, _unvisited_size_18392, _unvisited_size_18393, __frontier_18338_alt_18413, _G_stored_18424, _G_stored_18425, _G_stored_18439, _G_stored_18440, _G_stored_18454, _G_stored_18455, _G_stored_18469, _G_stored_18470, _frontier_18338, _frontier_alt_18349, _unvisited_alt_18365, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_est_18396, _unvisited_use_dense_18391)
                _unvisited_est_18396 = glam_release!(_unvisited_est_18396, glam_args)
                _unvisited_size_18392 = glam_release!(_unvisited_size_18392, glam_args)
                _unvisited_size_18393 = glam_release!(_unvisited_size_18393, glam_args)
                _unvisited_stored_18394 = glam_release!(_unvisited_stored_18394, glam_args)
                _unvisited_stored_18395 = glam_release!(_unvisited_stored_18395, glam_args)
                if _unvisited_use_dense_18391[]
                    _unvisited_nnz_delta_20925 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    __unvisited_nnz_delta_20925_local_21003 = Finch.Scalar{0, Int64}(0)
                    (__frontier_18338_alt_18413, _G_stored_18424, _G_stored_18425, _G_stored_18439, _G_stored_18440, _G_stored_18454, _G_stored_18455, _G_stored_18469, _G_stored_18470, _frontier_18338, _frontier_alt_18349, _unvisited_alt_18365, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_nnz_count_18369, ) = kernel_abaef773d6f54b70b46a99e5ea05663e(unvisited, frontier, __frontier_18338_alt_18413, _G_stored_18424, _G_stored_18425, _G_stored_18439, _G_stored_18440, _G_stored_18454, _G_stored_18455, _G_stored_18469, _G_stored_18470, _frontier_18338, _frontier_alt_18349, _unvisited_alt_18365, G, H, W, bc_update, d, nS0, paths, upd, _unvisited_nnz_count_18369, _unvisited_nnz_delta_20925, __unvisited_nnz_delta_20925_local_21003, finch_size(unvisited, 0), finch_size(unvisited, 1))
                    __unvisited_nnz_delta_20925_local_21003 = glam_release!(__unvisited_nnz_delta_20925_local_21003, glam_args)
                    _unvisited_nnz_delta_20925 = glam_release!(_unvisited_nnz_delta_20925, glam_args)
                    _unvisited_use_dense_18391 = glam_release!(_unvisited_use_dense_18391, glam_args)
                    _unvisited_stored_18397 = glam_nnz(unvisited, _unvisited_nnz_count_18369, 0)
                    _unvisited_stored_18398 = glam_nnz(unvisited, _unvisited_nnz_count_18369, 1)
                    _unvisited_size_18399 = glam_size(unvisited, 0)
                    _unvisited_size_18400 = glam_size(unvisited, 1)
                    _unvisited_use_dense_18391 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _unvisited_to_sparse_18401 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__frontier_18338_alt_18413, _G_stored_18424, _G_stored_18425, _G_stored_18439, _G_stored_18440, _G_stored_18454, _G_stored_18455, _G_stored_18469, _G_stored_18470, _frontier_18338, _frontier_alt_18349, _unvisited_alt_18365, _unvisited_to_sparse_18401, _unvisited_use_dense_18391, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_4498db7a544048ff9cd74f52a5249a56(_unvisited_stored_18397, _unvisited_stored_18398, _unvisited_size_18399, _unvisited_size_18400, __frontier_18338_alt_18413, _G_stored_18424, _G_stored_18425, _G_stored_18439, _G_stored_18440, _G_stored_18454, _G_stored_18455, _G_stored_18469, _G_stored_18470, _frontier_18338, _frontier_alt_18349, _unvisited_alt_18365, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_use_dense_18391, _unvisited_to_sparse_18401)
                    _unvisited_size_18399 = glam_release!(_unvisited_size_18399, glam_args)
                    _unvisited_size_18400 = glam_release!(_unvisited_size_18400, glam_args)
                    _unvisited_stored_18397 = glam_release!(_unvisited_stored_18397, glam_args)
                    _unvisited_stored_18398 = glam_release!(_unvisited_stored_18398, glam_args)
                    if _unvisited_to_sparse_18401[]
                        _unvisited_to_sparse_18401 = glam_release!(_unvisited_to_sparse_18401, glam_args)
                        _unvisited_alt_18365 = glam_release!(_unvisited_alt_18365, glam_args)
                        _unvisited_alt_18365 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(unvisited, 0), finch_size(unvisited, 1), ))
                        (__frontier_18338_alt_18413, _G_stored_18424, _G_stored_18425, _G_stored_18439, _G_stored_18440, _G_stored_18454, _G_stored_18455, _G_stored_18469, _G_stored_18470, _frontier_18338, _frontier_alt_18349, _unvisited_alt_18365, _unvisited_use_dense_18391, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_3cd67bddfbda4ce7b04d6374c69517ce(unvisited, __frontier_18338_alt_18413, _G_stored_18424, _G_stored_18425, _G_stored_18439, _G_stored_18440, _G_stored_18454, _G_stored_18455, _G_stored_18469, _G_stored_18470, _frontier_18338, _frontier_alt_18349, _unvisited_use_dense_18391, G, H, W, bc_update, d, frontier, nS0, paths, upd, _unvisited_alt_18365, finch_size(unvisited, 0), finch_size(unvisited, 1))
                    else
                        _unvisited_to_sparse_18401 = glam_release!(_unvisited_to_sparse_18401, glam_args)
                    end
                else
                    _unvisited_alt_18365 = glam_release!(_unvisited_alt_18365, glam_args)
                    _unvisited_alt_18365 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(unvisited, 0), finch_size(unvisited, 1), ))
                    (__frontier_18338_alt_18413, _G_stored_18424, _G_stored_18425, _G_stored_18439, _G_stored_18440, _G_stored_18454, _G_stored_18455, _G_stored_18469, _G_stored_18470, _frontier_18338, _frontier_alt_18349, _unvisited_alt_18365, _unvisited_use_dense_18391, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_094ba969a7cc4ab9bc0999e25d46965d(unvisited, frontier, __frontier_18338_alt_18413, _G_stored_18424, _G_stored_18425, _G_stored_18439, _G_stored_18440, _G_stored_18454, _G_stored_18455, _G_stored_18469, _G_stored_18470, _frontier_18338, _frontier_alt_18349, _unvisited_use_dense_18391, G, H, W, bc_update, d, nS0, paths, upd, _unvisited_alt_18365, finch_size(unvisited, 0), finch_size(unvisited, 1))
                end
            else
                _unvisited_in_dense_18368 = glam_release!(_unvisited_in_dense_18368, glam_args)
                _unvisited_size_18402 = glam_size(unvisited, 0)
                _unvisited_size_18403 = glam_size(unvisited, 1)
                __unvisited_alt_18365_stored_18404 = glam_dimension_size(_unvisited_alt_18365, 0)
                __unvisited_alt_18365_stored_18405 = glam_dimension_size(_unvisited_alt_18365, 1)
                _unvisited_est_18406 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _unvisited_use_dense_18391 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_18338_alt_18413, _G_stored_18424, _G_stored_18425, _G_stored_18439, _G_stored_18440, _G_stored_18454, _G_stored_18455, _G_stored_18469, _G_stored_18470, _frontier_18338, _frontier_alt_18349, _unvisited_alt_18365, _unvisited_use_dense_18391, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_303e08bccf534c6c80c4252d66b87ef5(__unvisited_alt_18365_stored_18404, __unvisited_alt_18365_stored_18405, _unvisited_size_18402, _unvisited_size_18403, __frontier_18338_alt_18413, _G_stored_18424, _G_stored_18425, _G_stored_18439, _G_stored_18440, _G_stored_18454, _G_stored_18455, _G_stored_18469, _G_stored_18470, _frontier_18338, _frontier_alt_18349, _unvisited_alt_18365, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_est_18406, _unvisited_use_dense_18391)
                __unvisited_alt_18365_stored_18404 = glam_release!(__unvisited_alt_18365_stored_18404, glam_args)
                __unvisited_alt_18365_stored_18405 = glam_release!(__unvisited_alt_18365_stored_18405, glam_args)
                _unvisited_est_18406 = glam_release!(_unvisited_est_18406, glam_args)
                _unvisited_size_18402 = glam_release!(_unvisited_size_18402, glam_args)
                _unvisited_size_18403 = glam_release!(_unvisited_size_18403, glam_args)
                if _unvisited_use_dense_18391[]
                    _unvisited_nnz_count_18369 = glam_release!(_unvisited_nnz_count_18369, glam_args)
                    unvisited = glam_release!(unvisited, glam_args)
                    unvisited = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_unvisited_alt_18365, 0), finch_size(_unvisited_alt_18365, 1), ))
                    _unvisited_nnz_count_18369 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    __unvisited_nnz_count_18369_local_21387 = Finch.Scalar{0, Int64}(0)
                    (__frontier_18338_alt_18413, _G_stored_18424, _G_stored_18425, _G_stored_18439, _G_stored_18440, _G_stored_18454, _G_stored_18455, _G_stored_18469, _G_stored_18470, _frontier_18338, _frontier_alt_18349, _unvisited_alt_18365, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_nnz_count_18369, ) = kernel_e360decbdae64073bdd477751a1e7339(_unvisited_alt_18365, frontier, __frontier_18338_alt_18413, _G_stored_18424, _G_stored_18425, _G_stored_18439, _G_stored_18440, _G_stored_18454, _G_stored_18455, _G_stored_18469, _G_stored_18470, _frontier_18338, _frontier_alt_18349, G, H, W, bc_update, d, nS0, paths, upd, unvisited, _unvisited_nnz_count_18369, __unvisited_nnz_count_18369_local_21387, finch_size(_unvisited_alt_18365, 0), finch_size(_unvisited_alt_18365, 1))
                    __unvisited_nnz_count_18369_local_21387 = glam_release!(__unvisited_nnz_count_18369_local_21387, glam_args)
                    _unvisited_use_dense_18391 = glam_release!(_unvisited_use_dense_18391, glam_args)
                    _unvisited_stored_18407 = glam_nnz(unvisited, _unvisited_nnz_count_18369, 0)
                    _unvisited_stored_18408 = glam_nnz(unvisited, _unvisited_nnz_count_18369, 1)
                    _unvisited_size_18409 = glam_size(unvisited, 0)
                    _unvisited_size_18410 = glam_size(unvisited, 1)
                    _unvisited_use_dense_18391 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _unvisited_to_sparse_18411 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__frontier_18338_alt_18413, _G_stored_18424, _G_stored_18425, _G_stored_18439, _G_stored_18440, _G_stored_18454, _G_stored_18455, _G_stored_18469, _G_stored_18470, _frontier_18338, _frontier_alt_18349, _unvisited_alt_18365, _unvisited_to_sparse_18411, _unvisited_use_dense_18391, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_4498db7a544048ff9cd74f52a5249a56(_unvisited_stored_18407, _unvisited_stored_18408, _unvisited_size_18409, _unvisited_size_18410, __frontier_18338_alt_18413, _G_stored_18424, _G_stored_18425, _G_stored_18439, _G_stored_18440, _G_stored_18454, _G_stored_18455, _G_stored_18469, _G_stored_18470, _frontier_18338, _frontier_alt_18349, _unvisited_alt_18365, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_use_dense_18391, _unvisited_to_sparse_18411)
                    _unvisited_size_18409 = glam_release!(_unvisited_size_18409, glam_args)
                    _unvisited_size_18410 = glam_release!(_unvisited_size_18410, glam_args)
                    _unvisited_stored_18407 = glam_release!(_unvisited_stored_18407, glam_args)
                    _unvisited_stored_18408 = glam_release!(_unvisited_stored_18408, glam_args)
                    if _unvisited_to_sparse_18411[]
                        _unvisited_to_sparse_18411 = glam_release!(_unvisited_to_sparse_18411, glam_args)
                        _unvisited_alt_18365 = glam_release!(_unvisited_alt_18365, glam_args)
                        _unvisited_alt_18365 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(unvisited, 0), finch_size(unvisited, 1), ))
                        (__frontier_18338_alt_18413, _G_stored_18424, _G_stored_18425, _G_stored_18439, _G_stored_18440, _G_stored_18454, _G_stored_18455, _G_stored_18469, _G_stored_18470, _frontier_18338, _frontier_alt_18349, _unvisited_alt_18365, _unvisited_use_dense_18391, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_3cd67bddfbda4ce7b04d6374c69517ce(unvisited, __frontier_18338_alt_18413, _G_stored_18424, _G_stored_18425, _G_stored_18439, _G_stored_18440, _G_stored_18454, _G_stored_18455, _G_stored_18469, _G_stored_18470, _frontier_18338, _frontier_alt_18349, _unvisited_use_dense_18391, G, H, W, bc_update, d, frontier, nS0, paths, upd, _unvisited_alt_18365, finch_size(unvisited, 0), finch_size(unvisited, 1))
                    else
                        _unvisited_to_sparse_18411 = glam_release!(_unvisited_to_sparse_18411, glam_args)
                    end
                else
                    (__frontier_18338_alt_18413, _G_stored_18424, _G_stored_18425, _G_stored_18439, _G_stored_18440, _G_stored_18454, _G_stored_18455, _G_stored_18469, _G_stored_18470, _frontier_18338, _frontier_alt_18349, _unvisited_alt_18365, _unvisited_use_dense_18391, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_53e45d2079e54d86baf20be9ad04e66d(_unvisited_alt_18365, frontier, __frontier_18338_alt_18413, _G_stored_18424, _G_stored_18425, _G_stored_18439, _G_stored_18440, _G_stored_18454, _G_stored_18455, _G_stored_18469, _G_stored_18470, _frontier_18338, _frontier_alt_18349, _unvisited_use_dense_18391, G, H, W, bc_update, d, nS0, paths, unvisited, upd, finch_size(_unvisited_alt_18365, 0), finch_size(_unvisited_alt_18365, 1))
                end
            end
            _unvisited_in_dense_18368 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__frontier_18338_alt_18413, _G_stored_18424, _G_stored_18425, _G_stored_18439, _G_stored_18440, _G_stored_18454, _G_stored_18455, _G_stored_18469, _G_stored_18470, _frontier_18338, _frontier_alt_18349, _unvisited_alt_18365, _unvisited_in_dense_18368, _unvisited_use_dense_18391, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_9d1a25756475423fa923e7795334c1fb(_unvisited_use_dense_18391, __frontier_18338_alt_18413, _G_stored_18424, _G_stored_18425, _G_stored_18439, _G_stored_18440, _G_stored_18454, _G_stored_18455, _G_stored_18469, _G_stored_18470, _frontier_18338, _frontier_alt_18349, _unvisited_alt_18365, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_in_dense_18368)
            if _unvisited_use_dense_18391[]
                _unvisited_use_dense_18391 = glam_release!(_unvisited_use_dense_18391, glam_args)
                ___frontier_18338_alt_18413_size_18449 = glam_size(__frontier_18338_alt_18413, 0)
                ___frontier_18338_alt_18413_size_18450 = glam_size(__frontier_18338_alt_18413, 1)
                _frontier_stored_18451 = glam_dimension_size(frontier, 0)
                _unvisited_stored_18452 = glam_nnz(unvisited, _unvisited_nnz_count_18369, 0)
                _frontier_stored_18453 = glam_dimension_size(frontier, 1)
                _unvisited_stored_18456 = glam_nnz(unvisited, _unvisited_nnz_count_18369, 1)
                __frontier_18338_est_18457 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                __frontier_18338_use_dense_18448 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_18338_alt_18413, __frontier_18338_use_dense_18448, _G_stored_18424, _G_stored_18425, _G_stored_18439, _G_stored_18440, _G_stored_18454, _G_stored_18455, _G_stored_18469, _G_stored_18470, _frontier_18338, _frontier_alt_18349, _unvisited_alt_18365, _unvisited_in_dense_18368, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_aa553822154b4b768401108abc069d4f(_frontier_stored_18451, _unvisited_stored_18452, _frontier_stored_18453, _G_stored_18454, _G_stored_18455, _unvisited_stored_18456, ___frontier_18338_alt_18413_size_18449, ___frontier_18338_alt_18413_size_18450, __frontier_18338_alt_18413, _G_stored_18424, _G_stored_18425, _G_stored_18439, _G_stored_18440, _G_stored_18469, _G_stored_18470, _frontier_18338, _frontier_alt_18349, _unvisited_alt_18365, _unvisited_in_dense_18368, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_18338_est_18457, __frontier_18338_use_dense_18448)
                ___frontier_18338_alt_18413_size_18449 = glam_release!(___frontier_18338_alt_18413_size_18449, glam_args)
                ___frontier_18338_alt_18413_size_18450 = glam_release!(___frontier_18338_alt_18413_size_18450, glam_args)
                __frontier_18338_est_18457 = glam_release!(__frontier_18338_est_18457, glam_args)
                _frontier_stored_18451 = glam_release!(_frontier_stored_18451, glam_args)
                _frontier_stored_18453 = glam_release!(_frontier_stored_18453, glam_args)
                _unvisited_stored_18452 = glam_release!(_unvisited_stored_18452, glam_args)
                _unvisited_stored_18456 = glam_release!(_unvisited_stored_18456, glam_args)
                if __frontier_18338_use_dense_18448[]
                    ___frontier_18338_alt_18413_nnz_count_18417 = glam_release!(___frontier_18338_alt_18413_nnz_count_18417, glam_args)
                    __frontier_18338_alt_18413 = glam_release!(__frontier_18338_alt_18413, glam_args)
                    __frontier_18338_alt_18413 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(frontier, 0), finch_size(G, 1), ))
                    ___frontier_18338_alt_18413_nnz_count_18417 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    ____frontier_18338_alt_18413_nnz_count_18417_local_21782 = Finch.Scalar{0, Int64}(0)
                    (__frontier_18338_alt_18413, _G_stored_18424, _G_stored_18425, _G_stored_18439, _G_stored_18440, _G_stored_18454, _G_stored_18455, _G_stored_18469, _G_stored_18470, _frontier_18338, _frontier_alt_18349, _unvisited_alt_18365, _unvisited_in_dense_18368, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ___frontier_18338_alt_18413_nnz_count_18417, ) = kernel_e55aeca77d974c2cba024b07a06fffac(frontier, G, unvisited, _G_stored_18424, _G_stored_18425, _G_stored_18439, _G_stored_18440, _G_stored_18454, _G_stored_18455, _G_stored_18469, _G_stored_18470, _frontier_18338, _frontier_alt_18349, _unvisited_alt_18365, _unvisited_in_dense_18368, H, W, bc_update, d, nS0, paths, upd, __frontier_18338_alt_18413, ___frontier_18338_alt_18413_nnz_count_18417, ____frontier_18338_alt_18413_nnz_count_18417_local_21782, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(G, 1))
                    ____frontier_18338_alt_18413_nnz_count_18417_local_21782 = glam_release!(____frontier_18338_alt_18413_nnz_count_18417_local_21782, glam_args)
                    __frontier_18338_use_dense_18448 = glam_release!(__frontier_18338_use_dense_18448, glam_args)
                    ___frontier_18338_alt_18413_stored_18458 = glam_nnz(__frontier_18338_alt_18413, ___frontier_18338_alt_18413_nnz_count_18417, 0)
                    ___frontier_18338_alt_18413_stored_18459 = glam_nnz(__frontier_18338_alt_18413, ___frontier_18338_alt_18413_nnz_count_18417, 1)
                    ___frontier_18338_alt_18413_size_18460 = glam_size(__frontier_18338_alt_18413, 0)
                    ___frontier_18338_alt_18413_size_18461 = glam_size(__frontier_18338_alt_18413, 1)
                    __frontier_18338_use_dense_18448 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __frontier_18338_to_sparse_18462 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__frontier_18338_alt_18413, __frontier_18338_to_sparse_18462, __frontier_18338_use_dense_18448, _G_stored_18424, _G_stored_18425, _G_stored_18439, _G_stored_18440, _G_stored_18454, _G_stored_18455, _G_stored_18469, _G_stored_18470, _frontier_18338, _frontier_alt_18349, _unvisited_alt_18365, _unvisited_in_dense_18368, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_74441285443040c5874489f6ece96adf(___frontier_18338_alt_18413_stored_18458, ___frontier_18338_alt_18413_stored_18459, ___frontier_18338_alt_18413_size_18460, ___frontier_18338_alt_18413_size_18461, __frontier_18338_alt_18413, _G_stored_18424, _G_stored_18425, _G_stored_18439, _G_stored_18440, _G_stored_18454, _G_stored_18455, _G_stored_18469, _G_stored_18470, _frontier_18338, _frontier_alt_18349, _unvisited_alt_18365, _unvisited_in_dense_18368, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_18338_use_dense_18448, __frontier_18338_to_sparse_18462)
                    ___frontier_18338_alt_18413_size_18460 = glam_release!(___frontier_18338_alt_18413_size_18460, glam_args)
                    ___frontier_18338_alt_18413_size_18461 = glam_release!(___frontier_18338_alt_18413_size_18461, glam_args)
                    ___frontier_18338_alt_18413_stored_18458 = glam_release!(___frontier_18338_alt_18413_stored_18458, glam_args)
                    ___frontier_18338_alt_18413_stored_18459 = glam_release!(___frontier_18338_alt_18413_stored_18459, glam_args)
                    if __frontier_18338_to_sparse_18462[]
                        __frontier_18338_to_sparse_18462 = glam_release!(__frontier_18338_to_sparse_18462, glam_args)
                        _frontier_18338 = glam_release!(_frontier_18338, glam_args)
                        _frontier_18338 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_18338_alt_18413, 0), finch_size(__frontier_18338_alt_18413, 1), ))
                        (__frontier_18338_alt_18413, __frontier_18338_use_dense_18448, _G_stored_18424, _G_stored_18425, _G_stored_18439, _G_stored_18440, _G_stored_18454, _G_stored_18455, _G_stored_18469, _G_stored_18470, _frontier_18338, _frontier_alt_18349, _unvisited_alt_18365, _unvisited_in_dense_18368, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_0032e8882b944539b78d5f9aee862743(__frontier_18338_alt_18413, __frontier_18338_use_dense_18448, _G_stored_18424, _G_stored_18425, _G_stored_18439, _G_stored_18440, _G_stored_18454, _G_stored_18455, _G_stored_18469, _G_stored_18470, _frontier_alt_18349, _unvisited_alt_18365, _unvisited_in_dense_18368, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_18338, finch_size(__frontier_18338_alt_18413, 0), finch_size(__frontier_18338_alt_18413, 1))
                    else
                        __frontier_18338_to_sparse_18462 = glam_release!(__frontier_18338_to_sparse_18462, glam_args)
                    end
                else
                    _frontier_18338 = glam_release!(_frontier_18338, glam_args)
                    _frontier_18338 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(frontier, 0), finch_size(G, 1), ))
                    (__frontier_18338_alt_18413, __frontier_18338_use_dense_18448, _G_stored_18424, _G_stored_18425, _G_stored_18439, _G_stored_18440, _G_stored_18454, _G_stored_18455, _G_stored_18469, _G_stored_18470, _frontier_18338, _frontier_alt_18349, _unvisited_alt_18365, _unvisited_in_dense_18368, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_4504c9955ce44b8d8513dd6309847061(frontier, G, unvisited, __frontier_18338_alt_18413, __frontier_18338_use_dense_18448, _G_stored_18424, _G_stored_18425, _G_stored_18439, _G_stored_18440, _G_stored_18454, _G_stored_18455, _G_stored_18469, _G_stored_18470, _frontier_alt_18349, _unvisited_alt_18365, _unvisited_in_dense_18368, H, W, bc_update, d, nS0, paths, upd, _frontier_18338, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(G, 1))
                end
                __frontier_18338_in_dense_18416 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_18338_alt_18413, __frontier_18338_in_dense_18416, _G_stored_18424, _G_stored_18425, _G_stored_18439, _G_stored_18440, _G_stored_18454, _G_stored_18455, _G_stored_18469, _G_stored_18470, _frontier_18338, _frontier_alt_18349, _unvisited_alt_18365, _unvisited_in_dense_18368, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_20825f1d6df64d2895411e86b8c7b8f1(__frontier_18338_use_dense_18448, __frontier_18338_alt_18413, _G_stored_18424, _G_stored_18425, _G_stored_18439, _G_stored_18440, _G_stored_18454, _G_stored_18455, _G_stored_18469, _G_stored_18470, _frontier_18338, _frontier_alt_18349, _unvisited_alt_18365, _unvisited_in_dense_18368, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_18338_in_dense_18416)
                __frontier_18338_use_dense_18448 = glam_release!(__frontier_18338_use_dense_18448, glam_args)
            else
                _unvisited_use_dense_18391 = glam_release!(_unvisited_use_dense_18391, glam_args)
                ___frontier_18338_alt_18413_size_18464 = glam_size(__frontier_18338_alt_18413, 0)
                ___frontier_18338_alt_18413_size_18465 = glam_size(__frontier_18338_alt_18413, 1)
                _frontier_stored_18466 = glam_dimension_size(frontier, 0)
                __unvisited_alt_18365_stored_18467 = glam_dimension_size(_unvisited_alt_18365, 0)
                _frontier_stored_18468 = glam_dimension_size(frontier, 1)
                __unvisited_alt_18365_stored_18471 = glam_dimension_size(_unvisited_alt_18365, 1)
                __frontier_18338_est_18472 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                __frontier_18338_use_dense_18463 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_18338_alt_18413, __frontier_18338_use_dense_18463, _G_stored_18424, _G_stored_18425, _G_stored_18439, _G_stored_18440, _G_stored_18454, _G_stored_18455, _G_stored_18469, _G_stored_18470, _frontier_18338, _frontier_alt_18349, _unvisited_alt_18365, _unvisited_in_dense_18368, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_f0b1436ed4a34ec3b869cc02aa15a545(_frontier_stored_18466, __unvisited_alt_18365_stored_18467, _frontier_stored_18468, _G_stored_18469, _G_stored_18470, __unvisited_alt_18365_stored_18471, ___frontier_18338_alt_18413_size_18464, ___frontier_18338_alt_18413_size_18465, __frontier_18338_alt_18413, _G_stored_18424, _G_stored_18425, _G_stored_18439, _G_stored_18440, _G_stored_18454, _G_stored_18455, _frontier_18338, _frontier_alt_18349, _unvisited_alt_18365, _unvisited_in_dense_18368, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_18338_est_18472, __frontier_18338_use_dense_18463)
                ___frontier_18338_alt_18413_size_18464 = glam_release!(___frontier_18338_alt_18413_size_18464, glam_args)
                ___frontier_18338_alt_18413_size_18465 = glam_release!(___frontier_18338_alt_18413_size_18465, glam_args)
                __frontier_18338_est_18472 = glam_release!(__frontier_18338_est_18472, glam_args)
                __unvisited_alt_18365_stored_18467 = glam_release!(__unvisited_alt_18365_stored_18467, glam_args)
                __unvisited_alt_18365_stored_18471 = glam_release!(__unvisited_alt_18365_stored_18471, glam_args)
                _frontier_stored_18466 = glam_release!(_frontier_stored_18466, glam_args)
                _frontier_stored_18468 = glam_release!(_frontier_stored_18468, glam_args)
                if __frontier_18338_use_dense_18463[]
                    ___frontier_18338_alt_18413_nnz_count_18417 = glam_release!(___frontier_18338_alt_18413_nnz_count_18417, glam_args)
                    __frontier_18338_alt_18413 = glam_release!(__frontier_18338_alt_18413, glam_args)
                    __frontier_18338_alt_18413 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(frontier, 0), finch_size(G, 1), ))
                    ___frontier_18338_alt_18413_nnz_count_18417 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    ____frontier_18338_alt_18413_nnz_count_18417_local_22259 = Finch.Scalar{0, Int64}(0)
                    (__frontier_18338_alt_18413, _G_stored_18424, _G_stored_18425, _G_stored_18439, _G_stored_18440, _G_stored_18454, _G_stored_18455, _G_stored_18469, _G_stored_18470, _frontier_18338, _frontier_alt_18349, _unvisited_alt_18365, _unvisited_in_dense_18368, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ___frontier_18338_alt_18413_nnz_count_18417, ) = kernel_163f2ad9c6a34a808dfac57e95389605(frontier, G, _unvisited_alt_18365, _G_stored_18424, _G_stored_18425, _G_stored_18439, _G_stored_18440, _G_stored_18454, _G_stored_18455, _G_stored_18469, _G_stored_18470, _frontier_18338, _frontier_alt_18349, _unvisited_in_dense_18368, H, W, bc_update, d, nS0, paths, unvisited, upd, __frontier_18338_alt_18413, ___frontier_18338_alt_18413_nnz_count_18417, ____frontier_18338_alt_18413_nnz_count_18417_local_22259, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(G, 1))
                    ____frontier_18338_alt_18413_nnz_count_18417_local_22259 = glam_release!(____frontier_18338_alt_18413_nnz_count_18417_local_22259, glam_args)
                    __frontier_18338_use_dense_18463 = glam_release!(__frontier_18338_use_dense_18463, glam_args)
                    ___frontier_18338_alt_18413_stored_18473 = glam_nnz(__frontier_18338_alt_18413, ___frontier_18338_alt_18413_nnz_count_18417, 0)
                    ___frontier_18338_alt_18413_stored_18474 = glam_nnz(__frontier_18338_alt_18413, ___frontier_18338_alt_18413_nnz_count_18417, 1)
                    ___frontier_18338_alt_18413_size_18475 = glam_size(__frontier_18338_alt_18413, 0)
                    ___frontier_18338_alt_18413_size_18476 = glam_size(__frontier_18338_alt_18413, 1)
                    __frontier_18338_use_dense_18463 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __frontier_18338_to_sparse_18477 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__frontier_18338_alt_18413, __frontier_18338_to_sparse_18477, __frontier_18338_use_dense_18463, _G_stored_18424, _G_stored_18425, _G_stored_18439, _G_stored_18440, _G_stored_18454, _G_stored_18455, _G_stored_18469, _G_stored_18470, _frontier_18338, _frontier_alt_18349, _unvisited_alt_18365, _unvisited_in_dense_18368, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_74441285443040c5874489f6ece96adf(___frontier_18338_alt_18413_stored_18473, ___frontier_18338_alt_18413_stored_18474, ___frontier_18338_alt_18413_size_18475, ___frontier_18338_alt_18413_size_18476, __frontier_18338_alt_18413, _G_stored_18424, _G_stored_18425, _G_stored_18439, _G_stored_18440, _G_stored_18454, _G_stored_18455, _G_stored_18469, _G_stored_18470, _frontier_18338, _frontier_alt_18349, _unvisited_alt_18365, _unvisited_in_dense_18368, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_18338_use_dense_18463, __frontier_18338_to_sparse_18477)
                    ___frontier_18338_alt_18413_size_18475 = glam_release!(___frontier_18338_alt_18413_size_18475, glam_args)
                    ___frontier_18338_alt_18413_size_18476 = glam_release!(___frontier_18338_alt_18413_size_18476, glam_args)
                    ___frontier_18338_alt_18413_stored_18473 = glam_release!(___frontier_18338_alt_18413_stored_18473, glam_args)
                    ___frontier_18338_alt_18413_stored_18474 = glam_release!(___frontier_18338_alt_18413_stored_18474, glam_args)
                    if __frontier_18338_to_sparse_18477[]
                        __frontier_18338_to_sparse_18477 = glam_release!(__frontier_18338_to_sparse_18477, glam_args)
                        _frontier_18338 = glam_release!(_frontier_18338, glam_args)
                        _frontier_18338 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_18338_alt_18413, 0), finch_size(__frontier_18338_alt_18413, 1), ))
                        (__frontier_18338_alt_18413, __frontier_18338_use_dense_18463, _G_stored_18424, _G_stored_18425, _G_stored_18439, _G_stored_18440, _G_stored_18454, _G_stored_18455, _G_stored_18469, _G_stored_18470, _frontier_18338, _frontier_alt_18349, _unvisited_alt_18365, _unvisited_in_dense_18368, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_0032e8882b944539b78d5f9aee862743(__frontier_18338_alt_18413, __frontier_18338_use_dense_18463, _G_stored_18424, _G_stored_18425, _G_stored_18439, _G_stored_18440, _G_stored_18454, _G_stored_18455, _G_stored_18469, _G_stored_18470, _frontier_alt_18349, _unvisited_alt_18365, _unvisited_in_dense_18368, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_18338, finch_size(__frontier_18338_alt_18413, 0), finch_size(__frontier_18338_alt_18413, 1))
                    else
                        __frontier_18338_to_sparse_18477 = glam_release!(__frontier_18338_to_sparse_18477, glam_args)
                    end
                else
                    _frontier_18338 = glam_release!(_frontier_18338, glam_args)
                    _frontier_18338 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(frontier, 0), finch_size(G, 1), ))
                    (__frontier_18338_alt_18413, __frontier_18338_use_dense_18463, _G_stored_18424, _G_stored_18425, _G_stored_18439, _G_stored_18440, _G_stored_18454, _G_stored_18455, _G_stored_18469, _G_stored_18470, _frontier_18338, _frontier_alt_18349, _unvisited_alt_18365, _unvisited_in_dense_18368, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_c405c170a0404f0ca931081876a509c8(frontier, G, _unvisited_alt_18365, __frontier_18338_alt_18413, __frontier_18338_use_dense_18463, _G_stored_18424, _G_stored_18425, _G_stored_18439, _G_stored_18440, _G_stored_18454, _G_stored_18455, _G_stored_18469, _G_stored_18470, _frontier_alt_18349, _unvisited_in_dense_18368, H, W, bc_update, d, nS0, paths, unvisited, upd, _frontier_18338, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(G, 1))
                end
                __frontier_18338_in_dense_18416 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_18338_alt_18413, __frontier_18338_in_dense_18416, _G_stored_18424, _G_stored_18425, _G_stored_18439, _G_stored_18440, _G_stored_18454, _G_stored_18455, _G_stored_18469, _G_stored_18470, _frontier_18338, _frontier_alt_18349, _unvisited_alt_18365, _unvisited_in_dense_18368, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_20825f1d6df64d2895411e86b8c7b8f1(__frontier_18338_use_dense_18463, __frontier_18338_alt_18413, _G_stored_18424, _G_stored_18425, _G_stored_18439, _G_stored_18440, _G_stored_18454, _G_stored_18455, _G_stored_18469, _G_stored_18470, _frontier_18338, _frontier_alt_18349, _unvisited_alt_18365, _unvisited_in_dense_18368, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_18338_in_dense_18416)
                __frontier_18338_use_dense_18463 = glam_release!(__frontier_18338_use_dense_18463, glam_args)
            end
        end
        __frontier_alt_18349_size_18355 = glam_size(_frontier_alt_18349, 0)
        __frontier_alt_18349_size_18356 = glam_size(_frontier_alt_18349, 1)
        if __frontier_18338_in_dense_18416[]
            __frontier_18338_stored_18357 = glam_nnz(__frontier_18338_alt_18413, ___frontier_18338_alt_18413_nnz_count_18417, 0)
            __frontier_18338_stored_18358 = glam_nnz(__frontier_18338_alt_18413, ___frontier_18338_alt_18413_nnz_count_18417, 1)
            _frontier_est_18359 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _frontier_use_dense_18354 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__frontier_18338_alt_18413, __frontier_18338_in_dense_18416, _G_stored_18424, _G_stored_18425, _G_stored_18439, _G_stored_18440, _G_stored_18454, _G_stored_18455, _G_stored_18469, _G_stored_18470, _frontier_18338, _frontier_alt_18349, _frontier_use_dense_18354, _unvisited_alt_18365, _unvisited_in_dense_18368, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_65e3759df5254b848b41626ffdaa9cd6(__frontier_18338_stored_18357, __frontier_18338_stored_18358, __frontier_alt_18349_size_18355, __frontier_alt_18349_size_18356, __frontier_18338_alt_18413, __frontier_18338_in_dense_18416, _G_stored_18424, _G_stored_18425, _G_stored_18439, _G_stored_18440, _G_stored_18454, _G_stored_18455, _G_stored_18469, _G_stored_18470, _frontier_18338, _frontier_alt_18349, _unvisited_alt_18365, _unvisited_in_dense_18368, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_est_18359, _frontier_use_dense_18354)
            __frontier_18338_stored_18357 = glam_release!(__frontier_18338_stored_18357, glam_args)
            __frontier_18338_stored_18358 = glam_release!(__frontier_18338_stored_18358, glam_args)
            __frontier_alt_18349_size_18355 = glam_release!(__frontier_alt_18349_size_18355, glam_args)
            __frontier_alt_18349_size_18356 = glam_release!(__frontier_alt_18349_size_18356, glam_args)
            _frontier_est_18359 = glam_release!(_frontier_est_18359, glam_args)
            if _frontier_use_dense_18354[]
                __frontier_alt_18349_nnz_count_18353 = glam_release!(__frontier_alt_18349_nnz_count_18353, glam_args)
                _frontier_alt_18349 = glam_release!(_frontier_alt_18349, glam_args)
                _frontier_alt_18349 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__frontier_18338_alt_18413, 0), finch_size(__frontier_18338_alt_18413, 1), ))
                __frontier_alt_18349_nnz_count_18353 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                ___frontier_alt_18349_nnz_count_18353_local_22810 = Finch.Scalar{0, Int64}(0)
                (__frontier_18338_alt_18413, __frontier_18338_in_dense_18416, _G_stored_18424, _G_stored_18425, _G_stored_18439, _G_stored_18440, _G_stored_18454, _G_stored_18455, _G_stored_18469, _G_stored_18470, _frontier_18338, _frontier_alt_18349, _unvisited_alt_18365, _unvisited_in_dense_18368, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_alt_18349_nnz_count_18353, ) = kernel_f1d8b1d1f4f64b35aab7eaaeace75e68(__frontier_18338_alt_18413, __frontier_18338_in_dense_18416, _G_stored_18424, _G_stored_18425, _G_stored_18439, _G_stored_18440, _G_stored_18454, _G_stored_18455, _G_stored_18469, _G_stored_18470, _frontier_18338, _unvisited_alt_18365, _unvisited_in_dense_18368, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_alt_18349, __frontier_alt_18349_nnz_count_18353, ___frontier_alt_18349_nnz_count_18353_local_22810, finch_size(__frontier_18338_alt_18413, 0), finch_size(__frontier_18338_alt_18413, 1))
                ___frontier_alt_18349_nnz_count_18353_local_22810 = glam_release!(___frontier_alt_18349_nnz_count_18353_local_22810, glam_args)
                _frontier_use_dense_18354 = glam_release!(_frontier_use_dense_18354, glam_args)
                __frontier_alt_18349_stored_18360 = glam_nnz(_frontier_alt_18349, __frontier_alt_18349_nnz_count_18353, 0)
                __frontier_alt_18349_stored_18361 = glam_nnz(_frontier_alt_18349, __frontier_alt_18349_nnz_count_18353, 1)
                __frontier_alt_18349_size_18362 = glam_size(_frontier_alt_18349, 0)
                __frontier_alt_18349_size_18363 = glam_size(_frontier_alt_18349, 1)
                _frontier_use_dense_18354 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _frontier_to_sparse_18364 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_18338_alt_18413, __frontier_18338_in_dense_18416, _G_stored_18424, _G_stored_18425, _G_stored_18439, _G_stored_18440, _G_stored_18454, _G_stored_18455, _G_stored_18469, _G_stored_18470, _frontier_18338, _frontier_alt_18349, _frontier_to_sparse_18364, _frontier_use_dense_18354, _unvisited_alt_18365, _unvisited_in_dense_18368, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_ddb2c9ed1c484a4ba508746aa64edf6b(__frontier_alt_18349_stored_18360, __frontier_alt_18349_stored_18361, __frontier_alt_18349_size_18362, __frontier_alt_18349_size_18363, __frontier_18338_alt_18413, __frontier_18338_in_dense_18416, _G_stored_18424, _G_stored_18425, _G_stored_18439, _G_stored_18440, _G_stored_18454, _G_stored_18455, _G_stored_18469, _G_stored_18470, _frontier_18338, _frontier_alt_18349, _unvisited_alt_18365, _unvisited_in_dense_18368, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_use_dense_18354, _frontier_to_sparse_18364)
                __frontier_alt_18349_size_18362 = glam_release!(__frontier_alt_18349_size_18362, glam_args)
                __frontier_alt_18349_size_18363 = glam_release!(__frontier_alt_18349_size_18363, glam_args)
                __frontier_alt_18349_stored_18360 = glam_release!(__frontier_alt_18349_stored_18360, glam_args)
                __frontier_alt_18349_stored_18361 = glam_release!(__frontier_alt_18349_stored_18361, glam_args)
                if _frontier_to_sparse_18364[]
                    _frontier_to_sparse_18364 = glam_release!(_frontier_to_sparse_18364, glam_args)
                    frontier = glam_release!(frontier, glam_args)
                    frontier = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_18338_alt_18413, 0), finch_size(__frontier_18338_alt_18413, 1), ))
                    (__frontier_18338_alt_18413, __frontier_18338_in_dense_18416, _G_stored_18424, _G_stored_18425, _G_stored_18439, _G_stored_18440, _G_stored_18454, _G_stored_18455, _G_stored_18469, _G_stored_18470, _frontier_18338, _frontier_alt_18349, _frontier_use_dense_18354, _unvisited_alt_18365, _unvisited_in_dense_18368, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_220ab979861346b48aaad5b95cf50c4e(__frontier_18338_alt_18413, __frontier_18338_in_dense_18416, _G_stored_18424, _G_stored_18425, _G_stored_18439, _G_stored_18440, _G_stored_18454, _G_stored_18455, _G_stored_18469, _G_stored_18470, _frontier_18338, _frontier_alt_18349, _frontier_use_dense_18354, _unvisited_alt_18365, _unvisited_in_dense_18368, G, H, W, bc_update, d, nS0, paths, unvisited, upd, frontier, finch_size(__frontier_18338_alt_18413, 0), finch_size(__frontier_18338_alt_18413, 1))
                else
                    _frontier_to_sparse_18364 = glam_release!(_frontier_to_sparse_18364, glam_args)
                end
            else
                frontier = glam_release!(frontier, glam_args)
                frontier = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_18338_alt_18413, 0), finch_size(__frontier_18338_alt_18413, 1), ))
                (__frontier_18338_alt_18413, __frontier_18338_in_dense_18416, _G_stored_18424, _G_stored_18425, _G_stored_18439, _G_stored_18440, _G_stored_18454, _G_stored_18455, _G_stored_18469, _G_stored_18470, _frontier_18338, _frontier_alt_18349, _frontier_use_dense_18354, _unvisited_alt_18365, _unvisited_in_dense_18368, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_220ab979861346b48aaad5b95cf50c4e(__frontier_18338_alt_18413, __frontier_18338_in_dense_18416, _G_stored_18424, _G_stored_18425, _G_stored_18439, _G_stored_18440, _G_stored_18454, _G_stored_18455, _G_stored_18469, _G_stored_18470, _frontier_18338, _frontier_alt_18349, _frontier_use_dense_18354, _unvisited_alt_18365, _unvisited_in_dense_18368, G, H, W, bc_update, d, nS0, paths, unvisited, upd, frontier, finch_size(__frontier_18338_alt_18413, 0), finch_size(__frontier_18338_alt_18413, 1))
            end
        else
            __frontier_18338_stored_18357 = glam_dimension_size(_frontier_18338, 0)
            __frontier_18338_stored_18358 = glam_dimension_size(_frontier_18338, 1)
            _frontier_est_18359 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _frontier_use_dense_18354 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__frontier_18338_alt_18413, __frontier_18338_in_dense_18416, _G_stored_18424, _G_stored_18425, _G_stored_18439, _G_stored_18440, _G_stored_18454, _G_stored_18455, _G_stored_18469, _G_stored_18470, _frontier_18338, _frontier_alt_18349, _frontier_use_dense_18354, _unvisited_alt_18365, _unvisited_in_dense_18368, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_65e3759df5254b848b41626ffdaa9cd6(__frontier_18338_stored_18357, __frontier_18338_stored_18358, __frontier_alt_18349_size_18355, __frontier_alt_18349_size_18356, __frontier_18338_alt_18413, __frontier_18338_in_dense_18416, _G_stored_18424, _G_stored_18425, _G_stored_18439, _G_stored_18440, _G_stored_18454, _G_stored_18455, _G_stored_18469, _G_stored_18470, _frontier_18338, _frontier_alt_18349, _unvisited_alt_18365, _unvisited_in_dense_18368, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_est_18359, _frontier_use_dense_18354)
            __frontier_18338_stored_18357 = glam_release!(__frontier_18338_stored_18357, glam_args)
            __frontier_18338_stored_18358 = glam_release!(__frontier_18338_stored_18358, glam_args)
            __frontier_alt_18349_size_18355 = glam_release!(__frontier_alt_18349_size_18355, glam_args)
            __frontier_alt_18349_size_18356 = glam_release!(__frontier_alt_18349_size_18356, glam_args)
            _frontier_est_18359 = glam_release!(_frontier_est_18359, glam_args)
            if _frontier_use_dense_18354[]
                __frontier_alt_18349_nnz_count_18353 = glam_release!(__frontier_alt_18349_nnz_count_18353, glam_args)
                _frontier_alt_18349 = glam_release!(_frontier_alt_18349, glam_args)
                _frontier_alt_18349 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_frontier_18338, 0), finch_size(_frontier_18338, 1), ))
                __frontier_alt_18349_nnz_count_18353 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                ___frontier_alt_18349_nnz_count_18353_local_23214 = Finch.Scalar{0, Int64}(0)
                (__frontier_18338_alt_18413, __frontier_18338_in_dense_18416, _G_stored_18424, _G_stored_18425, _G_stored_18439, _G_stored_18440, _G_stored_18454, _G_stored_18455, _G_stored_18469, _G_stored_18470, _frontier_18338, _frontier_alt_18349, _unvisited_alt_18365, _unvisited_in_dense_18368, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_alt_18349_nnz_count_18353, ) = kernel_0d2784a1a0054c52ba5df3d5c09b1919(_frontier_18338, __frontier_18338_alt_18413, __frontier_18338_in_dense_18416, _G_stored_18424, _G_stored_18425, _G_stored_18439, _G_stored_18440, _G_stored_18454, _G_stored_18455, _G_stored_18469, _G_stored_18470, _unvisited_alt_18365, _unvisited_in_dense_18368, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_alt_18349, __frontier_alt_18349_nnz_count_18353, ___frontier_alt_18349_nnz_count_18353_local_23214, finch_size(_frontier_18338, 0), finch_size(_frontier_18338, 1))
                ___frontier_alt_18349_nnz_count_18353_local_23214 = glam_release!(___frontier_alt_18349_nnz_count_18353_local_23214, glam_args)
                _frontier_use_dense_18354 = glam_release!(_frontier_use_dense_18354, glam_args)
                __frontier_alt_18349_stored_18360 = glam_nnz(_frontier_alt_18349, __frontier_alt_18349_nnz_count_18353, 0)
                __frontier_alt_18349_stored_18361 = glam_nnz(_frontier_alt_18349, __frontier_alt_18349_nnz_count_18353, 1)
                __frontier_alt_18349_size_18362 = glam_size(_frontier_alt_18349, 0)
                __frontier_alt_18349_size_18363 = glam_size(_frontier_alt_18349, 1)
                _frontier_use_dense_18354 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _frontier_to_sparse_18364 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_18338_alt_18413, __frontier_18338_in_dense_18416, _G_stored_18424, _G_stored_18425, _G_stored_18439, _G_stored_18440, _G_stored_18454, _G_stored_18455, _G_stored_18469, _G_stored_18470, _frontier_18338, _frontier_alt_18349, _frontier_to_sparse_18364, _frontier_use_dense_18354, _unvisited_alt_18365, _unvisited_in_dense_18368, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_ddb2c9ed1c484a4ba508746aa64edf6b(__frontier_alt_18349_stored_18360, __frontier_alt_18349_stored_18361, __frontier_alt_18349_size_18362, __frontier_alt_18349_size_18363, __frontier_18338_alt_18413, __frontier_18338_in_dense_18416, _G_stored_18424, _G_stored_18425, _G_stored_18439, _G_stored_18440, _G_stored_18454, _G_stored_18455, _G_stored_18469, _G_stored_18470, _frontier_18338, _frontier_alt_18349, _unvisited_alt_18365, _unvisited_in_dense_18368, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_use_dense_18354, _frontier_to_sparse_18364)
                __frontier_alt_18349_size_18362 = glam_release!(__frontier_alt_18349_size_18362, glam_args)
                __frontier_alt_18349_size_18363 = glam_release!(__frontier_alt_18349_size_18363, glam_args)
                __frontier_alt_18349_stored_18360 = glam_release!(__frontier_alt_18349_stored_18360, glam_args)
                __frontier_alt_18349_stored_18361 = glam_release!(__frontier_alt_18349_stored_18361, glam_args)
                if _frontier_to_sparse_18364[]
                    _frontier_to_sparse_18364 = glam_release!(_frontier_to_sparse_18364, glam_args)
                    frontier = glam_release!(frontier, glam_args)
                    frontier = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_frontier_alt_18349, 0), finch_size(_frontier_alt_18349, 1), ))
                    (__frontier_18338_alt_18413, __frontier_18338_in_dense_18416, _G_stored_18424, _G_stored_18425, _G_stored_18439, _G_stored_18440, _G_stored_18454, _G_stored_18455, _G_stored_18469, _G_stored_18470, _frontier_18338, _frontier_alt_18349, _frontier_use_dense_18354, _unvisited_alt_18365, _unvisited_in_dense_18368, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_ced31ff37bd44873ae6736ddb4dbd9e0(_frontier_alt_18349, __frontier_18338_alt_18413, __frontier_18338_in_dense_18416, _G_stored_18424, _G_stored_18425, _G_stored_18439, _G_stored_18440, _G_stored_18454, _G_stored_18455, _G_stored_18469, _G_stored_18470, _frontier_18338, _frontier_use_dense_18354, _unvisited_alt_18365, _unvisited_in_dense_18368, G, H, W, bc_update, d, nS0, paths, unvisited, upd, frontier, finch_size(_frontier_alt_18349, 0), finch_size(_frontier_alt_18349, 1))
                else
                    _frontier_to_sparse_18364 = glam_release!(_frontier_to_sparse_18364, glam_args)
                end
            else
                frontier = glam_release!(frontier, glam_args)
                frontier = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_frontier_18338, 0), finch_size(_frontier_18338, 1), ))
                (__frontier_18338_alt_18413, __frontier_18338_in_dense_18416, _G_stored_18424, _G_stored_18425, _G_stored_18439, _G_stored_18440, _G_stored_18454, _G_stored_18455, _G_stored_18469, _G_stored_18470, _frontier_18338, _frontier_alt_18349, _frontier_use_dense_18354, _unvisited_alt_18365, _unvisited_in_dense_18368, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_1b6a427791cb416e8dacdd05f6b9015f(_frontier_18338, __frontier_18338_alt_18413, __frontier_18338_in_dense_18416, _G_stored_18424, _G_stored_18425, _G_stored_18439, _G_stored_18440, _G_stored_18454, _G_stored_18455, _G_stored_18469, _G_stored_18470, _frontier_alt_18349, _frontier_use_dense_18354, _unvisited_alt_18365, _unvisited_in_dense_18368, G, H, W, bc_update, d, nS0, paths, unvisited, upd, frontier, finch_size(_frontier_18338, 0), finch_size(_frontier_18338, 1))
            end
        end
        _frontier_in_dense_18352 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (__frontier_18338_alt_18413, __frontier_18338_in_dense_18416, _G_stored_18424, _G_stored_18425, _G_stored_18439, _G_stored_18440, _G_stored_18454, _G_stored_18455, _G_stored_18469, _G_stored_18470, _frontier_18338, _frontier_alt_18349, _frontier_in_dense_18352, _frontier_use_dense_18354, _unvisited_alt_18365, _unvisited_in_dense_18368, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_6a3056bba0bb443ea4e86f6cce077708(_frontier_use_dense_18354, __frontier_18338_alt_18413, __frontier_18338_in_dense_18416, _G_stored_18424, _G_stored_18425, _G_stored_18439, _G_stored_18440, _G_stored_18454, _G_stored_18455, _G_stored_18469, _G_stored_18470, _frontier_18338, _frontier_alt_18349, _unvisited_alt_18365, _unvisited_in_dense_18368, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_in_dense_18352)
        if _frontier_use_dense_18354[]
            _frontier_use_dense_18354 = glam_release!(_frontier_use_dense_18354, glam_args)
            nonempty = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            _nonempty_local_23535 = Finch.Scalar{false, Bool}(false)
            (__frontier_18338_alt_18413, __frontier_18338_in_dense_18416, _G_stored_18424, _G_stored_18425, _G_stored_18439, _G_stored_18440, _G_stored_18454, _G_stored_18455, _G_stored_18469, _G_stored_18470, _frontier_18338, _frontier_alt_18349, _frontier_in_dense_18352, _unvisited_alt_18365, _unvisited_in_dense_18368, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, ) = kernel_e3dc2e3976ef490db4182fe0f2ff794f(_frontier_alt_18349, __frontier_18338_alt_18413, __frontier_18338_in_dense_18416, _G_stored_18424, _G_stored_18425, _G_stored_18439, _G_stored_18440, _G_stored_18454, _G_stored_18455, _G_stored_18469, _G_stored_18470, _frontier_18338, _frontier_in_dense_18352, _unvisited_alt_18365, _unvisited_in_dense_18368, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, nonempty, _nonempty_local_23535, finch_size(_frontier_alt_18349, 0), finch_size(_frontier_alt_18349, 1))
            _nonempty_local_23535 = glam_release!(_nonempty_local_23535, glam_args)
        else
            _frontier_use_dense_18354 = glam_release!(_frontier_use_dense_18354, glam_args)
            nonempty = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            _nonempty_local_23617 = Finch.Scalar{false, Bool}(false)
            (__frontier_18338_alt_18413, __frontier_18338_in_dense_18416, _G_stored_18424, _G_stored_18425, _G_stored_18439, _G_stored_18440, _G_stored_18454, _G_stored_18455, _G_stored_18469, _G_stored_18470, _frontier_18338, _frontier_alt_18349, _frontier_in_dense_18352, _unvisited_alt_18365, _unvisited_in_dense_18368, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, ) = kernel_5ff9c15d791d473b83560369eca8afa8(frontier, __frontier_18338_alt_18413, __frontier_18338_in_dense_18416, _G_stored_18424, _G_stored_18425, _G_stored_18439, _G_stored_18440, _G_stored_18454, _G_stored_18455, _G_stored_18469, _G_stored_18470, _frontier_18338, _frontier_alt_18349, _frontier_in_dense_18352, _unvisited_alt_18365, _unvisited_in_dense_18368, G, H, W, bc_update, d, nS0, paths, unvisited, upd, nonempty, _nonempty_local_23617, finch_size(frontier, 0), finch_size(frontier, 1))
            _nonempty_local_23617 = glam_release!(_nonempty_local_23617, glam_args)
        end
    end
    nonempty = glam_release!(nonempty, glam_args)
    ___frontier_18338_alt_18413_nnz_count_18417 = glam_release!(___frontier_18338_alt_18413_nnz_count_18417, glam_args)
    __frontier_18338_alt_18413 = glam_release!(__frontier_18338_alt_18413, glam_args)
    __frontier_alt_18349_nnz_count_18353 = glam_release!(__frontier_alt_18349_nnz_count_18353, glam_args)
    _G_stored_18424 = glam_release!(_G_stored_18424, glam_args)
    _G_stored_18425 = glam_release!(_G_stored_18425, glam_args)
    _G_stored_18439 = glam_release!(_G_stored_18439, glam_args)
    _G_stored_18440 = glam_release!(_G_stored_18440, glam_args)
    _G_stored_18454 = glam_release!(_G_stored_18454, glam_args)
    _G_stored_18455 = glam_release!(_G_stored_18455, glam_args)
    _G_stored_18469 = glam_release!(_G_stored_18469, glam_args)
    _G_stored_18470 = glam_release!(_G_stored_18470, glam_args)
    _frontier_18338 = glam_release!(_frontier_18338, glam_args)
    _frontier_alt_18349 = glam_release!(_frontier_alt_18349, glam_args)
    _unvisited_alt_18365 = glam_release!(_unvisited_alt_18365, glam_args)
    _unvisited_nnz_count_18369 = glam_release!(_unvisited_nnz_count_18369, glam_args)
    frontier = glam_release!(frontier, glam_args)
    unvisited = glam_release!(unvisited, glam_args)
    if _frontier_in_dense_18352[]
        _frontier_in_dense_18352 = glam_release!(_frontier_in_dense_18352, glam_args)
    else
        _frontier_in_dense_18352 = glam_release!(_frontier_in_dense_18352, glam_args)
    end
    _unvisited_in_alt_18412 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (__frontier_18338_in_dense_18416, _unvisited_in_alt_18412, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_05c23ac960bf476988ad1d06bd348aa6(_unvisited_in_dense_18368, __frontier_18338_in_dense_18416, G, H, W, bc_update, d, nS0, paths, upd, _unvisited_in_alt_18412)
    _unvisited_in_dense_18368 = glam_release!(_unvisited_in_dense_18368, glam_args)
    if _unvisited_in_alt_18412[]
        _unvisited_in_alt_18412 = glam_release!(_unvisited_in_alt_18412, glam_args)
    else
        _unvisited_in_alt_18412 = glam_release!(_unvisited_in_alt_18412, glam_args)
    end
    if __frontier_18338_in_dense_18416[]
        __frontier_18338_in_dense_18416 = glam_release!(__frontier_18338_in_dense_18416, glam_args)
    else
        __frontier_18338_in_dense_18416 = glam_release!(__frontier_18338_in_dense_18416, glam_args)
    end
    _condition_18346 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (_condition_18346, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_3c0b161e3de142839007e8d79404a60f(bc_update, d, G, H, W, nS0, paths, upd, _condition_18346, finch_size(bc_update, 0), finch_size(bc_update, 1))
    _init_arg_18479 = glam_size(W, 0)
    _init_arg_18480 = glam_size(W, 1)
    _W_alt_18478 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(_init_arg_18479[]) * Int(_init_arg_18480[]))), Int(_init_arg_18480[])), Int(_init_arg_18479[])))
    _init_arg_18479 = glam_release!(_init_arg_18479, glam_args)
    _init_arg_18480 = glam_release!(_init_arg_18480, glam_args)
    __W_alt_18478_nnz_count_18482 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
    __W_alt_18478_nnz_count_18482 = glam_release!(__W_alt_18478_nnz_count_18482, glam_args)
    _W_in_dense_18481 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (_W_alt_18478, _W_in_dense_18481, _condition_18346, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_0aba5db60bf8413badbcb1ea7a59f855(_W_alt_18478, _condition_18346, G, H, W, bc_update, d, nS0, paths, upd, _W_in_dense_18481)
    _init_arg_18495 = glam_size(upd, 0)
    _init_arg_18496 = glam_size(upd, 1)
    _upd_alt_18494 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(_init_arg_18495[]) * Int(_init_arg_18496[]))), Int(_init_arg_18496[])), Int(_init_arg_18495[])))
    _init_arg_18495 = glam_release!(_init_arg_18495, glam_args)
    _init_arg_18496 = glam_release!(_init_arg_18496, glam_args)
    __upd_alt_18494_nnz_count_18498 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
    __upd_alt_18494_nnz_count_18498 = glam_release!(__upd_alt_18494_nnz_count_18498, glam_args)
    _upd_in_dense_18497 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (_W_alt_18478, _W_in_dense_18481, _condition_18346, _upd_alt_18494, _upd_in_dense_18497, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_e45e712aee9c4eb8b4d9086b1fd808bb(_W_alt_18478, _W_in_dense_18481, _condition_18346, _upd_alt_18494, G, H, W, bc_update, d, nS0, paths, upd, _upd_in_dense_18497)
    while _condition_18346[]
        _condition_18346 = glam_release!(_condition_18346, glam_args)
        _H_size_18333 = glam_size(H, 1)
        _W_in_dense_18481 = glam_release!(_W_in_dense_18481, glam_args)
        _upd_in_dense_18497 = glam_release!(_upd_in_dense_18497, glam_args)
        _H_size_18334 = glam_size(H, 2)
        _H_slice_18332 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, fill(Bool(false), 0)), Int(_H_size_18334[]), Finch.PlusOneVector(zeros(Int64, Int(_H_size_18333[]) + 1)), Finch.PlusOneVector(Int64[])), Int(_H_size_18333[])))
        _init_arg_18347 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        __init_arg_18347_local_23817 = Finch.Scalar{0, Int64}(0)
        (_H_size_18333, _H_size_18334, _H_slice_18332, _W_alt_18478, _upd_alt_18494, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_9fda4140849844378d4ba7940a7d7bb2(d, _H_slice_18332, H, _H_size_18333, _H_size_18334, _W_alt_18478, _upd_alt_18494, G, W, bc_update, nS0, paths, upd, _init_arg_18347, __init_arg_18347_local_23817, finch_size(H, 1), finch_size(H, 2))
        __init_arg_18347_local_23817 = glam_release!(__init_arg_18347_local_23817, glam_args)
        _init_arg_18347 = glam_release!(_init_arg_18347, glam_args)
        __W_alt_18478_size_18484 = glam_size(_W_alt_18478, 0)
        __W_alt_18478_size_18485 = glam_size(_W_alt_18478, 1)
        __H_slice_18332_stored_18486 = glam_dimension_size(_H_slice_18332, 0)
        __H_slice_18332_stored_18487 = glam_dimension_size(_H_slice_18332, 1)
        _W_est_18488 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        _W_use_dense_18483 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (_H_size_18333, _H_size_18334, _H_slice_18332, _W_alt_18478, _W_use_dense_18483, _upd_alt_18494, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_bdf1d23935f246eb9195a6006eace93a(__H_slice_18332_stored_18486, __H_slice_18332_stored_18487, __W_alt_18478_size_18484, __W_alt_18478_size_18485, _H_size_18333, _H_size_18334, _H_slice_18332, _W_alt_18478, _upd_alt_18494, G, H, W, bc_update, d, nS0, paths, upd, _W_est_18488, _W_use_dense_18483)
        __H_slice_18332_stored_18486 = glam_release!(__H_slice_18332_stored_18486, glam_args)
        __H_slice_18332_stored_18487 = glam_release!(__H_slice_18332_stored_18487, glam_args)
        __W_alt_18478_size_18484 = glam_release!(__W_alt_18478_size_18484, glam_args)
        __W_alt_18478_size_18485 = glam_release!(__W_alt_18478_size_18485, glam_args)
        _W_est_18488 = glam_release!(_W_est_18488, glam_args)
        if _W_use_dense_18483[]
            _W_alt_18478 = glam_release!(_W_alt_18478, glam_args)
            _W_alt_18478 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_H_slice_18332, 0), finch_size(_H_slice_18332, 1), ))
            __W_alt_18478_nnz_count_18482 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            ___W_alt_18478_nnz_count_18482_local_23926 = Finch.Scalar{0, Int64}(0)
            (_H_size_18333, _H_size_18334, _W_alt_18478, _upd_alt_18494, G, H, W, bc_update, d, nS0, paths, upd, __W_alt_18478_nnz_count_18482, ) = kernel_03dc5f73e3ad4b41bdfa47c054be8c49(_H_slice_18332, bc_update, paths, _H_size_18333, _H_size_18334, _upd_alt_18494, G, H, W, d, nS0, upd, _W_alt_18478, __W_alt_18478_nnz_count_18482, ___W_alt_18478_nnz_count_18482_local_23926, finch_size(_H_slice_18332, 0), finch_size(_H_slice_18332, 1))
            ___W_alt_18478_nnz_count_18482_local_23926 = glam_release!(___W_alt_18478_nnz_count_18482_local_23926, glam_args)
            _H_slice_18332 = glam_release!(_H_slice_18332, glam_args)
            _W_use_dense_18483 = glam_release!(_W_use_dense_18483, glam_args)
            __W_alt_18478_stored_18489 = glam_nnz(_W_alt_18478, __W_alt_18478_nnz_count_18482, 0)
            __W_alt_18478_stored_18490 = glam_nnz(_W_alt_18478, __W_alt_18478_nnz_count_18482, 1)
            __W_alt_18478_nnz_count_18482 = glam_release!(__W_alt_18478_nnz_count_18482, glam_args)
            __W_alt_18478_size_18491 = glam_size(_W_alt_18478, 0)
            __W_alt_18478_size_18492 = glam_size(_W_alt_18478, 1)
            _W_use_dense_18483 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            _W_to_sparse_18493 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_H_size_18333, _H_size_18334, _W_alt_18478, _W_to_sparse_18493, _W_use_dense_18483, _upd_alt_18494, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_933fd71ba825499bae80d6e743c87c08(__W_alt_18478_stored_18489, __W_alt_18478_stored_18490, __W_alt_18478_size_18491, __W_alt_18478_size_18492, _H_size_18333, _H_size_18334, _W_alt_18478, _upd_alt_18494, G, H, W, bc_update, d, nS0, paths, upd, _W_use_dense_18483, _W_to_sparse_18493)
            __W_alt_18478_size_18491 = glam_release!(__W_alt_18478_size_18491, glam_args)
            __W_alt_18478_size_18492 = glam_release!(__W_alt_18478_size_18492, glam_args)
            __W_alt_18478_stored_18489 = glam_release!(__W_alt_18478_stored_18489, glam_args)
            __W_alt_18478_stored_18490 = glam_release!(__W_alt_18478_stored_18490, glam_args)
            if _W_to_sparse_18493[]
                _W_to_sparse_18493 = glam_release!(_W_to_sparse_18493, glam_args)
                W = glam_release!(W, glam_args)
                W = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_W_alt_18478, 0), finch_size(_W_alt_18478, 1), ))
                (_H_size_18333, _H_size_18334, _W_alt_18478, _W_use_dense_18483, _upd_alt_18494, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_aec26206ac35422c925559005434203e(_W_alt_18478, _H_size_18333, _H_size_18334, _W_use_dense_18483, _upd_alt_18494, G, H, bc_update, d, nS0, paths, upd, W, finch_size(_W_alt_18478, 0), finch_size(_W_alt_18478, 1))
            else
                _W_to_sparse_18493 = glam_release!(_W_to_sparse_18493, glam_args)
            end
        else
            W = glam_release!(W, glam_args)
            W = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_H_slice_18332, 0), finch_size(_H_slice_18332, 1), ))
            (_H_size_18333, _H_size_18334, _W_alt_18478, _W_use_dense_18483, _upd_alt_18494, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_369e20b62da049d5b885798ef7624456(_H_slice_18332, bc_update, paths, _H_size_18333, _H_size_18334, _W_alt_18478, _W_use_dense_18483, _upd_alt_18494, G, H, d, nS0, upd, W, finch_size(_H_slice_18332, 0), finch_size(_H_slice_18332, 1))
            _H_slice_18332 = glam_release!(_H_slice_18332, glam_args)
        end
        _W_in_dense_18481 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (_H_size_18333, _H_size_18334, _W_alt_18478, _W_in_dense_18481, _W_use_dense_18483, _upd_alt_18494, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_64e359a316ae467e919b962723329c5e(_W_use_dense_18483, _H_size_18333, _H_size_18334, _W_alt_18478, _upd_alt_18494, G, H, W, bc_update, d, nS0, paths, upd, _W_in_dense_18481)
        _H_slice_18335 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, fill(Bool(false), 0)), Int(_H_size_18334[]), Finch.PlusOneVector(zeros(Int64, Int(_H_size_18333[]) + 1)), Finch.PlusOneVector(Int64[])), Int(_H_size_18333[])))
        _H_size_18333 = glam_release!(_H_size_18333, glam_args)
        _H_size_18334 = glam_release!(_H_size_18334, glam_args)
        _init_arg_18348 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        __init_arg_18348_local_24170 = Finch.Scalar{0, Int64}(0)
        (_H_slice_18335, _W_alt_18478, _W_in_dense_18481, _W_use_dense_18483, _upd_alt_18494, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_198c47945f6848c9985538ae9e749178(d, _H_slice_18335, H, _W_alt_18478, _W_in_dense_18481, _W_use_dense_18483, _upd_alt_18494, G, W, bc_update, nS0, paths, upd, _init_arg_18348, __init_arg_18348_local_24170, finch_size(H, 1), finch_size(H, 2))
        __init_arg_18348_local_24170 = glam_release!(__init_arg_18348_local_24170, glam_args)
        _init_arg_18348 = glam_release!(_init_arg_18348, glam_args)
        if _W_use_dense_18483[]
            _W_use_dense_18483 = glam_release!(_W_use_dense_18483, glam_args)
            __upd_alt_18494_size_18500 = glam_size(_upd_alt_18494, 0)
            __upd_alt_18494_size_18501 = glam_size(_upd_alt_18494, 1)
            __H_slice_18335_stored_18502 = glam_dimension_size(_H_slice_18335, 0)
            __H_slice_18335_stored_18503 = glam_dimension_size(_H_slice_18335, 1)
            _upd_est_18504 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _upd_use_dense_18499 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_H_slice_18335, _W_alt_18478, _W_in_dense_18481, _upd_alt_18494, _upd_use_dense_18499, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_eb74757166f84b358c97fffb453167d3(__H_slice_18335_stored_18502, __H_slice_18335_stored_18503, __upd_alt_18494_size_18500, __upd_alt_18494_size_18501, _H_slice_18335, _W_alt_18478, _W_in_dense_18481, _upd_alt_18494, G, H, W, bc_update, d, nS0, paths, upd, _upd_est_18504, _upd_use_dense_18499)
            __H_slice_18335_stored_18502 = glam_release!(__H_slice_18335_stored_18502, glam_args)
            __H_slice_18335_stored_18503 = glam_release!(__H_slice_18335_stored_18503, glam_args)
            __upd_alt_18494_size_18500 = glam_release!(__upd_alt_18494_size_18500, glam_args)
            __upd_alt_18494_size_18501 = glam_release!(__upd_alt_18494_size_18501, glam_args)
            _upd_est_18504 = glam_release!(_upd_est_18504, glam_args)
            if _upd_use_dense_18499[]
                _upd_alt_18494 = glam_release!(_upd_alt_18494, glam_args)
                _upd_alt_18494 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_H_slice_18335, 0), finch_size(_H_slice_18335, 1), ))
                __upd_alt_18494_nnz_count_18498 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                ___upd_alt_18494_nnz_count_18498_local_24278 = Finch.Scalar{0, Int64}(0)
                (_W_alt_18478, _W_in_dense_18481, _upd_alt_18494, G, H, W, bc_update, d, nS0, paths, upd, __upd_alt_18494_nnz_count_18498, ) = kernel_68a98bbd7e4d461ebcfca8ad69aa47e4(_H_slice_18335, G, _W_alt_18478, _W_in_dense_18481, H, W, bc_update, d, nS0, paths, upd, _upd_alt_18494, __upd_alt_18494_nnz_count_18498, ___upd_alt_18494_nnz_count_18498_local_24278, finch_size(_H_slice_18335, 0), finch_size(_H_slice_18335, 1), finch_size(G, 1))
                ___upd_alt_18494_nnz_count_18498_local_24278 = glam_release!(___upd_alt_18494_nnz_count_18498_local_24278, glam_args)
                _H_slice_18335 = glam_release!(_H_slice_18335, glam_args)
                _upd_use_dense_18499 = glam_release!(_upd_use_dense_18499, glam_args)
                __upd_alt_18494_stored_18505 = glam_nnz(_upd_alt_18494, __upd_alt_18494_nnz_count_18498, 0)
                __upd_alt_18494_stored_18506 = glam_nnz(_upd_alt_18494, __upd_alt_18494_nnz_count_18498, 1)
                __upd_alt_18494_nnz_count_18498 = glam_release!(__upd_alt_18494_nnz_count_18498, glam_args)
                __upd_alt_18494_size_18507 = glam_size(_upd_alt_18494, 0)
                __upd_alt_18494_size_18508 = glam_size(_upd_alt_18494, 1)
                _upd_use_dense_18499 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _upd_to_sparse_18509 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_W_alt_18478, _W_in_dense_18481, _upd_alt_18494, _upd_to_sparse_18509, _upd_use_dense_18499, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_c2faab9eaf074a57b3ccb365d04c9971(__upd_alt_18494_stored_18505, __upd_alt_18494_stored_18506, __upd_alt_18494_size_18507, __upd_alt_18494_size_18508, _W_alt_18478, _W_in_dense_18481, _upd_alt_18494, G, H, W, bc_update, d, nS0, paths, upd, _upd_use_dense_18499, _upd_to_sparse_18509)
                __upd_alt_18494_size_18507 = glam_release!(__upd_alt_18494_size_18507, glam_args)
                __upd_alt_18494_size_18508 = glam_release!(__upd_alt_18494_size_18508, glam_args)
                __upd_alt_18494_stored_18505 = glam_release!(__upd_alt_18494_stored_18505, glam_args)
                __upd_alt_18494_stored_18506 = glam_release!(__upd_alt_18494_stored_18506, glam_args)
                if _upd_to_sparse_18509[]
                    _upd_to_sparse_18509 = glam_release!(_upd_to_sparse_18509, glam_args)
                    upd = glam_release!(upd, glam_args)
                    upd = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_upd_alt_18494, 0), finch_size(_upd_alt_18494, 1), ))
                    (_W_alt_18478, _W_in_dense_18481, _upd_alt_18494, _upd_use_dense_18499, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_d0b11a1fcf2f4af7a8988e5372dc3a5b(_upd_alt_18494, _W_alt_18478, _W_in_dense_18481, _upd_use_dense_18499, G, H, W, bc_update, d, nS0, paths, upd, finch_size(_upd_alt_18494, 0), finch_size(_upd_alt_18494, 1))
                else
                    _upd_to_sparse_18509 = glam_release!(_upd_to_sparse_18509, glam_args)
                end
            else
                upd = glam_release!(upd, glam_args)
                upd = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_H_slice_18335, 0), finch_size(_H_slice_18335, 1), ))
                (_W_alt_18478, _W_in_dense_18481, _upd_alt_18494, _upd_use_dense_18499, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_324d911cae2244848fba21b486dec6cb(_H_slice_18335, G, _W_alt_18478, _W_in_dense_18481, _upd_alt_18494, _upd_use_dense_18499, H, W, bc_update, d, nS0, paths, upd, finch_size(_H_slice_18335, 0), finch_size(_H_slice_18335, 1), finch_size(G, 1))
                _H_slice_18335 = glam_release!(_H_slice_18335, glam_args)
            end
            _upd_in_dense_18497 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_W_alt_18478, _W_in_dense_18481, _upd_alt_18494, _upd_in_dense_18497, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_daeb0228cdb84fc48a58b1b71cb05189(_upd_use_dense_18499, _W_alt_18478, _W_in_dense_18481, _upd_alt_18494, G, H, W, bc_update, d, nS0, paths, upd, _upd_in_dense_18497)
            _upd_use_dense_18499 = glam_release!(_upd_use_dense_18499, glam_args)
        else
            _W_use_dense_18483 = glam_release!(_W_use_dense_18483, glam_args)
            __upd_alt_18494_size_18511 = glam_size(_upd_alt_18494, 0)
            __upd_alt_18494_size_18512 = glam_size(_upd_alt_18494, 1)
            __H_slice_18335_stored_18513 = glam_dimension_size(_H_slice_18335, 0)
            __H_slice_18335_stored_18514 = glam_dimension_size(_H_slice_18335, 1)
            _upd_est_18515 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _upd_use_dense_18510 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_H_slice_18335, _W_alt_18478, _W_in_dense_18481, _upd_alt_18494, _upd_use_dense_18510, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_eb74757166f84b358c97fffb453167d3(__H_slice_18335_stored_18513, __H_slice_18335_stored_18514, __upd_alt_18494_size_18511, __upd_alt_18494_size_18512, _H_slice_18335, _W_alt_18478, _W_in_dense_18481, _upd_alt_18494, G, H, W, bc_update, d, nS0, paths, upd, _upd_est_18515, _upd_use_dense_18510)
            __H_slice_18335_stored_18513 = glam_release!(__H_slice_18335_stored_18513, glam_args)
            __H_slice_18335_stored_18514 = glam_release!(__H_slice_18335_stored_18514, glam_args)
            __upd_alt_18494_size_18511 = glam_release!(__upd_alt_18494_size_18511, glam_args)
            __upd_alt_18494_size_18512 = glam_release!(__upd_alt_18494_size_18512, glam_args)
            _upd_est_18515 = glam_release!(_upd_est_18515, glam_args)
            if _upd_use_dense_18510[]
                _upd_alt_18494 = glam_release!(_upd_alt_18494, glam_args)
                _upd_alt_18494 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_H_slice_18335, 0), finch_size(_H_slice_18335, 1), ))
                __upd_alt_18494_nnz_count_18498 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                ___upd_alt_18494_nnz_count_18498_local_24571 = Finch.Scalar{0, Int64}(0)
                (_W_alt_18478, _W_in_dense_18481, _upd_alt_18494, G, H, W, bc_update, d, nS0, paths, upd, __upd_alt_18494_nnz_count_18498, ) = kernel_0ebb19bad0eb436bb732997bc3425182(_H_slice_18335, G, W, _W_alt_18478, _W_in_dense_18481, H, bc_update, d, nS0, paths, upd, _upd_alt_18494, __upd_alt_18494_nnz_count_18498, ___upd_alt_18494_nnz_count_18498_local_24571, finch_size(_H_slice_18335, 0), finch_size(_H_slice_18335, 1), finch_size(G, 1))
                ___upd_alt_18494_nnz_count_18498_local_24571 = glam_release!(___upd_alt_18494_nnz_count_18498_local_24571, glam_args)
                _H_slice_18335 = glam_release!(_H_slice_18335, glam_args)
                _upd_use_dense_18510 = glam_release!(_upd_use_dense_18510, glam_args)
                __upd_alt_18494_stored_18516 = glam_nnz(_upd_alt_18494, __upd_alt_18494_nnz_count_18498, 0)
                __upd_alt_18494_stored_18517 = glam_nnz(_upd_alt_18494, __upd_alt_18494_nnz_count_18498, 1)
                __upd_alt_18494_nnz_count_18498 = glam_release!(__upd_alt_18494_nnz_count_18498, glam_args)
                __upd_alt_18494_size_18518 = glam_size(_upd_alt_18494, 0)
                __upd_alt_18494_size_18519 = glam_size(_upd_alt_18494, 1)
                _upd_use_dense_18510 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _upd_to_sparse_18520 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_W_alt_18478, _W_in_dense_18481, _upd_alt_18494, _upd_to_sparse_18520, _upd_use_dense_18510, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_c2faab9eaf074a57b3ccb365d04c9971(__upd_alt_18494_stored_18516, __upd_alt_18494_stored_18517, __upd_alt_18494_size_18518, __upd_alt_18494_size_18519, _W_alt_18478, _W_in_dense_18481, _upd_alt_18494, G, H, W, bc_update, d, nS0, paths, upd, _upd_use_dense_18510, _upd_to_sparse_18520)
                __upd_alt_18494_size_18518 = glam_release!(__upd_alt_18494_size_18518, glam_args)
                __upd_alt_18494_size_18519 = glam_release!(__upd_alt_18494_size_18519, glam_args)
                __upd_alt_18494_stored_18516 = glam_release!(__upd_alt_18494_stored_18516, glam_args)
                __upd_alt_18494_stored_18517 = glam_release!(__upd_alt_18494_stored_18517, glam_args)
                if _upd_to_sparse_18520[]
                    _upd_to_sparse_18520 = glam_release!(_upd_to_sparse_18520, glam_args)
                    upd = glam_release!(upd, glam_args)
                    upd = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_upd_alt_18494, 0), finch_size(_upd_alt_18494, 1), ))
                    (_W_alt_18478, _W_in_dense_18481, _upd_alt_18494, _upd_use_dense_18510, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_d0b11a1fcf2f4af7a8988e5372dc3a5b(_upd_alt_18494, _W_alt_18478, _W_in_dense_18481, _upd_use_dense_18510, G, H, W, bc_update, d, nS0, paths, upd, finch_size(_upd_alt_18494, 0), finch_size(_upd_alt_18494, 1))
                else
                    _upd_to_sparse_18520 = glam_release!(_upd_to_sparse_18520, glam_args)
                end
            else
                upd = glam_release!(upd, glam_args)
                upd = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_H_slice_18335, 0), finch_size(_H_slice_18335, 1), ))
                (_W_alt_18478, _W_in_dense_18481, _upd_alt_18494, _upd_use_dense_18510, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_f921b304e07847c7be03235689c816b3(_H_slice_18335, G, W, _W_alt_18478, _W_in_dense_18481, _upd_alt_18494, _upd_use_dense_18510, H, bc_update, d, nS0, paths, upd, finch_size(_H_slice_18335, 0), finch_size(_H_slice_18335, 1), finch_size(G, 1))
                _H_slice_18335 = glam_release!(_H_slice_18335, glam_args)
            end
            _upd_in_dense_18497 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_W_alt_18478, _W_in_dense_18481, _upd_alt_18494, _upd_in_dense_18497, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_daeb0228cdb84fc48a58b1b71cb05189(_upd_use_dense_18510, _W_alt_18478, _W_in_dense_18481, _upd_alt_18494, G, H, W, bc_update, d, nS0, paths, upd, _upd_in_dense_18497)
            _upd_use_dense_18510 = glam_release!(_upd_use_dense_18510, glam_args)
        end
        if _upd_in_dense_18497[]
            (_W_alt_18478, _W_in_dense_18481, _upd_alt_18494, _upd_in_dense_18497, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_a22cbee4370544e9bf383fa0e314296c(bc_update, _upd_alt_18494, paths, _W_alt_18478, _W_in_dense_18481, _upd_in_dense_18497, G, H, W, d, nS0, upd, finch_size(bc_update, 0), finch_size(bc_update, 1))
        else
            (_W_alt_18478, _W_in_dense_18481, _upd_alt_18494, _upd_in_dense_18497, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_c9e26a0563d548ed9893ed2fb30da450(bc_update, upd, paths, _W_alt_18478, _W_in_dense_18481, _upd_alt_18494, _upd_in_dense_18497, G, H, W, d, nS0, finch_size(bc_update, 0), finch_size(bc_update, 1))
        end
        _d_18343 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        _condition_18346 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        glam_release!(d, glam_args)
        (_W_alt_18478, _W_in_dense_18481, _condition_18346, _upd_alt_18494, _upd_in_dense_18497, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_51224bfe55cc4ebf876e1de426f18146(d, _W_alt_18478, _W_in_dense_18481, _upd_alt_18494, _upd_in_dense_18497, G, H, W, bc_update, nS0, paths, upd, _d_18343, _condition_18346)
    end
    _condition_18346 = glam_release!(_condition_18346, glam_args)
    _W_alt_18478 = glam_release!(_W_alt_18478, glam_args)
    _upd_alt_18494 = glam_release!(_upd_alt_18494, glam_args)
    H = glam_release!(H, glam_args)
    W = glam_release!(W, glam_args)
    d = glam_release!(d, glam_args)
    paths = glam_release!(paths, glam_args)
    upd = glam_release!(upd, glam_args)
    if _W_in_dense_18481[]
        _W_in_dense_18481 = glam_release!(_W_in_dense_18481, glam_args)
    else
        _W_in_dense_18481 = glam_release!(_W_in_dense_18481, glam_args)
    end
    if _upd_in_dense_18497[]
        _upd_in_dense_18497 = glam_release!(_upd_in_dense_18497, glam_args)
    else
        _upd_in_dense_18497 = glam_release!(_upd_in_dense_18497, glam_args)
    end
    centrality = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(bc_update, 1), ))
    _centrality_18341 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(bc_update, 1), ))
    _nS0_local_24905 = Finch.Scalar{0, Int64}(0)
    glam_release!(centrality, glam_args)
    (centrality, ) = kernel_f78a79c54982404abcd9f056c33900a0(bc_update, nS0, centrality, _centrality_18341, _nS0_local_24905, finch_size(bc_update, 0), finch_size(bc_update, 1))
    _nS0_local_24905 = glam_release!(_nS0_local_24905, glam_args)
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
