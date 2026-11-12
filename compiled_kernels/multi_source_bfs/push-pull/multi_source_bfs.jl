module Glam_multi_source_bfs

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
# arguments: S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_nnz_count#10075 :: FiberTensorFType(ElementLevelFType(fv=0)), ##unvisited_nnz_count#10075_local#10196 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: G, frontier, level, level_idx, nonempty, unvisited, #unvisited_nnz_count#10075
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Scalar{0, Int64}(0)
        v9 = 1
        v10 = 1
        v11 = 1
        v12 = 1
    Finch.@finch_kernel function kernel_aef60a7f69d8466090318fe79f38d9e6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v4 .= false
        for v19 = 1:v9
            for v20 = 1:v10
                let v21 = v0[v20,v19]
                    if !isequal(v21,false)
                        v4[v20,v19] <<Finch.initwrite(false)>>= v21
                    end
                end
            end
        end
        v8 .= 0
        for v22 = 1:v11
            for v23 = 1:v12
                v1[v23,v22] := true
                v8[] += !isequal(true,false)
            end
        end
        v5[] := 1
        v6[] := true
        v7 .= 0
        v7[] := v8[]
        return v2,v4,v3,v5,v6,v1,v7
    end
end)

# block kernel 1
# arguments: ##G_T#10069_stored#10078 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#10069 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#10074 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#10065 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#10083 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#10086 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#10069_stored#10078, #G_T#10069, #G_stored#10074, #frontier#10065, #frontier_alt#10083, #frontier_in_dense#10086, G, frontier, level, level_idx, nonempty, unvisited
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_8c22efcd4971416b801aa19957ae9d96(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v11[] := false
        return v0,v1,v2,v3,v4,v11,v5,v6,v7,v8,v9,v10
    end
end)

# block kernel 2
# arguments: ##G_T#10069_stored#10078 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#10065_alt#10099 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#10069 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#10074 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#10065 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#10083 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#10086 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#10065_in_dense#10102 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#10069_stored#10078, ##frontier#10065_alt#10099, ##frontier#10065_in_dense#10102, #G_T#10069, #G_stored#10074, #frontier#10065, #frontier_alt#10083, #frontier_in_dense#10086, G, frontier, level, level_idx, nonempty, unvisited
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_64425f9d648348ea9bc982e22da47ee5(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v13[] := false
        return v0,v1,v13,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12
    end
end)

# block kernel 3
# arguments: level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), #frontier_alt#10083 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#10069_stored#10078 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#10069_stored#10127 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#10069_stored#10157 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#10065_alt#10099 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#10069 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#10074 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10111 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10141 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#10065 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_nnz_count#10075 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_nnz_delta#10281 :: FiberTensorFType(ElementLevelFType(fv=0)), #level_idx_local#10338 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64), ##unvisited_nnz_delta#10281_local#10341 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##G_T#10069_stored#10078, ##G_T#10069_stored#10127, ##G_T#10069_stored#10157, ##frontier#10065_alt#10099, #G_T#10069, #G_stored#10074, #G_stored#10111, #G_stored#10141, #frontier#10065, #frontier_alt#10083, G, frontier, level, level_idx, unvisited, #unvisited_nnz_count#10075
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Scalar{0, Int64}(0)
        v18 = Finch.Scalar{0, Int64}(0)
        v19 = 1
        v20 = 1
    Finch.@finch_kernel function kernel_086762ef77ed4fe98793000a75c01a9c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v17 .= 0
        v17[] := v2[]
        v18 .= 0
        for v35 = 1:v19
            for v36 = 1:v20
                let v37 = v1[v36,v35]
                    v0[v36,v35] |= (v37 * v17[])
                    v18[] += Finch.and(v3[v36,v35],v37)
                end
            end
        end
        v15[] += -(v18[])
        for v38 = 1:v19
            for v39 = 1:v20
                v3[v39,v38] &= !(v1[v39,v38])
            end
        end
        return v4,v5,v6,v7,v8,v9,v10,v11,v12,v1,v13,v14,v0,v2,v3,v15
    end
end)

# block kernel 4
# arguments: #frontier_stored#10070 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#10071 :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_stored#10072 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_size#10073 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#10074 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#10076 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#10069_size#10077 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#10069_stored#10078 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_size#10079 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#10069_stored#10127 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#10069_stored#10157 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#10065_alt#10099 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#10069 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#10111 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10141 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#10065 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#10083 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #push_pull_cost#10080 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#10081 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#10082 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#10069_stored#10078, ##G_T#10069_stored#10127, ##G_T#10069_stored#10157, ##frontier#10065_alt#10099, #G_T#10069, #G_stored#10074, #G_stored#10111, #G_stored#10141, #frontier#10065, #frontier_alt#10083, #push_pull_condition#10082, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v20 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v24 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_0bd582b82ddd4351960dd1349ee9b03a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
        v22[] := ((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)) * max(min(v4[],v5[]),1))
        v23[] := ((max(min(v0[],v1[]),1) * max(min(v6[],v5[]),1)) * max(min(min(v2[],v7[]),(v8[] / max(max(v2[],v7[]),1))),1))
        v24[] := (v22[] <= v23[])
        return v7,v9,v10,v11,v12,v4,v13,v14,v15,v16,v24,v17,v18,v19,v20,v21
    end
end)

# block kernel 5
# arguments: ##frontier_alt#10083_size#10107 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#10108 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier_alt#10083_size#10109 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_size#10110 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#10111 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#10112 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#10065_alt#10099_size#10105 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#10065_alt#10099_size#10106 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#10069_stored#10078 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#10069_stored#10127 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#10069_stored#10157 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#10065_alt#10099 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#10069 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#10074 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10141 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#10065 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#10083 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#10065_est#10113 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#10065_use_dense#10104 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#10069_stored#10078, ##G_T#10069_stored#10127, ##G_T#10069_stored#10157, ##frontier#10065_alt#10099, ##frontier#10065_use_dense#10104, #G_T#10069, #G_stored#10074, #G_stored#10111, #G_stored#10141, #frontier#10065, #frontier_alt#10083, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v20 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_7d3ac34d15c84d0b85d582b06e3a98c5(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
        v22[] := min(((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)) * max(min(v4[],v5[]),1)),(v6[] * v7[]))
        v23[] := (v22[] > (0.04 * (v6[] * v7[])))
        return v8,v9,v10,v11,v23,v12,v13,v4,v14,v15,v16,v17,v18,v19,v20,v21
    end
end)

# block kernel 6
# arguments: #frontier_alt#10083 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#10069_stored#10078 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#10069_stored#10127 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#10069_stored#10157 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#10069 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#10074 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10111 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10141 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#10065 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#10065_alt#10099 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ###frontier#10065_alt#10099_nnz_count#10103 :: FiberTensorFType(ElementLevelFType(fv=0)), ####frontier#10065_alt#10099_nnz_count#10103_local#10590 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##G_T#10069_stored#10078, ##G_T#10069_stored#10127, ##G_T#10069_stored#10157, ##frontier#10065_alt#10099, #G_T#10069, #G_stored#10074, #G_stored#10111, #G_stored#10141, #frontier#10065, #frontier_alt#10083, G, frontier, level, level_idx, unvisited, ###frontier#10065_alt#10099_nnz_count#10103
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Scalar{0, Int64}(0)
        v17 = 1
        v18 = 1
        v20 = 1
    Finch.@finch_kernel function kernel_af9d50fdaec44e6192a6fd4791175fea(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v20)
        v14 .= false
        for v33 = 1:v17
            for v34 = 1:v18
                let v35 = v0[v34,v33]
                    if !isequal(v35,false)
                        for v36 = 1:v20
                            v14[v36,v33] |= Finch.and(Finch.and(v35,v1[v36,v34]),v2[v36,v33])
                        end
                    end
                end
            end
        end
        v16 .= 0
        for v37 = 1:v17
            for v38 = 1:v20
                v16[] += !isequal(v14[v38,v37],false)
            end
        end
        v15 .= 0
        v15[] := v16[]
        return v3,v4,v5,v14,v6,v7,v8,v9,v10,v0,v1,v11,v12,v13,v2,v15
    end
end)

# block kernel 7
# arguments: ###frontier#10065_alt#10099_stored#10114 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#10065_alt#10099_stored#10115 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#10065_alt#10099_size#10116 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#10065_alt#10099_size#10117 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#10069_stored#10078 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#10069_stored#10127 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#10069_stored#10157 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#10065_alt#10099 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#10069 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#10074 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10111 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10141 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#10065 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#10083 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#10065_use_dense#10104 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#10065_to_sparse#10118 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#10069_stored#10078, ##G_T#10069_stored#10127, ##G_T#10069_stored#10157, ##frontier#10065_alt#10099, ##frontier#10065_to_sparse#10118, ##frontier#10065_use_dense#10104, #G_T#10069, #G_stored#10074, #G_stored#10111, #G_stored#10141, #frontier#10065, #frontier_alt#10083, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v20 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_f71bd1f820ed4c718b75cdbadc27fcec(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v19[] := ((v0[] * v1[]) > (0.04 * (v2[] * v3[])))
        v20 .= false
        v20[] <<Finch.initwrite(false)>>= !(v19[])
        return v4,v5,v6,v7,v20,v19,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18
    end
end)

# block kernel 8
# arguments: ##frontier#10065_alt#10099 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#10069_stored#10078 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#10069_stored#10127 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#10069_stored#10157 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#10065_use_dense#10104 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#10069 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#10074 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10111 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10141 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#10083 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier#10065 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#10069_stored#10078, ##G_T#10069_stored#10127, ##G_T#10069_stored#10157, ##frontier#10065_alt#10099, ##frontier#10065_use_dense#10104, #G_T#10069, #G_stored#10074, #G_stored#10111, #G_stored#10141, #frontier#10065, #frontier_alt#10083, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = 1
        v17 = 1
    Finch.@finch_kernel function kernel_29347950906d4d9ebb2c3aa5815526a5(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v15 .= false
        for v32 = 1:v16
            for v33 = 1:v17
                let v34 = v0[v33,v32]
                    if !isequal(v34,false)
                        v15[v33,v32] <<Finch.initwrite(false)>>= v34
                    end
                end
            end
        end
        return v1,v2,v3,v0,v4,v5,v6,v7,v8,v15,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 9
# arguments: #frontier_alt#10083 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#10069_stored#10078 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#10069_stored#10127 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#10069_stored#10157 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#10065_alt#10099 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#10065_use_dense#10104 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#10069 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#10074 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10111 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10141 :: FiberTensorFType(ElementLevelFType(fv=0.0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier#10065 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#10069_stored#10078, ##G_T#10069_stored#10127, ##G_T#10069_stored#10157, ##frontier#10065_alt#10099, ##frontier#10065_use_dense#10104, #G_T#10069, #G_stored#10074, #G_stored#10111, #G_stored#10141, #frontier#10065, #frontier_alt#10083, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = 1
        v17 = 1
        v19 = 1
    Finch.@finch_kernel function kernel_b466e8a6973d4057bb86fa62b693c698(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v19)
        v15 .= false
        for v32 = 1:v16
            for v33 = 1:v17
                let v34 = v0[v33,v32]
                    if !isequal(v34,false)
                        for v35 = 1:v19
                            let v36 = v2[v35,v32]
                                let v37 = v1[v35,v33]
                                    if !isequal(Finch.and(Finch.and(v34,v37),v36),false)
                                        v15[v35,v32] |= Finch.and(Finch.and(v34,v37),v36)
                                    end
                                end
                            end
                        end
                    end
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v15,v0,v1,v12,v13,v14,v2
    end
end)

# block kernel 10
# arguments: ##frontier#10065_use_dense#10104 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#10069_stored#10078 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#10069_stored#10127 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#10069_stored#10157 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#10065_alt#10099 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#10069 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#10074 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10111 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10141 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#10065 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#10083 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#10065_in_dense#10102 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#10069_stored#10078, ##G_T#10069_stored#10127, ##G_T#10069_stored#10157, ##frontier#10065_alt#10099, ##frontier#10065_in_dense#10102, #G_T#10069, #G_stored#10074, #G_stored#10111, #G_stored#10141, #frontier#10065, #frontier_alt#10083, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_56db6fb921fb40f5bbebc644f07309f0(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v16,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 11
# arguments: ##frontier_alt#10083_size#10122 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#10123 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#10069_size#10124 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#10125 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier_alt#10083_size#10126 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#10069_stored#10127 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#10065_alt#10099_size#10120 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#10065_alt#10099_size#10121 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#10069_stored#10078 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#10069_stored#10157 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#10065_alt#10099 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#10069 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#10074 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10111 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10141 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#10065 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#10083 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#10065_est#10128 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#10065_use_dense#10119 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#10069_stored#10078, ##G_T#10069_stored#10127, ##G_T#10069_stored#10157, ##frontier#10065_alt#10099, ##frontier#10065_use_dense#10119, #G_T#10069, #G_stored#10074, #G_stored#10111, #G_stored#10141, #frontier#10065, #frontier_alt#10083, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v20 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_a5f8567ba58c4a01bfad0d9a4cd0f083(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
        v22[] := min(((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)) * max(min(min(v4[],v5[]),(v4[] / max(max(v4[],v5[]),1))),1)),(v6[] * v7[]))
        v23[] := (v22[] > (0.04 * (v6[] * v7[])))
        return v8,v5,v9,v10,v23,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21
    end
end)

# block kernel 12
# arguments: #frontier_alt#10083 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#10069 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#10069_stored#10078 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#10069_stored#10127 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#10069_stored#10157 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10074 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10111 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10141 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#10065 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#10065_alt#10099 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ###frontier#10065_alt#10099_nnz_count#10103 :: FiberTensorFType(ElementLevelFType(fv=0)), #short_circuit#10866 :: ShortCircuitScalarFType(_fill_value=StaticFill(False), _element_type=finch.bool), ####frontier#10065_alt#10099_nnz_count#10103_local#10920 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##G_T#10069_stored#10078, ##G_T#10069_stored#10127, ##G_T#10069_stored#10157, ##frontier#10065_alt#10099, #G_T#10069, #G_stored#10074, #G_stored#10111, #G_stored#10141, #frontier#10065, #frontier_alt#10083, G, frontier, level, level_idx, unvisited, ###frontier#10065_alt#10099_nnz_count#10103
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.ShortCircuitScalar{false, Bool}()
        v17 = Finch.Scalar{0, Int64}(0)
        v18 = 1
        v19 = 1
        v20 = 1
    Finch.@finch_kernel function kernel_22b5069b25bf4149a2900118d8138ee9(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v14 .= false
        v17 .= 0
        for v34 = 1:v18
            for v35 = 1:v20
                let v36 = v2[v35,v34]
                    if !isequal(v36,false)
                        v16 .= false
                        for v37 = 1:v19
                            v16[] |= Finch.and(Finch.and(v0[v37,v34],v1[v37,v35]),v36)
                        end
                        v14[v35,v34] |= v16[]
                        v17[] += !isequal(v16[],false)
                    end
                end
            end
        end
        v15 .= 0
        v15[] := v17[]
        return v3,v4,v5,v14,v1,v6,v7,v8,v9,v0,v10,v11,v12,v13,v2,v15
    end
end)

# block kernel 13
# arguments: ###frontier#10065_alt#10099_stored#10129 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#10065_alt#10099_stored#10130 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#10065_alt#10099_size#10131 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#10065_alt#10099_size#10132 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#10069_stored#10078 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#10069_stored#10127 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#10069_stored#10157 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#10065_alt#10099 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#10069 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#10074 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10111 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10141 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#10065 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#10083 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#10065_use_dense#10119 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#10065_to_sparse#10133 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#10069_stored#10078, ##G_T#10069_stored#10127, ##G_T#10069_stored#10157, ##frontier#10065_alt#10099, ##frontier#10065_to_sparse#10133, ##frontier#10065_use_dense#10119, #G_T#10069, #G_stored#10074, #G_stored#10111, #G_stored#10141, #frontier#10065, #frontier_alt#10083, G, frontier, level, level_idx, unvisited
# reuses kernel_f71bd1f820ed4c718b75cdbadc27fcec

# block kernel 14
# arguments: ##frontier#10065_alt#10099 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#10069_stored#10078 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#10069_stored#10127 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#10069_stored#10157 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#10065_use_dense#10119 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#10069 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#10074 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10111 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10141 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#10083 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier#10065 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#10069_stored#10078, ##G_T#10069_stored#10127, ##G_T#10069_stored#10157, ##frontier#10065_alt#10099, ##frontier#10065_use_dense#10119, #G_T#10069, #G_stored#10074, #G_stored#10111, #G_stored#10141, #frontier#10065, #frontier_alt#10083, G, frontier, level, level_idx, unvisited
# reuses kernel_29347950906d4d9ebb2c3aa5815526a5

# block kernel 15
# arguments: #frontier_alt#10083 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#10069 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#10069_stored#10078 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#10069_stored#10127 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#10069_stored#10157 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#10065_alt#10099 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#10065_use_dense#10119 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#10074 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10111 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10141 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier#10065 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #short_circuit#10923 :: ShortCircuitScalarFType(_fill_value=StaticFill(False), _element_type=finch.bool)
# produces: ##G_T#10069_stored#10078, ##G_T#10069_stored#10127, ##G_T#10069_stored#10157, ##frontier#10065_alt#10099, ##frontier#10065_use_dense#10119, #G_T#10069, #G_stored#10074, #G_stored#10111, #G_stored#10141, #frontier#10065, #frontier_alt#10083, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.ShortCircuitScalar{false, Bool}()
        v17 = 1
        v18 = 1
        v19 = 1
    Finch.@finch_kernel function kernel_cc44f99a84ed42eb9c6b3a683760c5d0(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v15 .= false
        for v33 = 1:v17
            for v34 = 1:v19
                let v35 = v2[v34,v33]
                    if !isequal(v35,false)
                        v16 .= false
                        for v36 = 1:v18
                            v16[] |= Finch.and(Finch.and(v0[v36,v33],v1[v36,v34]),v35)
                        end
                        if !isequal(v16[],false)
                            v15[v34,v33] |= v16[]
                        end
                    end
                end
            end
        end
        return v3,v4,v5,v6,v7,v1,v8,v9,v10,v15,v0,v11,v12,v13,v14,v2
    end
end)

# block kernel 16
# arguments: ##frontier#10065_use_dense#10119 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#10069_stored#10078 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#10069_stored#10127 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#10069_stored#10157 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#10065_alt#10099 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#10069 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#10074 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10111 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10141 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#10065 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#10083 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#10065_in_dense#10102 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#10069_stored#10078, ##G_T#10069_stored#10127, ##G_T#10069_stored#10157, ##frontier#10065_alt#10099, ##frontier#10065_in_dense#10102, #G_T#10069, #G_stored#10074, #G_stored#10111, #G_stored#10141, #frontier#10065, #frontier_alt#10083, G, frontier, level, level_idx, unvisited
# reuses kernel_56db6fb921fb40f5bbebc644f07309f0

# block kernel 17
# arguments: level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#10069_stored#10078 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#10069_stored#10127 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#10069_stored#10157 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#10065_alt#10099 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#10069 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#10074 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10111 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10141 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#10065 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#10083 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_nnz_count#10075 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_nnz_delta#10344 :: FiberTensorFType(ElementLevelFType(fv=0)), #level_idx_local#10401 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64), ##unvisited_nnz_delta#10344_local#10404 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##G_T#10069_stored#10078, ##G_T#10069_stored#10127, ##G_T#10069_stored#10157, ##frontier#10065_alt#10099, #G_T#10069, #G_stored#10074, #G_stored#10111, #G_stored#10141, #frontier#10065, #frontier_alt#10083, G, frontier, level, level_idx, unvisited, #unvisited_nnz_count#10075
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Scalar{0, Int64}(0)
        v18 = Finch.Scalar{0, Int64}(0)
        v19 = 1
        v20 = 1
    Finch.@finch_kernel function kernel_00be48dfe057403e9341a02ae65acb0d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v17 .= 0
        v17[] := v2[]
        v18 .= 0
        for v35 = 1:v19
            for v36 = 1:v20
                let v37 = v1[v36,v35]
                    v0[v36,v35] |= (v37 * v17[])
                    v18[] += Finch.and(v3[v36,v35],v37)
                end
            end
        end
        v15[] += -(v18[])
        for v38 = 1:v19
            for v39 = 1:v20
                v3[v39,v38] &= !(v1[v39,v38])
            end
        end
        return v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v1,v0,v2,v3,v15
    end
end)

# block kernel 18
# arguments: #frontier_stored#10070 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#10071 :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_stored#10072 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_size#10073 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#10074 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#10076 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#10069_size#10077 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#10069_stored#10078 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_size#10079 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#10069_stored#10127 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#10069_stored#10157 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#10065_alt#10099 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#10069 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#10111 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10141 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#10065 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#10083 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #push_pull_cost#10080 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#10081 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#10082 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#10069_stored#10078, ##G_T#10069_stored#10127, ##G_T#10069_stored#10157, ##frontier#10065_alt#10099, #G_T#10069, #G_stored#10074, #G_stored#10111, #G_stored#10141, #frontier#10065, #frontier_alt#10083, #push_pull_condition#10082, G, frontier, level, level_idx, unvisited
# reuses kernel_0bd582b82ddd4351960dd1349ee9b03a

# block kernel 19
# arguments: #frontier_stored#10137 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#10138 :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_stored#10139 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_size#10140 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#10141 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#10142 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#10065_alt#10099_size#10135 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#10065_alt#10099_size#10136 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#10069_stored#10078 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#10069_stored#10127 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#10069_stored#10157 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#10065_alt#10099 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#10069 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#10074 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10111 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#10065 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#10083 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#10065_est#10143 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#10065_use_dense#10134 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#10069_stored#10078, ##G_T#10069_stored#10127, ##G_T#10069_stored#10157, ##frontier#10065_alt#10099, ##frontier#10065_use_dense#10134, #G_T#10069, #G_stored#10074, #G_stored#10111, #G_stored#10141, #frontier#10065, #frontier_alt#10083, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v20 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_a7caaf5de540454daee2c88dd7763bc0(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
        v22[] := min(((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)) * max(min(v4[],v5[]),1)),(v6[] * v7[]))
        v23[] := (v22[] > (0.04 * (v6[] * v7[])))
        return v8,v9,v10,v11,v23,v12,v13,v14,v4,v15,v16,v17,v18,v19,v20,v21
    end
end)

# block kernel 20
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#10069_stored#10078 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#10069_stored#10127 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#10069_stored#10157 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#10069 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#10074 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10111 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10141 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#10065 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#10083 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#10065_alt#10099 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ###frontier#10065_alt#10099_nnz_count#10103 :: FiberTensorFType(ElementLevelFType(fv=0)), ####frontier#10065_alt#10099_nnz_count#10103_local#11318 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##G_T#10069_stored#10078, ##G_T#10069_stored#10127, ##G_T#10069_stored#10157, ##frontier#10065_alt#10099, #G_T#10069, #G_stored#10074, #G_stored#10111, #G_stored#10141, #frontier#10065, #frontier_alt#10083, G, frontier, level, level_idx, unvisited, ###frontier#10065_alt#10099_nnz_count#10103
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Scalar{0, Int64}(0)
        v17 = 1
        v18 = 1
        v20 = 1
    Finch.@finch_kernel function kernel_21779a6855a641d1810592f50a73d60d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v20)
        v14 .= false
        for v33 = 1:v17
            for v34 = 1:v18
                let v35 = v0[v34,v33]
                    if !isequal(v35,false)
                        for v36 = 1:v20
                            v14[v36,v33] |= Finch.and(Finch.and(v35,v1[v36,v34]),v2[v36,v33])
                        end
                    end
                end
            end
        end
        v16 .= 0
        for v37 = 1:v17
            for v38 = 1:v20
                v16[] += !isequal(v14[v38,v37],false)
            end
        end
        v15 .= 0
        v15[] := v16[]
        return v3,v4,v5,v14,v6,v7,v8,v9,v10,v11,v1,v0,v12,v13,v2,v15
    end
end)

# block kernel 21
# arguments: ###frontier#10065_alt#10099_stored#10144 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#10065_alt#10099_stored#10145 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#10065_alt#10099_size#10146 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#10065_alt#10099_size#10147 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#10069_stored#10078 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#10069_stored#10127 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#10069_stored#10157 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#10065_alt#10099 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#10069 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#10074 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10111 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10141 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#10065 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#10083 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#10065_use_dense#10134 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#10065_to_sparse#10148 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#10069_stored#10078, ##G_T#10069_stored#10127, ##G_T#10069_stored#10157, ##frontier#10065_alt#10099, ##frontier#10065_to_sparse#10148, ##frontier#10065_use_dense#10134, #G_T#10069, #G_stored#10074, #G_stored#10111, #G_stored#10141, #frontier#10065, #frontier_alt#10083, G, frontier, level, level_idx, unvisited
# reuses kernel_f71bd1f820ed4c718b75cdbadc27fcec

# block kernel 22
# arguments: ##frontier#10065_alt#10099 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#10069_stored#10078 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#10069_stored#10127 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#10069_stored#10157 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#10065_use_dense#10134 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#10069 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#10074 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10111 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10141 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#10083 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier#10065 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#10069_stored#10078, ##G_T#10069_stored#10127, ##G_T#10069_stored#10157, ##frontier#10065_alt#10099, ##frontier#10065_use_dense#10134, #G_T#10069, #G_stored#10074, #G_stored#10111, #G_stored#10141, #frontier#10065, #frontier_alt#10083, G, frontier, level, level_idx, unvisited
# reuses kernel_29347950906d4d9ebb2c3aa5815526a5

# block kernel 23
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#10069_stored#10078 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#10069_stored#10127 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#10069_stored#10157 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#10065_alt#10099 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#10065_use_dense#10134 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#10069 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#10074 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10111 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10141 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#10083 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier#10065 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#10069_stored#10078, ##G_T#10069_stored#10127, ##G_T#10069_stored#10157, ##frontier#10065_alt#10099, ##frontier#10065_use_dense#10134, #G_T#10069, #G_stored#10074, #G_stored#10111, #G_stored#10141, #frontier#10065, #frontier_alt#10083, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = 1
        v17 = 1
        v19 = 1
    Finch.@finch_kernel function kernel_5af132391bf94dc487a84212dac48ddc(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v19)
        v15 .= false
        for v32 = 1:v16
            for v33 = 1:v17
                let v34 = v0[v33,v32]
                    if !isequal(v34,false)
                        for v35 = 1:v19
                            let v36 = v2[v35,v32]
                                let v37 = v1[v35,v33]
                                    if !isequal(Finch.and(Finch.and(v34,v37),v36),false)
                                        v15[v35,v32] |= Finch.and(Finch.and(v34,v37),v36)
                                    end
                                end
                            end
                        end
                    end
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v15,v12,v1,v0,v13,v14,v2
    end
end)

# block kernel 24
# arguments: ##frontier#10065_use_dense#10134 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#10069_stored#10078 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#10069_stored#10127 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#10069_stored#10157 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#10065_alt#10099 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#10069 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#10074 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10111 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10141 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#10065 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#10083 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#10065_in_dense#10102 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#10069_stored#10078, ##G_T#10069_stored#10127, ##G_T#10069_stored#10157, ##frontier#10065_alt#10099, ##frontier#10065_in_dense#10102, #G_T#10069, #G_stored#10074, #G_stored#10111, #G_stored#10141, #frontier#10065, #frontier_alt#10083, G, frontier, level, level_idx, unvisited
# reuses kernel_56db6fb921fb40f5bbebc644f07309f0

# block kernel 25
# arguments: #frontier_stored#10152 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#10153 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#10069_size#10154 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#10155 :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_stored#10156 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#10069_stored#10157 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_size#10158 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#10065_alt#10099_size#10150 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#10065_alt#10099_size#10151 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#10069_stored#10078 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#10069_stored#10127 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#10065_alt#10099 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#10069 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#10074 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10111 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10141 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#10065 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#10083 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#10065_est#10159 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#10065_use_dense#10149 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#10069_stored#10078, ##G_T#10069_stored#10127, ##G_T#10069_stored#10157, ##frontier#10065_alt#10099, ##frontier#10065_use_dense#10149, #G_T#10069, #G_stored#10074, #G_stored#10111, #G_stored#10141, #frontier#10065, #frontier_alt#10083, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v21 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v23 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v24 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_7781811d0bcf4c09b4b516b40bd0fa1b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
        v23[] := min(((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)) * max(min(min(v4[],v5[]),(v6[] / max(max(v4[],v5[]),1))),1)),(v7[] * v8[]))
        v24[] := (v23[] > (0.04 * (v7[] * v8[])))
        return v9,v10,v5,v11,v24,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22
    end
end)

# block kernel 26
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #G_T#10069 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#10069_stored#10078 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#10069_stored#10127 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#10069_stored#10157 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10074 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10111 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10141 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#10065 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#10083 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#10065_alt#10099 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ###frontier#10065_alt#10099_nnz_count#10103 :: FiberTensorFType(ElementLevelFType(fv=0)), #short_circuit#11596 :: ShortCircuitScalarFType(_fill_value=StaticFill(False), _element_type=finch.bool), ####frontier#10065_alt#10099_nnz_count#10103_local#11650 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##G_T#10069_stored#10078, ##G_T#10069_stored#10127, ##G_T#10069_stored#10157, ##frontier#10065_alt#10099, #G_T#10069, #G_stored#10074, #G_stored#10111, #G_stored#10141, #frontier#10065, #frontier_alt#10083, G, frontier, level, level_idx, unvisited, ###frontier#10065_alt#10099_nnz_count#10103
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.ShortCircuitScalar{false, Bool}()
        v17 = Finch.Scalar{0, Int64}(0)
        v18 = 1
        v19 = 1
        v20 = 1
    Finch.@finch_kernel function kernel_4c2e7996f97748069ada83ca4c47326e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v14 .= false
        v17 .= 0
        for v34 = 1:v18
            for v35 = 1:v20
                let v36 = v2[v35,v34]
                    if !isequal(v36,false)
                        v16 .= false
                        for v37 = 1:v19
                            v16[] |= Finch.and(Finch.and(v0[Finch.follow(v37),v34],v1[v37,v35]),v36)
                        end
                        v14[v35,v34] |= v16[]
                        v17[] += !isequal(v16[],false)
                    end
                end
            end
        end
        v15 .= 0
        v15[] := v17[]
        return v3,v4,v5,v14,v1,v6,v7,v8,v9,v10,v11,v0,v12,v13,v2,v15
    end
end)

# block kernel 27
# arguments: ###frontier#10065_alt#10099_stored#10160 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#10065_alt#10099_stored#10161 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#10065_alt#10099_size#10162 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#10065_alt#10099_size#10163 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#10069_stored#10078 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#10069_stored#10127 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#10069_stored#10157 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#10065_alt#10099 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#10069 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#10074 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10111 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10141 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#10065 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#10083 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#10065_use_dense#10149 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#10065_to_sparse#10164 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#10069_stored#10078, ##G_T#10069_stored#10127, ##G_T#10069_stored#10157, ##frontier#10065_alt#10099, ##frontier#10065_to_sparse#10164, ##frontier#10065_use_dense#10149, #G_T#10069, #G_stored#10074, #G_stored#10111, #G_stored#10141, #frontier#10065, #frontier_alt#10083, G, frontier, level, level_idx, unvisited
# reuses kernel_f71bd1f820ed4c718b75cdbadc27fcec

# block kernel 28
# arguments: ##frontier#10065_alt#10099 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#10069_stored#10078 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#10069_stored#10127 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#10069_stored#10157 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#10065_use_dense#10149 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#10069 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#10074 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10111 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10141 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#10083 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier#10065 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#10069_stored#10078, ##G_T#10069_stored#10127, ##G_T#10069_stored#10157, ##frontier#10065_alt#10099, ##frontier#10065_use_dense#10149, #G_T#10069, #G_stored#10074, #G_stored#10111, #G_stored#10141, #frontier#10065, #frontier_alt#10083, G, frontier, level, level_idx, unvisited
# reuses kernel_29347950906d4d9ebb2c3aa5815526a5

# block kernel 29
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #G_T#10069 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#10069_stored#10078 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#10069_stored#10127 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#10069_stored#10157 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#10065_alt#10099 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#10065_use_dense#10149 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#10074 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10111 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10141 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#10083 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier#10065 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #short_circuit#11653 :: ShortCircuitScalarFType(_fill_value=StaticFill(False), _element_type=finch.bool)
# produces: ##G_T#10069_stored#10078, ##G_T#10069_stored#10127, ##G_T#10069_stored#10157, ##frontier#10065_alt#10099, ##frontier#10065_use_dense#10149, #G_T#10069, #G_stored#10074, #G_stored#10111, #G_stored#10141, #frontier#10065, #frontier_alt#10083, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.ShortCircuitScalar{false, Bool}()
        v17 = 1
        v18 = 1
        v19 = 1
    Finch.@finch_kernel function kernel_3ad25d1475244375b466c27ed8bf4ca6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v15 .= false
        for v33 = 1:v17
            for v34 = 1:v19
                let v35 = v2[v34,v33]
                    if !isequal(v35,false)
                        v16 .= false
                        for v36 = 1:v18
                            v16[] |= Finch.and(Finch.and(v0[Finch.follow(v36),v33],v1[v36,v34]),v35)
                        end
                        if !isequal(v16[],false)
                            v15[v34,v33] |= v16[]
                        end
                    end
                end
            end
        end
        return v3,v4,v5,v6,v7,v1,v8,v9,v10,v15,v11,v12,v0,v13,v14,v2
    end
end)

# block kernel 30
# arguments: ##frontier#10065_use_dense#10149 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#10069_stored#10078 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#10069_stored#10127 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#10069_stored#10157 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#10065_alt#10099 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#10069 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#10074 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10111 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10141 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#10065 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#10083 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#10065_in_dense#10102 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#10069_stored#10078, ##G_T#10069_stored#10127, ##G_T#10069_stored#10157, ##frontier#10065_alt#10099, ##frontier#10065_in_dense#10102, #G_T#10069, #G_stored#10074, #G_stored#10111, #G_stored#10141, #frontier#10065, #frontier_alt#10083, G, frontier, level, level_idx, unvisited
# reuses kernel_56db6fb921fb40f5bbebc644f07309f0

# block kernel 31
# arguments: ##frontier#10065_stored#10091 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#10065_stored#10092 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#10083_size#10089 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier_alt#10083_size#10090 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#10069_stored#10078 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#10069_stored#10127 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#10069_stored#10157 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#10065_alt#10099 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#10065_in_dense#10102 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#10069 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#10074 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10111 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10141 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#10065 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#10083 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_est#10093 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_use_dense#10088 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#10069_stored#10078, ##G_T#10069_stored#10127, ##G_T#10069_stored#10157, ##frontier#10065_alt#10099, ##frontier#10065_in_dense#10102, #G_T#10069, #G_stored#10074, #G_stored#10111, #G_stored#10141, #frontier#10065, #frontier_alt#10083, #frontier_use_dense#10088, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_7359e142787b459abe4d0adb091ca101(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        v20[] := min((max(v0[],1) * max(v1[],1)),(v2[] * v3[]))
        v21[] := (v20[] > (0.04 * (v2[] * v3[])))
        return v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v21,v15,v16,v17,v18,v19
    end
end)

# block kernel 32
# arguments: ##frontier#10065_alt#10099 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#10069_stored#10078 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#10069_stored#10127 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#10069_stored#10157 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#10065_in_dense#10102 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#10069 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#10074 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10111 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10141 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#10065 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#10083 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier_alt#10083_nnz_count#10087 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier_alt#10083_nnz_count#10087_local#12029 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##G_T#10069_stored#10078, ##G_T#10069_stored#10127, ##G_T#10069_stored#10157, ##frontier#10065_alt#10099, ##frontier#10065_in_dense#10102, #G_T#10069, #G_stored#10074, #G_stored#10111, #G_stored#10141, #frontier#10065, #frontier_alt#10083, G, frontier, level, level_idx, unvisited, ##frontier_alt#10083_nnz_count#10087
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Scalar{0, Int64}(0)
        v18 = 1
        v19 = 1
    Finch.@finch_kernel function kernel_9e0ffacda81a47cd8cf5b3b309afa8f1(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v15 .= false
        v17 .= 0
        for v34 = 1:v18
            for v35 = 1:v19
                let v36 = v0[v35,v34]
                    v15[v35,v34] <<Finch.initwrite(false)>>= v36
                    v17[] += !isequal(v36,false)
                end
            end
        end
        v16 .= 0
        v16[] := v17[]
        return v1,v2,v3,v0,v4,v5,v6,v7,v8,v9,v15,v10,v11,v12,v13,v14,v16
    end
end)

# block kernel 33
# arguments: ##frontier_alt#10083_stored#10094 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#10083_stored#10095 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#10083_size#10096 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier_alt#10083_size#10097 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#10069_stored#10078 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#10069_stored#10127 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#10069_stored#10157 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#10065_alt#10099 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#10065_in_dense#10102 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#10069 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#10074 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10111 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10141 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#10065 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#10083 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_use_dense#10088 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_to_sparse#10098 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#10069_stored#10078, ##G_T#10069_stored#10127, ##G_T#10069_stored#10157, ##frontier#10065_alt#10099, ##frontier#10065_in_dense#10102, #G_T#10069, #G_stored#10074, #G_stored#10111, #G_stored#10141, #frontier#10065, #frontier_alt#10083, #frontier_to_sparse#10098, #frontier_use_dense#10088, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v20 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v21 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_038f2315a67a4455a1f35a528e076990(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        v20[] := ((v0[] * v1[]) > (0.04 * (v2[] * v3[])))
        v21 .= false
        v21[] <<Finch.initwrite(false)>>= !(v20[])
        return v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v21,v20,v15,v16,v17,v18,v19
    end
end)

# block kernel 34
# arguments: ##frontier#10065_alt#10099 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#10069_stored#10078 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#10069_stored#10127 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#10069_stored#10157 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#10065_in_dense#10102 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#10069 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#10074 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10111 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10141 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#10065 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#10083 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_use_dense#10088 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#10069_stored#10078, ##G_T#10069_stored#10127, ##G_T#10069_stored#10157, ##frontier#10065_alt#10099, ##frontier#10065_in_dense#10102, #G_T#10069, #G_stored#10074, #G_stored#10111, #G_stored#10141, #frontier#10065, #frontier_alt#10083, #frontier_use_dense#10088, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v17 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_d46c13a4fcab4b2b84479a261b28bf44(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v16 .= false
        for v33 = 1:v17
            for v34 = 1:v18
                let v35 = v0[v34,v33]
                    if !isequal(v35,false)
                        v16[v34,v33] <<Finch.initwrite(false)>>= v35
                    end
                end
            end
        end
        return v1,v2,v3,v0,v4,v5,v6,v7,v8,v9,v10,v11,v12,v16,v13,v14,v15
    end
end)

# block kernel 35
# arguments: ##frontier#10065_alt#10099 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#10069_stored#10078 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#10069_stored#10127 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#10069_stored#10157 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#10065_in_dense#10102 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#10069 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#10074 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10111 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10141 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#10065 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#10083 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_use_dense#10088 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#10069_stored#10078, ##G_T#10069_stored#10127, ##G_T#10069_stored#10157, ##frontier#10065_alt#10099, ##frontier#10065_in_dense#10102, #G_T#10069, #G_stored#10074, #G_stored#10111, #G_stored#10141, #frontier#10065, #frontier_alt#10083, #frontier_use_dense#10088, G, frontier, level, level_idx, unvisited
# reuses kernel_d46c13a4fcab4b2b84479a261b28bf44

# block kernel 36
# arguments: ##frontier#10065_stored#10091 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#10065_stored#10092 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#10083_size#10089 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier_alt#10083_size#10090 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#10069_stored#10078 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#10069_stored#10127 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#10069_stored#10157 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#10065_alt#10099 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#10065_in_dense#10102 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#10069 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#10074 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10111 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10141 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#10065 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#10083 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_est#10093 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_use_dense#10088 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#10069_stored#10078, ##G_T#10069_stored#10127, ##G_T#10069_stored#10157, ##frontier#10065_alt#10099, ##frontier#10065_in_dense#10102, #G_T#10069, #G_stored#10074, #G_stored#10111, #G_stored#10141, #frontier#10065, #frontier_alt#10083, #frontier_use_dense#10088, G, frontier, level, level_idx, unvisited
# reuses kernel_7359e142787b459abe4d0adb091ca101

# block kernel 37
# arguments: #frontier#10065 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#10069_stored#10078 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#10069_stored#10127 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#10069_stored#10157 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#10065_alt#10099 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#10065_in_dense#10102 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#10069 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#10074 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10111 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10141 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#10083 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier_alt#10083_nnz_count#10087 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier_alt#10083_nnz_count#10087_local#12308 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##G_T#10069_stored#10078, ##G_T#10069_stored#10127, ##G_T#10069_stored#10157, ##frontier#10065_alt#10099, ##frontier#10065_in_dense#10102, #G_T#10069, #G_stored#10074, #G_stored#10111, #G_stored#10141, #frontier#10065, #frontier_alt#10083, G, frontier, level, level_idx, unvisited, ##frontier_alt#10083_nnz_count#10087
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Scalar{0, Int64}(0)
        v18 = 1
        v19 = 1
    Finch.@finch_kernel function kernel_9281f6f7620045d89b5cb261686e6a46(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v15 .= false
        v17 .= 0
        for v34 = 1:v18
            for v35 = 1:v19
                let v36 = v0[v35,v34]
                    v15[v35,v34] <<Finch.initwrite(false)>>= v36
                    v17[] += !isequal(v36,false)
                end
            end
        end
        v16 .= 0
        v16[] := v17[]
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v0,v15,v10,v11,v12,v13,v14,v16
    end
end)

# block kernel 38
# arguments: ##frontier_alt#10083_stored#10094 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#10083_stored#10095 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#10083_size#10096 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier_alt#10083_size#10097 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#10069_stored#10078 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#10069_stored#10127 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#10069_stored#10157 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#10065_alt#10099 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#10065_in_dense#10102 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#10069 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#10074 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10111 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10141 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#10065 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#10083 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_use_dense#10088 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_to_sparse#10098 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#10069_stored#10078, ##G_T#10069_stored#10127, ##G_T#10069_stored#10157, ##frontier#10065_alt#10099, ##frontier#10065_in_dense#10102, #G_T#10069, #G_stored#10074, #G_stored#10111, #G_stored#10141, #frontier#10065, #frontier_alt#10083, #frontier_to_sparse#10098, #frontier_use_dense#10088, G, frontier, level, level_idx, unvisited
# reuses kernel_038f2315a67a4455a1f35a528e076990

# block kernel 39
# arguments: #frontier_alt#10083 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#10069_stored#10078 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#10069_stored#10127 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#10069_stored#10157 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#10065_alt#10099 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#10065_in_dense#10102 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#10069 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#10074 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10111 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10141 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#10065 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_use_dense#10088 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#10069_stored#10078, ##G_T#10069_stored#10127, ##G_T#10069_stored#10157, ##frontier#10065_alt#10099, ##frontier#10065_in_dense#10102, #G_T#10069, #G_stored#10074, #G_stored#10111, #G_stored#10141, #frontier#10065, #frontier_alt#10083, #frontier_use_dense#10088, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v17 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_9048ccedbff24c349e77c4c817e02e79(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v16 .= false
        for v33 = 1:v17
            for v34 = 1:v18
                let v35 = v0[v34,v33]
                    if !isequal(v35,false)
                        v16[v34,v33] <<Finch.initwrite(false)>>= v35
                    end
                end
            end
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v0,v11,v12,v16,v13,v14,v15
    end
end)

# block kernel 40
# arguments: #frontier#10065 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#10069_stored#10078 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#10069_stored#10127 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#10069_stored#10157 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#10065_alt#10099 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#10065_in_dense#10102 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#10069 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#10074 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10111 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10141 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#10083 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_use_dense#10088 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#10069_stored#10078, ##G_T#10069_stored#10127, ##G_T#10069_stored#10157, ##frontier#10065_alt#10099, ##frontier#10065_in_dense#10102, #G_T#10069, #G_stored#10074, #G_stored#10111, #G_stored#10141, #frontier#10065, #frontier_alt#10083, #frontier_use_dense#10088, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v17 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_03f9d6f8d88f4af589db706d99886455(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v16 .= false
        for v33 = 1:v17
            for v34 = 1:v18
                let v35 = v0[v34,v33]
                    if !isequal(v35,false)
                        v16[v34,v33] <<Finch.initwrite(false)>>= v35
                    end
                end
            end
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v0,v10,v11,v12,v16,v13,v14,v15
    end
end)

# block kernel 41
# arguments: #frontier_use_dense#10088 :: FiberTensorFType(ElementLevelFType(fv=False)), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#10069_stored#10078 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#10069_stored#10127 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#10069_stored#10157 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#10065_alt#10099 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#10065_in_dense#10102 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#10069 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#10074 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10111 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10141 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#10065 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#10083 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#10086 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#10069_stored#10078, ##G_T#10069_stored#10127, ##G_T#10069_stored#10157, ##frontier#10065_alt#10099, ##frontier#10065_in_dense#10102, #G_T#10069, #G_stored#10074, #G_stored#10111, #G_stored#10141, #frontier#10065, #frontier_alt#10083, #frontier_in_dense#10086, #frontier_use_dense#10088, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_4e1e24e16e4547d4aac184bdb75ac72e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v17 .= false
        v17[] <<Finch.initwrite(false)>>= v0[]
        v1[] += 1
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v17,v0,v13,v14,v15,v1,v16
    end
end)

# block kernel 42
# arguments: ##frontier_alt#10083_stored#10165 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#10069_stored#10078 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#10069_stored#10127 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#10069_stored#10157 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#10065_alt#10099 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#10065_in_dense#10102 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#10069 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#10074 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10111 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10141 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#10065 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#10083 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#10086 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), nonempty :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#10069_stored#10078, ##G_T#10069_stored#10127, ##G_T#10069_stored#10157, ##frontier#10065_alt#10099, ##frontier#10065_in_dense#10102, #G_T#10069, #G_stored#10074, #G_stored#10111, #G_stored#10141, #frontier#10065, #frontier_alt#10083, #frontier_in_dense#10086, G, frontier, level, level_idx, nonempty, unvisited
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_7280847e0ea44a14ab05b98b72f973da(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v18 .= false
        v18[] <<Finch.initwrite(false)>>= (v0[] > 0.0)
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v18,v17
    end
end)

# block kernel 43
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#10069_stored#10078 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#10069_stored#10127 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#10069_stored#10157 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#10065_alt#10099 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#10065_in_dense#10102 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#10069 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#10074 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10111 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10141 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#10065 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#10083 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#10086 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), #nonempty_local#12529 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool)
# produces: ##G_T#10069_stored#10078, ##G_T#10069_stored#10127, ##G_T#10069_stored#10157, ##frontier#10065_alt#10099, ##frontier#10065_in_dense#10102, #G_T#10069, #G_stored#10074, #G_stored#10111, #G_stored#10141, #frontier#10065, #frontier_alt#10083, #frontier_in_dense#10086, G, frontier, level, level_idx, nonempty, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v18 = Finch.Scalar{false, Bool}(false)
        v19 = 1
        v20 = 1
    Finch.@finch_kernel function kernel_d993ab28dd75429096c7826019eff459(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v18 .= false
        for v35 = 1:v19
            for v36 = 1:v20
                v18[] |= v0[v36,v35]
            end
        end
        v17 .= false
        v17[] := v18[]
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v0,v14,v15,v17,v16
    end
end)

glam_alloc_1(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), d1 * d2)), d2, Finch.PlusOneVector(zeros(Int64, d1 + 1)), zeros(Bool, d1 * d2), Finch.PlusOneVector(Int64[])), d1))
const GLAM_POOL_1 = glam_pool(typeof(glam_alloc_1(1, 1)))
glam_alloc_2() = Finch.Tensor(Finch.ElementLevel(0, Vector{Int64}(undef, 1)))
const GLAM_POOL_2 = glam_pool(typeof(glam_alloc_2()))
glam_alloc_3() = Finch.Tensor(Finch.ElementLevel(false, Vector{Bool}(undef, 1)))
const GLAM_POOL_3 = glam_pool(typeof(glam_alloc_3()))
glam_alloc_4() = Finch.Tensor(Finch.ElementLevel(0.0, Vector{Float64}(undef, 1)))
const GLAM_POOL_4 = glam_pool(typeof(glam_alloc_4()))
glam_alloc_5(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Vector{Bool}(undef, d1 * d2)), d2), d1))
const GLAM_POOL_5 = glam_pool(typeof(glam_alloc_5(1, 1)))

function multi_source_bfs(G, S)
    local nS0, nG0, level, unvisited, _unvisited_nnz_count_10075, frontier, level_idx, nonempty, __unvisited_nnz_count_10075_local_10196, _init_arg_10066, _init_arg_10067, _frontier_10065, _G_T_10069, _G_stored_10074, __G_T_10069_stored_10078, _init_arg_10084, _init_arg_10085, _frontier_alt_10083, __frontier_alt_10083_nnz_count_10087, _frontier_in_dense_10086, _init_arg_10100, _init_arg_10101, __frontier_10065_alt_10099, ___frontier_10065_alt_10099_nnz_count_10103, __frontier_10065_in_dense_10102, _G_stored_10111, __G_T_10069_stored_10127, _G_stored_10141, __G_T_10069_stored_10157, _unvisited_nnz_delta_10281, _level_idx_local_10338, __unvisited_nnz_delta_10281_local_10341, _frontier_stored_10070, _unvisited_size_10071, _frontier_stored_10072, _G_size_10073, _unvisited_stored_10076, __G_T_10069_size_10077, _frontier_size_10079, _push_pull_cost_10080, _push_pull_cost_10081, _push_pull_condition_10082, ___frontier_10065_alt_10099_size_10105, ___frontier_10065_alt_10099_size_10106, __frontier_alt_10083_size_10107, _unvisited_size_10108, __frontier_alt_10083_size_10109, _G_size_10110, _unvisited_size_10112, __frontier_10065_est_10113, __frontier_10065_use_dense_10104, ____frontier_10065_alt_10099_nnz_count_10103_local_10590, ___frontier_10065_alt_10099_stored_10114, ___frontier_10065_alt_10099_stored_10115, ___frontier_10065_alt_10099_size_10116, ___frontier_10065_alt_10099_size_10117, __frontier_10065_to_sparse_10118, ___frontier_10065_alt_10099_size_10120, ___frontier_10065_alt_10099_size_10121, __frontier_alt_10083_size_10122, _unvisited_size_10123, __G_T_10069_size_10124, _unvisited_size_10125, __frontier_alt_10083_size_10126, __frontier_10065_est_10128, __frontier_10065_use_dense_10119, _short_circuit_10866, ____frontier_10065_alt_10099_nnz_count_10103_local_10920, ___frontier_10065_alt_10099_stored_10129, ___frontier_10065_alt_10099_stored_10130, ___frontier_10065_alt_10099_size_10131, ___frontier_10065_alt_10099_size_10132, __frontier_10065_to_sparse_10133, _short_circuit_10923, _unvisited_nnz_delta_10344, _level_idx_local_10401, __unvisited_nnz_delta_10344_local_10404, ___frontier_10065_alt_10099_size_10135, ___frontier_10065_alt_10099_size_10136, _frontier_stored_10137, _unvisited_size_10138, _frontier_stored_10139, _G_size_10140, _unvisited_size_10142, __frontier_10065_est_10143, __frontier_10065_use_dense_10134, ____frontier_10065_alt_10099_nnz_count_10103_local_11318, ___frontier_10065_alt_10099_stored_10144, ___frontier_10065_alt_10099_stored_10145, ___frontier_10065_alt_10099_size_10146, ___frontier_10065_alt_10099_size_10147, __frontier_10065_to_sparse_10148, ___frontier_10065_alt_10099_size_10150, ___frontier_10065_alt_10099_size_10151, _frontier_stored_10152, _unvisited_size_10153, __G_T_10069_size_10154, _unvisited_size_10155, _frontier_stored_10156, _frontier_size_10158, __frontier_10065_est_10159, __frontier_10065_use_dense_10149, _short_circuit_11596, ____frontier_10065_alt_10099_nnz_count_10103_local_11650, ___frontier_10065_alt_10099_stored_10160, ___frontier_10065_alt_10099_stored_10161, ___frontier_10065_alt_10099_size_10162, ___frontier_10065_alt_10099_size_10163, __frontier_10065_to_sparse_10164, _short_circuit_11653, __frontier_alt_10083_size_10089, __frontier_alt_10083_size_10090, __frontier_10065_stored_10091, __frontier_10065_stored_10092, _frontier_est_10093, _frontier_use_dense_10088, ___frontier_alt_10083_nnz_count_10087_local_12029, __frontier_alt_10083_stored_10094, __frontier_alt_10083_stored_10095, __frontier_alt_10083_size_10096, __frontier_alt_10083_size_10097, _frontier_to_sparse_10098, ___frontier_alt_10083_nnz_count_10087_local_12308, __frontier_alt_10083_stored_10165, _nonempty_local_12529
    glam_args = (G, S, )
    nS0 = glam_size(S, 0)
    nG0 = glam_size(G, 0)
    level = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, fill(Int64(0), Int(nS0[]) * Int(nG0[]))), Int(nG0[])), Int(nS0[])))
    unvisited = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(nS0[]) * Int(nG0[]))), Int(nG0[])), Int(nS0[])))
    nG0 = glam_release!(nG0, glam_args)
    nS0 = glam_release!(nS0, glam_args)
    _unvisited_nnz_count_10075 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
    _unvisited_nnz_count_10075 = glam_release!(_unvisited_nnz_count_10075, glam_args)
    frontier = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(S, 0), finch_size(S, 1), ))
    level_idx = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    nonempty = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    _unvisited_nnz_count_10075 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    __unvisited_nnz_count_10075_local_10196 = Finch.Scalar{0, Int64}(0)
    (G, frontier, level, level_idx, nonempty, unvisited, _unvisited_nnz_count_10075, ) = kernel_aef60a7f69d8466090318fe79f38d9e6(S, unvisited, G, level, frontier, level_idx, nonempty, _unvisited_nnz_count_10075, __unvisited_nnz_count_10075_local_10196, finch_size(S, 0), finch_size(S, 1), finch_size(unvisited, 0), finch_size(unvisited, 1))
    __unvisited_nnz_count_10075_local_10196 = glam_release!(__unvisited_nnz_count_10075_local_10196, glam_args)
    _init_arg_10066 = glam_size(frontier, 0)
    _init_arg_10067 = glam_size(frontier, 1)
    _frontier_10065 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_10066[]) * Int(_init_arg_10067[]))), Int(_init_arg_10067[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_10066[]) + 1)), zeros(Bool, Int(_init_arg_10066[]) * Int(_init_arg_10067[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_10066[])))
    _init_arg_10066 = glam_release!(_init_arg_10066, glam_args)
    _init_arg_10067 = glam_release!(_init_arg_10067, glam_args)
    _G_T_10069 = glam_transpose(G, (1, 0,))
    _G_stored_10074 = glam_dimension_size(G, 1)
    __G_T_10069_stored_10078 = glam_dimension_size(_G_T_10069, 1)
    _init_arg_10084 = glam_size(frontier, 0)
    _init_arg_10085 = glam_size(frontier, 1)
    _frontier_alt_10083 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_10084[]) * Int(_init_arg_10085[]))), Int(_init_arg_10085[])), Int(_init_arg_10084[])))
    _init_arg_10084 = glam_release!(_init_arg_10084, glam_args)
    _init_arg_10085 = glam_release!(_init_arg_10085, glam_args)
    __frontier_alt_10083_nnz_count_10087 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
    _frontier_in_dense_10086 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (__G_T_10069_stored_10078, _G_T_10069, _G_stored_10074, _frontier_10065, _frontier_alt_10083, _frontier_in_dense_10086, G, frontier, level, level_idx, nonempty, unvisited, ) = kernel_8c22efcd4971416b801aa19957ae9d96(__G_T_10069_stored_10078, _G_T_10069, _G_stored_10074, _frontier_10065, _frontier_alt_10083, G, frontier, level, level_idx, nonempty, unvisited, _frontier_in_dense_10086)
    _init_arg_10100 = glam_size(_frontier_10065, 0)
    _init_arg_10101 = glam_size(_frontier_10065, 1)
    __frontier_10065_alt_10099 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_10100[]) * Int(_init_arg_10101[]))), Int(_init_arg_10101[])), Int(_init_arg_10100[])))
    _init_arg_10100 = glam_release!(_init_arg_10100, glam_args)
    _init_arg_10101 = glam_release!(_init_arg_10101, glam_args)
    ___frontier_10065_alt_10099_nnz_count_10103 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
    __frontier_10065_in_dense_10102 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (__G_T_10069_stored_10078, __frontier_10065_alt_10099, __frontier_10065_in_dense_10102, _G_T_10069, _G_stored_10074, _frontier_10065, _frontier_alt_10083, _frontier_in_dense_10086, G, frontier, level, level_idx, nonempty, unvisited, ) = kernel_64425f9d648348ea9bc982e22da47ee5(__G_T_10069_stored_10078, __frontier_10065_alt_10099, _G_T_10069, _G_stored_10074, _frontier_10065, _frontier_alt_10083, _frontier_in_dense_10086, G, frontier, level, level_idx, nonempty, unvisited, __frontier_10065_in_dense_10102)
    _G_stored_10111 = glam_dimension_size(G, 1)
    __G_T_10069_stored_10127 = glam_dimension_size(_G_T_10069, 1)
    _G_stored_10141 = glam_dimension_size(G, 1)
    __G_T_10069_stored_10157 = glam_dimension_size(_G_T_10069, 1)
    while nonempty[]
        nonempty = glam_release!(nonempty, glam_args)
        __frontier_10065_in_dense_10102 = glam_release!(__frontier_10065_in_dense_10102, glam_args)
        if _frontier_in_dense_10086[]
            _frontier_in_dense_10086 = glam_release!(_frontier_in_dense_10086, glam_args)
            _unvisited_nnz_delta_10281 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            _level_idx_local_10338 = Finch.Scalar{0, Int64}(0)
            __unvisited_nnz_delta_10281_local_10341 = Finch.Scalar{0, Int64}(0)
            (__G_T_10069_stored_10078, __G_T_10069_stored_10127, __G_T_10069_stored_10157, __frontier_10065_alt_10099, _G_T_10069, _G_stored_10074, _G_stored_10111, _G_stored_10141, _frontier_10065, _frontier_alt_10083, G, frontier, level, level_idx, unvisited, _unvisited_nnz_count_10075, ) = kernel_086762ef77ed4fe98793000a75c01a9c(level, _frontier_alt_10083, level_idx, unvisited, __G_T_10069_stored_10078, __G_T_10069_stored_10127, __G_T_10069_stored_10157, __frontier_10065_alt_10099, _G_T_10069, _G_stored_10074, _G_stored_10111, _G_stored_10141, _frontier_10065, G, frontier, _unvisited_nnz_count_10075, _unvisited_nnz_delta_10281, _level_idx_local_10338, __unvisited_nnz_delta_10281_local_10341, finch_size(level, 0), finch_size(level, 1))
            __unvisited_nnz_delta_10281_local_10341 = glam_release!(__unvisited_nnz_delta_10281_local_10341, glam_args)
            _level_idx_local_10338 = glam_release!(_level_idx_local_10338, glam_args)
            _unvisited_nnz_delta_10281 = glam_release!(_unvisited_nnz_delta_10281, glam_args)
            _frontier_stored_10070 = glam_nnz(_frontier_alt_10083, __frontier_alt_10083_nnz_count_10087, 0)
            _unvisited_size_10071 = glam_size(unvisited, 0)
            _frontier_stored_10072 = glam_nnz(_frontier_alt_10083, __frontier_alt_10083_nnz_count_10087, 1)
            _G_size_10073 = glam_size(G, 0)
            _unvisited_stored_10076 = glam_nnz(unvisited, _unvisited_nnz_count_10075, 1)
            __G_T_10069_size_10077 = glam_size(_G_T_10069, 0)
            _frontier_size_10079 = glam_size(_frontier_alt_10083, 1)
            _push_pull_cost_10080 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _push_pull_cost_10081 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _push_pull_condition_10082 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__G_T_10069_stored_10078, __G_T_10069_stored_10127, __G_T_10069_stored_10157, __frontier_10065_alt_10099, _G_T_10069, _G_stored_10074, _G_stored_10111, _G_stored_10141, _frontier_10065, _frontier_alt_10083, _push_pull_condition_10082, G, frontier, level, level_idx, unvisited, ) = kernel_0bd582b82ddd4351960dd1349ee9b03a(_frontier_stored_10070, _unvisited_size_10071, _frontier_stored_10072, _G_size_10073, _G_stored_10074, _unvisited_stored_10076, __G_T_10069_size_10077, __G_T_10069_stored_10078, _frontier_size_10079, __G_T_10069_stored_10127, __G_T_10069_stored_10157, __frontier_10065_alt_10099, _G_T_10069, _G_stored_10111, _G_stored_10141, _frontier_10065, _frontier_alt_10083, G, frontier, level, level_idx, unvisited, _push_pull_cost_10080, _push_pull_cost_10081, _push_pull_condition_10082)
            __G_T_10069_size_10077 = glam_release!(__G_T_10069_size_10077, glam_args)
            _G_size_10073 = glam_release!(_G_size_10073, glam_args)
            _frontier_size_10079 = glam_release!(_frontier_size_10079, glam_args)
            _frontier_stored_10070 = glam_release!(_frontier_stored_10070, glam_args)
            _frontier_stored_10072 = glam_release!(_frontier_stored_10072, glam_args)
            _push_pull_cost_10080 = glam_release!(_push_pull_cost_10080, glam_args)
            _push_pull_cost_10081 = glam_release!(_push_pull_cost_10081, glam_args)
            _unvisited_size_10071 = glam_release!(_unvisited_size_10071, glam_args)
            _unvisited_stored_10076 = glam_release!(_unvisited_stored_10076, glam_args)
            if _push_pull_condition_10082[]
                _push_pull_condition_10082 = glam_release!(_push_pull_condition_10082, glam_args)
                ___frontier_10065_alt_10099_size_10105 = glam_size(__frontier_10065_alt_10099, 0)
                ___frontier_10065_alt_10099_size_10106 = glam_size(__frontier_10065_alt_10099, 1)
                __frontier_alt_10083_size_10107 = glam_size(_frontier_alt_10083, 0)
                _unvisited_size_10108 = glam_size(unvisited, 0)
                __frontier_alt_10083_size_10109 = glam_size(_frontier_alt_10083, 1)
                _G_size_10110 = glam_size(G, 0)
                _unvisited_size_10112 = glam_size(unvisited, 1)
                __frontier_10065_est_10113 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                __frontier_10065_use_dense_10104 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_10069_stored_10078, __G_T_10069_stored_10127, __G_T_10069_stored_10157, __frontier_10065_alt_10099, __frontier_10065_use_dense_10104, _G_T_10069, _G_stored_10074, _G_stored_10111, _G_stored_10141, _frontier_10065, _frontier_alt_10083, G, frontier, level, level_idx, unvisited, ) = kernel_7d3ac34d15c84d0b85d582b06e3a98c5(__frontier_alt_10083_size_10107, _unvisited_size_10108, __frontier_alt_10083_size_10109, _G_size_10110, _G_stored_10111, _unvisited_size_10112, ___frontier_10065_alt_10099_size_10105, ___frontier_10065_alt_10099_size_10106, __G_T_10069_stored_10078, __G_T_10069_stored_10127, __G_T_10069_stored_10157, __frontier_10065_alt_10099, _G_T_10069, _G_stored_10074, _G_stored_10141, _frontier_10065, _frontier_alt_10083, G, frontier, level, level_idx, unvisited, __frontier_10065_est_10113, __frontier_10065_use_dense_10104)
                ___frontier_10065_alt_10099_size_10105 = glam_release!(___frontier_10065_alt_10099_size_10105, glam_args)
                ___frontier_10065_alt_10099_size_10106 = glam_release!(___frontier_10065_alt_10099_size_10106, glam_args)
                __frontier_10065_est_10113 = glam_release!(__frontier_10065_est_10113, glam_args)
                __frontier_alt_10083_size_10107 = glam_release!(__frontier_alt_10083_size_10107, glam_args)
                __frontier_alt_10083_size_10109 = glam_release!(__frontier_alt_10083_size_10109, glam_args)
                _G_size_10110 = glam_release!(_G_size_10110, glam_args)
                _unvisited_size_10108 = glam_release!(_unvisited_size_10108, glam_args)
                _unvisited_size_10112 = glam_release!(_unvisited_size_10112, glam_args)
                if __frontier_10065_use_dense_10104[]
                    ___frontier_10065_alt_10099_nnz_count_10103 = glam_release!(___frontier_10065_alt_10099_nnz_count_10103, glam_args)
                    __frontier_10065_alt_10099 = glam_release!(__frontier_10065_alt_10099, glam_args)
                    __frontier_10065_alt_10099 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_frontier_alt_10083, 0), finch_size(G, 1), ))
                    ___frontier_10065_alt_10099_nnz_count_10103 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    ____frontier_10065_alt_10099_nnz_count_10103_local_10590 = Finch.Scalar{0, Int64}(0)
                    (__G_T_10069_stored_10078, __G_T_10069_stored_10127, __G_T_10069_stored_10157, __frontier_10065_alt_10099, _G_T_10069, _G_stored_10074, _G_stored_10111, _G_stored_10141, _frontier_10065, _frontier_alt_10083, G, frontier, level, level_idx, unvisited, ___frontier_10065_alt_10099_nnz_count_10103, ) = kernel_af9d50fdaec44e6192a6fd4791175fea(_frontier_alt_10083, G, unvisited, __G_T_10069_stored_10078, __G_T_10069_stored_10127, __G_T_10069_stored_10157, _G_T_10069, _G_stored_10074, _G_stored_10111, _G_stored_10141, _frontier_10065, frontier, level, level_idx, __frontier_10065_alt_10099, ___frontier_10065_alt_10099_nnz_count_10103, ____frontier_10065_alt_10099_nnz_count_10103_local_10590, finch_size(_frontier_alt_10083, 0), finch_size(_frontier_alt_10083, 1), finch_size(G, 1))
                    ____frontier_10065_alt_10099_nnz_count_10103_local_10590 = glam_release!(____frontier_10065_alt_10099_nnz_count_10103_local_10590, glam_args)
                    __frontier_10065_use_dense_10104 = glam_release!(__frontier_10065_use_dense_10104, glam_args)
                    ___frontier_10065_alt_10099_stored_10114 = glam_nnz(__frontier_10065_alt_10099, ___frontier_10065_alt_10099_nnz_count_10103, 0)
                    ___frontier_10065_alt_10099_stored_10115 = glam_nnz(__frontier_10065_alt_10099, ___frontier_10065_alt_10099_nnz_count_10103, 1)
                    ___frontier_10065_alt_10099_size_10116 = glam_size(__frontier_10065_alt_10099, 0)
                    ___frontier_10065_alt_10099_size_10117 = glam_size(__frontier_10065_alt_10099, 1)
                    __frontier_10065_use_dense_10104 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __frontier_10065_to_sparse_10118 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_10069_stored_10078, __G_T_10069_stored_10127, __G_T_10069_stored_10157, __frontier_10065_alt_10099, __frontier_10065_to_sparse_10118, __frontier_10065_use_dense_10104, _G_T_10069, _G_stored_10074, _G_stored_10111, _G_stored_10141, _frontier_10065, _frontier_alt_10083, G, frontier, level, level_idx, unvisited, ) = kernel_f71bd1f820ed4c718b75cdbadc27fcec(___frontier_10065_alt_10099_stored_10114, ___frontier_10065_alt_10099_stored_10115, ___frontier_10065_alt_10099_size_10116, ___frontier_10065_alt_10099_size_10117, __G_T_10069_stored_10078, __G_T_10069_stored_10127, __G_T_10069_stored_10157, __frontier_10065_alt_10099, _G_T_10069, _G_stored_10074, _G_stored_10111, _G_stored_10141, _frontier_10065, _frontier_alt_10083, G, frontier, level, level_idx, unvisited, __frontier_10065_use_dense_10104, __frontier_10065_to_sparse_10118)
                    ___frontier_10065_alt_10099_size_10116 = glam_release!(___frontier_10065_alt_10099_size_10116, glam_args)
                    ___frontier_10065_alt_10099_size_10117 = glam_release!(___frontier_10065_alt_10099_size_10117, glam_args)
                    ___frontier_10065_alt_10099_stored_10114 = glam_release!(___frontier_10065_alt_10099_stored_10114, glam_args)
                    ___frontier_10065_alt_10099_stored_10115 = glam_release!(___frontier_10065_alt_10099_stored_10115, glam_args)
                    if __frontier_10065_to_sparse_10118[]
                        __frontier_10065_to_sparse_10118 = glam_release!(__frontier_10065_to_sparse_10118, glam_args)
                        _frontier_10065 = glam_release!(_frontier_10065, glam_args)
                        _frontier_10065 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_10065_alt_10099, 0), finch_size(__frontier_10065_alt_10099, 1), ))
                        (__G_T_10069_stored_10078, __G_T_10069_stored_10127, __G_T_10069_stored_10157, __frontier_10065_alt_10099, __frontier_10065_use_dense_10104, _G_T_10069, _G_stored_10074, _G_stored_10111, _G_stored_10141, _frontier_10065, _frontier_alt_10083, G, frontier, level, level_idx, unvisited, ) = kernel_29347950906d4d9ebb2c3aa5815526a5(__frontier_10065_alt_10099, __G_T_10069_stored_10078, __G_T_10069_stored_10127, __G_T_10069_stored_10157, __frontier_10065_use_dense_10104, _G_T_10069, _G_stored_10074, _G_stored_10111, _G_stored_10141, _frontier_alt_10083, G, frontier, level, level_idx, unvisited, _frontier_10065, finch_size(__frontier_10065_alt_10099, 0), finch_size(__frontier_10065_alt_10099, 1))
                    else
                        __frontier_10065_to_sparse_10118 = glam_release!(__frontier_10065_to_sparse_10118, glam_args)
                    end
                else
                    _frontier_10065 = glam_release!(_frontier_10065, glam_args)
                    _frontier_10065 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_frontier_alt_10083, 0), finch_size(G, 1), ))
                    (__G_T_10069_stored_10078, __G_T_10069_stored_10127, __G_T_10069_stored_10157, __frontier_10065_alt_10099, __frontier_10065_use_dense_10104, _G_T_10069, _G_stored_10074, _G_stored_10111, _G_stored_10141, _frontier_10065, _frontier_alt_10083, G, frontier, level, level_idx, unvisited, ) = kernel_b466e8a6973d4057bb86fa62b693c698(_frontier_alt_10083, G, unvisited, __G_T_10069_stored_10078, __G_T_10069_stored_10127, __G_T_10069_stored_10157, __frontier_10065_alt_10099, __frontier_10065_use_dense_10104, _G_T_10069, _G_stored_10074, _G_stored_10111, _G_stored_10141, frontier, level, level_idx, _frontier_10065, finch_size(_frontier_alt_10083, 0), finch_size(_frontier_alt_10083, 1), finch_size(G, 1))
                end
                __frontier_10065_in_dense_10102 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_10069_stored_10078, __G_T_10069_stored_10127, __G_T_10069_stored_10157, __frontier_10065_alt_10099, __frontier_10065_in_dense_10102, _G_T_10069, _G_stored_10074, _G_stored_10111, _G_stored_10141, _frontier_10065, _frontier_alt_10083, G, frontier, level, level_idx, unvisited, ) = kernel_56db6fb921fb40f5bbebc644f07309f0(__frontier_10065_use_dense_10104, __G_T_10069_stored_10078, __G_T_10069_stored_10127, __G_T_10069_stored_10157, __frontier_10065_alt_10099, _G_T_10069, _G_stored_10074, _G_stored_10111, _G_stored_10141, _frontier_10065, _frontier_alt_10083, G, frontier, level, level_idx, unvisited, __frontier_10065_in_dense_10102)
                __frontier_10065_use_dense_10104 = glam_release!(__frontier_10065_use_dense_10104, glam_args)
            else
                _push_pull_condition_10082 = glam_release!(_push_pull_condition_10082, glam_args)
                ___frontier_10065_alt_10099_size_10120 = glam_size(__frontier_10065_alt_10099, 0)
                ___frontier_10065_alt_10099_size_10121 = glam_size(__frontier_10065_alt_10099, 1)
                __frontier_alt_10083_size_10122 = glam_size(_frontier_alt_10083, 0)
                _unvisited_size_10123 = glam_size(unvisited, 0)
                __G_T_10069_size_10124 = glam_size(_G_T_10069, 0)
                _unvisited_size_10125 = glam_size(unvisited, 1)
                __frontier_alt_10083_size_10126 = glam_size(_frontier_alt_10083, 1)
                __frontier_10065_est_10128 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                __frontier_10065_use_dense_10119 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_10069_stored_10078, __G_T_10069_stored_10127, __G_T_10069_stored_10157, __frontier_10065_alt_10099, __frontier_10065_use_dense_10119, _G_T_10069, _G_stored_10074, _G_stored_10111, _G_stored_10141, _frontier_10065, _frontier_alt_10083, G, frontier, level, level_idx, unvisited, ) = kernel_a5f8567ba58c4a01bfad0d9a4cd0f083(__frontier_alt_10083_size_10122, _unvisited_size_10123, __G_T_10069_size_10124, _unvisited_size_10125, __frontier_alt_10083_size_10126, __G_T_10069_stored_10127, ___frontier_10065_alt_10099_size_10120, ___frontier_10065_alt_10099_size_10121, __G_T_10069_stored_10078, __G_T_10069_stored_10157, __frontier_10065_alt_10099, _G_T_10069, _G_stored_10074, _G_stored_10111, _G_stored_10141, _frontier_10065, _frontier_alt_10083, G, frontier, level, level_idx, unvisited, __frontier_10065_est_10128, __frontier_10065_use_dense_10119)
                ___frontier_10065_alt_10099_size_10120 = glam_release!(___frontier_10065_alt_10099_size_10120, glam_args)
                ___frontier_10065_alt_10099_size_10121 = glam_release!(___frontier_10065_alt_10099_size_10121, glam_args)
                __G_T_10069_size_10124 = glam_release!(__G_T_10069_size_10124, glam_args)
                __frontier_10065_est_10128 = glam_release!(__frontier_10065_est_10128, glam_args)
                __frontier_alt_10083_size_10122 = glam_release!(__frontier_alt_10083_size_10122, glam_args)
                __frontier_alt_10083_size_10126 = glam_release!(__frontier_alt_10083_size_10126, glam_args)
                _unvisited_size_10123 = glam_release!(_unvisited_size_10123, glam_args)
                _unvisited_size_10125 = glam_release!(_unvisited_size_10125, glam_args)
                if __frontier_10065_use_dense_10119[]
                    ___frontier_10065_alt_10099_nnz_count_10103 = glam_release!(___frontier_10065_alt_10099_nnz_count_10103, glam_args)
                    __frontier_10065_alt_10099 = glam_release!(__frontier_10065_alt_10099, glam_args)
                    __frontier_10065_alt_10099 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_frontier_alt_10083, 0), finch_size(_G_T_10069, 0), ))
                    ___frontier_10065_alt_10099_nnz_count_10103 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    _short_circuit_10866 = Finch.ShortCircuitScalar{false, Bool}()
                    ____frontier_10065_alt_10099_nnz_count_10103_local_10920 = Finch.Scalar{0, Int64}(0)
                    (__G_T_10069_stored_10078, __G_T_10069_stored_10127, __G_T_10069_stored_10157, __frontier_10065_alt_10099, _G_T_10069, _G_stored_10074, _G_stored_10111, _G_stored_10141, _frontier_10065, _frontier_alt_10083, G, frontier, level, level_idx, unvisited, ___frontier_10065_alt_10099_nnz_count_10103, ) = kernel_22b5069b25bf4149a2900118d8138ee9(_frontier_alt_10083, _G_T_10069, unvisited, __G_T_10069_stored_10078, __G_T_10069_stored_10127, __G_T_10069_stored_10157, _G_stored_10074, _G_stored_10111, _G_stored_10141, _frontier_10065, G, frontier, level, level_idx, __frontier_10065_alt_10099, ___frontier_10065_alt_10099_nnz_count_10103, _short_circuit_10866, ____frontier_10065_alt_10099_nnz_count_10103_local_10920, finch_size(_frontier_alt_10083, 0), finch_size(_frontier_alt_10083, 1), finch_size(_G_T_10069, 0))
                    ____frontier_10065_alt_10099_nnz_count_10103_local_10920 = glam_release!(____frontier_10065_alt_10099_nnz_count_10103_local_10920, glam_args)
                    __frontier_10065_use_dense_10119 = glam_release!(__frontier_10065_use_dense_10119, glam_args)
                    _short_circuit_10866 = glam_release!(_short_circuit_10866, glam_args)
                    ___frontier_10065_alt_10099_stored_10129 = glam_nnz(__frontier_10065_alt_10099, ___frontier_10065_alt_10099_nnz_count_10103, 0)
                    ___frontier_10065_alt_10099_stored_10130 = glam_nnz(__frontier_10065_alt_10099, ___frontier_10065_alt_10099_nnz_count_10103, 1)
                    ___frontier_10065_alt_10099_size_10131 = glam_size(__frontier_10065_alt_10099, 0)
                    ___frontier_10065_alt_10099_size_10132 = glam_size(__frontier_10065_alt_10099, 1)
                    __frontier_10065_use_dense_10119 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __frontier_10065_to_sparse_10133 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_10069_stored_10078, __G_T_10069_stored_10127, __G_T_10069_stored_10157, __frontier_10065_alt_10099, __frontier_10065_to_sparse_10133, __frontier_10065_use_dense_10119, _G_T_10069, _G_stored_10074, _G_stored_10111, _G_stored_10141, _frontier_10065, _frontier_alt_10083, G, frontier, level, level_idx, unvisited, ) = kernel_f71bd1f820ed4c718b75cdbadc27fcec(___frontier_10065_alt_10099_stored_10129, ___frontier_10065_alt_10099_stored_10130, ___frontier_10065_alt_10099_size_10131, ___frontier_10065_alt_10099_size_10132, __G_T_10069_stored_10078, __G_T_10069_stored_10127, __G_T_10069_stored_10157, __frontier_10065_alt_10099, _G_T_10069, _G_stored_10074, _G_stored_10111, _G_stored_10141, _frontier_10065, _frontier_alt_10083, G, frontier, level, level_idx, unvisited, __frontier_10065_use_dense_10119, __frontier_10065_to_sparse_10133)
                    ___frontier_10065_alt_10099_size_10131 = glam_release!(___frontier_10065_alt_10099_size_10131, glam_args)
                    ___frontier_10065_alt_10099_size_10132 = glam_release!(___frontier_10065_alt_10099_size_10132, glam_args)
                    ___frontier_10065_alt_10099_stored_10129 = glam_release!(___frontier_10065_alt_10099_stored_10129, glam_args)
                    ___frontier_10065_alt_10099_stored_10130 = glam_release!(___frontier_10065_alt_10099_stored_10130, glam_args)
                    if __frontier_10065_to_sparse_10133[]
                        __frontier_10065_to_sparse_10133 = glam_release!(__frontier_10065_to_sparse_10133, glam_args)
                        _frontier_10065 = glam_release!(_frontier_10065, glam_args)
                        _frontier_10065 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_10065_alt_10099, 0), finch_size(__frontier_10065_alt_10099, 1), ))
                        (__G_T_10069_stored_10078, __G_T_10069_stored_10127, __G_T_10069_stored_10157, __frontier_10065_alt_10099, __frontier_10065_use_dense_10119, _G_T_10069, _G_stored_10074, _G_stored_10111, _G_stored_10141, _frontier_10065, _frontier_alt_10083, G, frontier, level, level_idx, unvisited, ) = kernel_29347950906d4d9ebb2c3aa5815526a5(__frontier_10065_alt_10099, __G_T_10069_stored_10078, __G_T_10069_stored_10127, __G_T_10069_stored_10157, __frontier_10065_use_dense_10119, _G_T_10069, _G_stored_10074, _G_stored_10111, _G_stored_10141, _frontier_alt_10083, G, frontier, level, level_idx, unvisited, _frontier_10065, finch_size(__frontier_10065_alt_10099, 0), finch_size(__frontier_10065_alt_10099, 1))
                    else
                        __frontier_10065_to_sparse_10133 = glam_release!(__frontier_10065_to_sparse_10133, glam_args)
                    end
                else
                    _frontier_10065 = glam_release!(_frontier_10065, glam_args)
                    _frontier_10065 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_frontier_alt_10083, 0), finch_size(_G_T_10069, 0), ))
                    _short_circuit_10923 = Finch.ShortCircuitScalar{false, Bool}()
                    (__G_T_10069_stored_10078, __G_T_10069_stored_10127, __G_T_10069_stored_10157, __frontier_10065_alt_10099, __frontier_10065_use_dense_10119, _G_T_10069, _G_stored_10074, _G_stored_10111, _G_stored_10141, _frontier_10065, _frontier_alt_10083, G, frontier, level, level_idx, unvisited, ) = kernel_cc44f99a84ed42eb9c6b3a683760c5d0(_frontier_alt_10083, _G_T_10069, unvisited, __G_T_10069_stored_10078, __G_T_10069_stored_10127, __G_T_10069_stored_10157, __frontier_10065_alt_10099, __frontier_10065_use_dense_10119, _G_stored_10074, _G_stored_10111, _G_stored_10141, G, frontier, level, level_idx, _frontier_10065, _short_circuit_10923, finch_size(_frontier_alt_10083, 0), finch_size(_frontier_alt_10083, 1), finch_size(_G_T_10069, 0))
                    _short_circuit_10923 = glam_release!(_short_circuit_10923, glam_args)
                end
                __frontier_10065_in_dense_10102 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_10069_stored_10078, __G_T_10069_stored_10127, __G_T_10069_stored_10157, __frontier_10065_alt_10099, __frontier_10065_in_dense_10102, _G_T_10069, _G_stored_10074, _G_stored_10111, _G_stored_10141, _frontier_10065, _frontier_alt_10083, G, frontier, level, level_idx, unvisited, ) = kernel_56db6fb921fb40f5bbebc644f07309f0(__frontier_10065_use_dense_10119, __G_T_10069_stored_10078, __G_T_10069_stored_10127, __G_T_10069_stored_10157, __frontier_10065_alt_10099, _G_T_10069, _G_stored_10074, _G_stored_10111, _G_stored_10141, _frontier_10065, _frontier_alt_10083, G, frontier, level, level_idx, unvisited, __frontier_10065_in_dense_10102)
                __frontier_10065_use_dense_10119 = glam_release!(__frontier_10065_use_dense_10119, glam_args)
            end
        else
            _frontier_in_dense_10086 = glam_release!(_frontier_in_dense_10086, glam_args)
            _unvisited_nnz_delta_10344 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            _level_idx_local_10401 = Finch.Scalar{0, Int64}(0)
            __unvisited_nnz_delta_10344_local_10404 = Finch.Scalar{0, Int64}(0)
            (__G_T_10069_stored_10078, __G_T_10069_stored_10127, __G_T_10069_stored_10157, __frontier_10065_alt_10099, _G_T_10069, _G_stored_10074, _G_stored_10111, _G_stored_10141, _frontier_10065, _frontier_alt_10083, G, frontier, level, level_idx, unvisited, _unvisited_nnz_count_10075, ) = kernel_00be48dfe057403e9341a02ae65acb0d(level, frontier, level_idx, unvisited, __G_T_10069_stored_10078, __G_T_10069_stored_10127, __G_T_10069_stored_10157, __frontier_10065_alt_10099, _G_T_10069, _G_stored_10074, _G_stored_10111, _G_stored_10141, _frontier_10065, _frontier_alt_10083, G, _unvisited_nnz_count_10075, _unvisited_nnz_delta_10344, _level_idx_local_10401, __unvisited_nnz_delta_10344_local_10404, finch_size(level, 0), finch_size(level, 1))
            __unvisited_nnz_delta_10344_local_10404 = glam_release!(__unvisited_nnz_delta_10344_local_10404, glam_args)
            _level_idx_local_10401 = glam_release!(_level_idx_local_10401, glam_args)
            _unvisited_nnz_delta_10344 = glam_release!(_unvisited_nnz_delta_10344, glam_args)
            _frontier_stored_10070 = glam_dimension_size(frontier, 0)
            _unvisited_size_10071 = glam_size(unvisited, 0)
            _frontier_stored_10072 = glam_dimension_size(frontier, 1)
            _G_size_10073 = glam_size(G, 0)
            _unvisited_stored_10076 = glam_nnz(unvisited, _unvisited_nnz_count_10075, 1)
            __G_T_10069_size_10077 = glam_size(_G_T_10069, 0)
            _frontier_size_10079 = glam_size(frontier, 1)
            _push_pull_cost_10080 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _push_pull_cost_10081 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _push_pull_condition_10082 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__G_T_10069_stored_10078, __G_T_10069_stored_10127, __G_T_10069_stored_10157, __frontier_10065_alt_10099, _G_T_10069, _G_stored_10074, _G_stored_10111, _G_stored_10141, _frontier_10065, _frontier_alt_10083, _push_pull_condition_10082, G, frontier, level, level_idx, unvisited, ) = kernel_0bd582b82ddd4351960dd1349ee9b03a(_frontier_stored_10070, _unvisited_size_10071, _frontier_stored_10072, _G_size_10073, _G_stored_10074, _unvisited_stored_10076, __G_T_10069_size_10077, __G_T_10069_stored_10078, _frontier_size_10079, __G_T_10069_stored_10127, __G_T_10069_stored_10157, __frontier_10065_alt_10099, _G_T_10069, _G_stored_10111, _G_stored_10141, _frontier_10065, _frontier_alt_10083, G, frontier, level, level_idx, unvisited, _push_pull_cost_10080, _push_pull_cost_10081, _push_pull_condition_10082)
            __G_T_10069_size_10077 = glam_release!(__G_T_10069_size_10077, glam_args)
            _G_size_10073 = glam_release!(_G_size_10073, glam_args)
            _frontier_size_10079 = glam_release!(_frontier_size_10079, glam_args)
            _frontier_stored_10070 = glam_release!(_frontier_stored_10070, glam_args)
            _frontier_stored_10072 = glam_release!(_frontier_stored_10072, glam_args)
            _push_pull_cost_10080 = glam_release!(_push_pull_cost_10080, glam_args)
            _push_pull_cost_10081 = glam_release!(_push_pull_cost_10081, glam_args)
            _unvisited_size_10071 = glam_release!(_unvisited_size_10071, glam_args)
            _unvisited_stored_10076 = glam_release!(_unvisited_stored_10076, glam_args)
            if _push_pull_condition_10082[]
                _push_pull_condition_10082 = glam_release!(_push_pull_condition_10082, glam_args)
                ___frontier_10065_alt_10099_size_10135 = glam_size(__frontier_10065_alt_10099, 0)
                ___frontier_10065_alt_10099_size_10136 = glam_size(__frontier_10065_alt_10099, 1)
                _frontier_stored_10137 = glam_dimension_size(frontier, 0)
                _unvisited_size_10138 = glam_size(unvisited, 0)
                _frontier_stored_10139 = glam_dimension_size(frontier, 1)
                _G_size_10140 = glam_size(G, 0)
                _unvisited_size_10142 = glam_size(unvisited, 1)
                __frontier_10065_est_10143 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                __frontier_10065_use_dense_10134 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_10069_stored_10078, __G_T_10069_stored_10127, __G_T_10069_stored_10157, __frontier_10065_alt_10099, __frontier_10065_use_dense_10134, _G_T_10069, _G_stored_10074, _G_stored_10111, _G_stored_10141, _frontier_10065, _frontier_alt_10083, G, frontier, level, level_idx, unvisited, ) = kernel_a7caaf5de540454daee2c88dd7763bc0(_frontier_stored_10137, _unvisited_size_10138, _frontier_stored_10139, _G_size_10140, _G_stored_10141, _unvisited_size_10142, ___frontier_10065_alt_10099_size_10135, ___frontier_10065_alt_10099_size_10136, __G_T_10069_stored_10078, __G_T_10069_stored_10127, __G_T_10069_stored_10157, __frontier_10065_alt_10099, _G_T_10069, _G_stored_10074, _G_stored_10111, _frontier_10065, _frontier_alt_10083, G, frontier, level, level_idx, unvisited, __frontier_10065_est_10143, __frontier_10065_use_dense_10134)
                ___frontier_10065_alt_10099_size_10135 = glam_release!(___frontier_10065_alt_10099_size_10135, glam_args)
                ___frontier_10065_alt_10099_size_10136 = glam_release!(___frontier_10065_alt_10099_size_10136, glam_args)
                __frontier_10065_est_10143 = glam_release!(__frontier_10065_est_10143, glam_args)
                _G_size_10140 = glam_release!(_G_size_10140, glam_args)
                _frontier_stored_10137 = glam_release!(_frontier_stored_10137, glam_args)
                _frontier_stored_10139 = glam_release!(_frontier_stored_10139, glam_args)
                _unvisited_size_10138 = glam_release!(_unvisited_size_10138, glam_args)
                _unvisited_size_10142 = glam_release!(_unvisited_size_10142, glam_args)
                if __frontier_10065_use_dense_10134[]
                    ___frontier_10065_alt_10099_nnz_count_10103 = glam_release!(___frontier_10065_alt_10099_nnz_count_10103, glam_args)
                    __frontier_10065_alt_10099 = glam_release!(__frontier_10065_alt_10099, glam_args)
                    __frontier_10065_alt_10099 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(frontier, 0), finch_size(G, 1), ))
                    ___frontier_10065_alt_10099_nnz_count_10103 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    ____frontier_10065_alt_10099_nnz_count_10103_local_11318 = Finch.Scalar{0, Int64}(0)
                    (__G_T_10069_stored_10078, __G_T_10069_stored_10127, __G_T_10069_stored_10157, __frontier_10065_alt_10099, _G_T_10069, _G_stored_10074, _G_stored_10111, _G_stored_10141, _frontier_10065, _frontier_alt_10083, G, frontier, level, level_idx, unvisited, ___frontier_10065_alt_10099_nnz_count_10103, ) = kernel_21779a6855a641d1810592f50a73d60d(frontier, G, unvisited, __G_T_10069_stored_10078, __G_T_10069_stored_10127, __G_T_10069_stored_10157, _G_T_10069, _G_stored_10074, _G_stored_10111, _G_stored_10141, _frontier_10065, _frontier_alt_10083, level, level_idx, __frontier_10065_alt_10099, ___frontier_10065_alt_10099_nnz_count_10103, ____frontier_10065_alt_10099_nnz_count_10103_local_11318, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(G, 1))
                    ____frontier_10065_alt_10099_nnz_count_10103_local_11318 = glam_release!(____frontier_10065_alt_10099_nnz_count_10103_local_11318, glam_args)
                    __frontier_10065_use_dense_10134 = glam_release!(__frontier_10065_use_dense_10134, glam_args)
                    ___frontier_10065_alt_10099_stored_10144 = glam_nnz(__frontier_10065_alt_10099, ___frontier_10065_alt_10099_nnz_count_10103, 0)
                    ___frontier_10065_alt_10099_stored_10145 = glam_nnz(__frontier_10065_alt_10099, ___frontier_10065_alt_10099_nnz_count_10103, 1)
                    ___frontier_10065_alt_10099_size_10146 = glam_size(__frontier_10065_alt_10099, 0)
                    ___frontier_10065_alt_10099_size_10147 = glam_size(__frontier_10065_alt_10099, 1)
                    __frontier_10065_use_dense_10134 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __frontier_10065_to_sparse_10148 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_10069_stored_10078, __G_T_10069_stored_10127, __G_T_10069_stored_10157, __frontier_10065_alt_10099, __frontier_10065_to_sparse_10148, __frontier_10065_use_dense_10134, _G_T_10069, _G_stored_10074, _G_stored_10111, _G_stored_10141, _frontier_10065, _frontier_alt_10083, G, frontier, level, level_idx, unvisited, ) = kernel_f71bd1f820ed4c718b75cdbadc27fcec(___frontier_10065_alt_10099_stored_10144, ___frontier_10065_alt_10099_stored_10145, ___frontier_10065_alt_10099_size_10146, ___frontier_10065_alt_10099_size_10147, __G_T_10069_stored_10078, __G_T_10069_stored_10127, __G_T_10069_stored_10157, __frontier_10065_alt_10099, _G_T_10069, _G_stored_10074, _G_stored_10111, _G_stored_10141, _frontier_10065, _frontier_alt_10083, G, frontier, level, level_idx, unvisited, __frontier_10065_use_dense_10134, __frontier_10065_to_sparse_10148)
                    ___frontier_10065_alt_10099_size_10146 = glam_release!(___frontier_10065_alt_10099_size_10146, glam_args)
                    ___frontier_10065_alt_10099_size_10147 = glam_release!(___frontier_10065_alt_10099_size_10147, glam_args)
                    ___frontier_10065_alt_10099_stored_10144 = glam_release!(___frontier_10065_alt_10099_stored_10144, glam_args)
                    ___frontier_10065_alt_10099_stored_10145 = glam_release!(___frontier_10065_alt_10099_stored_10145, glam_args)
                    if __frontier_10065_to_sparse_10148[]
                        __frontier_10065_to_sparse_10148 = glam_release!(__frontier_10065_to_sparse_10148, glam_args)
                        _frontier_10065 = glam_release!(_frontier_10065, glam_args)
                        _frontier_10065 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_10065_alt_10099, 0), finch_size(__frontier_10065_alt_10099, 1), ))
                        (__G_T_10069_stored_10078, __G_T_10069_stored_10127, __G_T_10069_stored_10157, __frontier_10065_alt_10099, __frontier_10065_use_dense_10134, _G_T_10069, _G_stored_10074, _G_stored_10111, _G_stored_10141, _frontier_10065, _frontier_alt_10083, G, frontier, level, level_idx, unvisited, ) = kernel_29347950906d4d9ebb2c3aa5815526a5(__frontier_10065_alt_10099, __G_T_10069_stored_10078, __G_T_10069_stored_10127, __G_T_10069_stored_10157, __frontier_10065_use_dense_10134, _G_T_10069, _G_stored_10074, _G_stored_10111, _G_stored_10141, _frontier_alt_10083, G, frontier, level, level_idx, unvisited, _frontier_10065, finch_size(__frontier_10065_alt_10099, 0), finch_size(__frontier_10065_alt_10099, 1))
                    else
                        __frontier_10065_to_sparse_10148 = glam_release!(__frontier_10065_to_sparse_10148, glam_args)
                    end
                else
                    _frontier_10065 = glam_release!(_frontier_10065, glam_args)
                    _frontier_10065 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(frontier, 0), finch_size(G, 1), ))
                    (__G_T_10069_stored_10078, __G_T_10069_stored_10127, __G_T_10069_stored_10157, __frontier_10065_alt_10099, __frontier_10065_use_dense_10134, _G_T_10069, _G_stored_10074, _G_stored_10111, _G_stored_10141, _frontier_10065, _frontier_alt_10083, G, frontier, level, level_idx, unvisited, ) = kernel_5af132391bf94dc487a84212dac48ddc(frontier, G, unvisited, __G_T_10069_stored_10078, __G_T_10069_stored_10127, __G_T_10069_stored_10157, __frontier_10065_alt_10099, __frontier_10065_use_dense_10134, _G_T_10069, _G_stored_10074, _G_stored_10111, _G_stored_10141, _frontier_alt_10083, level, level_idx, _frontier_10065, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(G, 1))
                end
                __frontier_10065_in_dense_10102 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_10069_stored_10078, __G_T_10069_stored_10127, __G_T_10069_stored_10157, __frontier_10065_alt_10099, __frontier_10065_in_dense_10102, _G_T_10069, _G_stored_10074, _G_stored_10111, _G_stored_10141, _frontier_10065, _frontier_alt_10083, G, frontier, level, level_idx, unvisited, ) = kernel_56db6fb921fb40f5bbebc644f07309f0(__frontier_10065_use_dense_10134, __G_T_10069_stored_10078, __G_T_10069_stored_10127, __G_T_10069_stored_10157, __frontier_10065_alt_10099, _G_T_10069, _G_stored_10074, _G_stored_10111, _G_stored_10141, _frontier_10065, _frontier_alt_10083, G, frontier, level, level_idx, unvisited, __frontier_10065_in_dense_10102)
                __frontier_10065_use_dense_10134 = glam_release!(__frontier_10065_use_dense_10134, glam_args)
            else
                _push_pull_condition_10082 = glam_release!(_push_pull_condition_10082, glam_args)
                ___frontier_10065_alt_10099_size_10150 = glam_size(__frontier_10065_alt_10099, 0)
                ___frontier_10065_alt_10099_size_10151 = glam_size(__frontier_10065_alt_10099, 1)
                _frontier_stored_10152 = glam_dimension_size(frontier, 0)
                _unvisited_size_10153 = glam_size(unvisited, 0)
                __G_T_10069_size_10154 = glam_size(_G_T_10069, 0)
                _unvisited_size_10155 = glam_size(unvisited, 1)
                _frontier_stored_10156 = glam_dimension_size(frontier, 1)
                _frontier_size_10158 = glam_size(frontier, 1)
                __frontier_10065_est_10159 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                __frontier_10065_use_dense_10149 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_10069_stored_10078, __G_T_10069_stored_10127, __G_T_10069_stored_10157, __frontier_10065_alt_10099, __frontier_10065_use_dense_10149, _G_T_10069, _G_stored_10074, _G_stored_10111, _G_stored_10141, _frontier_10065, _frontier_alt_10083, G, frontier, level, level_idx, unvisited, ) = kernel_7781811d0bcf4c09b4b516b40bd0fa1b(_frontier_stored_10152, _unvisited_size_10153, __G_T_10069_size_10154, _unvisited_size_10155, _frontier_stored_10156, __G_T_10069_stored_10157, _frontier_size_10158, ___frontier_10065_alt_10099_size_10150, ___frontier_10065_alt_10099_size_10151, __G_T_10069_stored_10078, __G_T_10069_stored_10127, __frontier_10065_alt_10099, _G_T_10069, _G_stored_10074, _G_stored_10111, _G_stored_10141, _frontier_10065, _frontier_alt_10083, G, frontier, level, level_idx, unvisited, __frontier_10065_est_10159, __frontier_10065_use_dense_10149)
                ___frontier_10065_alt_10099_size_10150 = glam_release!(___frontier_10065_alt_10099_size_10150, glam_args)
                ___frontier_10065_alt_10099_size_10151 = glam_release!(___frontier_10065_alt_10099_size_10151, glam_args)
                __G_T_10069_size_10154 = glam_release!(__G_T_10069_size_10154, glam_args)
                __frontier_10065_est_10159 = glam_release!(__frontier_10065_est_10159, glam_args)
                _frontier_size_10158 = glam_release!(_frontier_size_10158, glam_args)
                _frontier_stored_10152 = glam_release!(_frontier_stored_10152, glam_args)
                _frontier_stored_10156 = glam_release!(_frontier_stored_10156, glam_args)
                _unvisited_size_10153 = glam_release!(_unvisited_size_10153, glam_args)
                _unvisited_size_10155 = glam_release!(_unvisited_size_10155, glam_args)
                if __frontier_10065_use_dense_10149[]
                    ___frontier_10065_alt_10099_nnz_count_10103 = glam_release!(___frontier_10065_alt_10099_nnz_count_10103, glam_args)
                    __frontier_10065_alt_10099 = glam_release!(__frontier_10065_alt_10099, glam_args)
                    __frontier_10065_alt_10099 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(frontier, 0), finch_size(_G_T_10069, 0), ))
                    ___frontier_10065_alt_10099_nnz_count_10103 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    _short_circuit_11596 = Finch.ShortCircuitScalar{false, Bool}()
                    ____frontier_10065_alt_10099_nnz_count_10103_local_11650 = Finch.Scalar{0, Int64}(0)
                    (__G_T_10069_stored_10078, __G_T_10069_stored_10127, __G_T_10069_stored_10157, __frontier_10065_alt_10099, _G_T_10069, _G_stored_10074, _G_stored_10111, _G_stored_10141, _frontier_10065, _frontier_alt_10083, G, frontier, level, level_idx, unvisited, ___frontier_10065_alt_10099_nnz_count_10103, ) = kernel_4c2e7996f97748069ada83ca4c47326e(frontier, _G_T_10069, unvisited, __G_T_10069_stored_10078, __G_T_10069_stored_10127, __G_T_10069_stored_10157, _G_stored_10074, _G_stored_10111, _G_stored_10141, _frontier_10065, _frontier_alt_10083, G, level, level_idx, __frontier_10065_alt_10099, ___frontier_10065_alt_10099_nnz_count_10103, _short_circuit_11596, ____frontier_10065_alt_10099_nnz_count_10103_local_11650, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(_G_T_10069, 0))
                    ____frontier_10065_alt_10099_nnz_count_10103_local_11650 = glam_release!(____frontier_10065_alt_10099_nnz_count_10103_local_11650, glam_args)
                    __frontier_10065_use_dense_10149 = glam_release!(__frontier_10065_use_dense_10149, glam_args)
                    _short_circuit_11596 = glam_release!(_short_circuit_11596, glam_args)
                    ___frontier_10065_alt_10099_stored_10160 = glam_nnz(__frontier_10065_alt_10099, ___frontier_10065_alt_10099_nnz_count_10103, 0)
                    ___frontier_10065_alt_10099_stored_10161 = glam_nnz(__frontier_10065_alt_10099, ___frontier_10065_alt_10099_nnz_count_10103, 1)
                    ___frontier_10065_alt_10099_size_10162 = glam_size(__frontier_10065_alt_10099, 0)
                    ___frontier_10065_alt_10099_size_10163 = glam_size(__frontier_10065_alt_10099, 1)
                    __frontier_10065_use_dense_10149 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __frontier_10065_to_sparse_10164 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_10069_stored_10078, __G_T_10069_stored_10127, __G_T_10069_stored_10157, __frontier_10065_alt_10099, __frontier_10065_to_sparse_10164, __frontier_10065_use_dense_10149, _G_T_10069, _G_stored_10074, _G_stored_10111, _G_stored_10141, _frontier_10065, _frontier_alt_10083, G, frontier, level, level_idx, unvisited, ) = kernel_f71bd1f820ed4c718b75cdbadc27fcec(___frontier_10065_alt_10099_stored_10160, ___frontier_10065_alt_10099_stored_10161, ___frontier_10065_alt_10099_size_10162, ___frontier_10065_alt_10099_size_10163, __G_T_10069_stored_10078, __G_T_10069_stored_10127, __G_T_10069_stored_10157, __frontier_10065_alt_10099, _G_T_10069, _G_stored_10074, _G_stored_10111, _G_stored_10141, _frontier_10065, _frontier_alt_10083, G, frontier, level, level_idx, unvisited, __frontier_10065_use_dense_10149, __frontier_10065_to_sparse_10164)
                    ___frontier_10065_alt_10099_size_10162 = glam_release!(___frontier_10065_alt_10099_size_10162, glam_args)
                    ___frontier_10065_alt_10099_size_10163 = glam_release!(___frontier_10065_alt_10099_size_10163, glam_args)
                    ___frontier_10065_alt_10099_stored_10160 = glam_release!(___frontier_10065_alt_10099_stored_10160, glam_args)
                    ___frontier_10065_alt_10099_stored_10161 = glam_release!(___frontier_10065_alt_10099_stored_10161, glam_args)
                    if __frontier_10065_to_sparse_10164[]
                        __frontier_10065_to_sparse_10164 = glam_release!(__frontier_10065_to_sparse_10164, glam_args)
                        _frontier_10065 = glam_release!(_frontier_10065, glam_args)
                        _frontier_10065 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_10065_alt_10099, 0), finch_size(__frontier_10065_alt_10099, 1), ))
                        (__G_T_10069_stored_10078, __G_T_10069_stored_10127, __G_T_10069_stored_10157, __frontier_10065_alt_10099, __frontier_10065_use_dense_10149, _G_T_10069, _G_stored_10074, _G_stored_10111, _G_stored_10141, _frontier_10065, _frontier_alt_10083, G, frontier, level, level_idx, unvisited, ) = kernel_29347950906d4d9ebb2c3aa5815526a5(__frontier_10065_alt_10099, __G_T_10069_stored_10078, __G_T_10069_stored_10127, __G_T_10069_stored_10157, __frontier_10065_use_dense_10149, _G_T_10069, _G_stored_10074, _G_stored_10111, _G_stored_10141, _frontier_alt_10083, G, frontier, level, level_idx, unvisited, _frontier_10065, finch_size(__frontier_10065_alt_10099, 0), finch_size(__frontier_10065_alt_10099, 1))
                    else
                        __frontier_10065_to_sparse_10164 = glam_release!(__frontier_10065_to_sparse_10164, glam_args)
                    end
                else
                    _frontier_10065 = glam_release!(_frontier_10065, glam_args)
                    _frontier_10065 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(frontier, 0), finch_size(_G_T_10069, 0), ))
                    _short_circuit_11653 = Finch.ShortCircuitScalar{false, Bool}()
                    (__G_T_10069_stored_10078, __G_T_10069_stored_10127, __G_T_10069_stored_10157, __frontier_10065_alt_10099, __frontier_10065_use_dense_10149, _G_T_10069, _G_stored_10074, _G_stored_10111, _G_stored_10141, _frontier_10065, _frontier_alt_10083, G, frontier, level, level_idx, unvisited, ) = kernel_3ad25d1475244375b466c27ed8bf4ca6(frontier, _G_T_10069, unvisited, __G_T_10069_stored_10078, __G_T_10069_stored_10127, __G_T_10069_stored_10157, __frontier_10065_alt_10099, __frontier_10065_use_dense_10149, _G_stored_10074, _G_stored_10111, _G_stored_10141, _frontier_alt_10083, G, level, level_idx, _frontier_10065, _short_circuit_11653, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(_G_T_10069, 0))
                    _short_circuit_11653 = glam_release!(_short_circuit_11653, glam_args)
                end
                __frontier_10065_in_dense_10102 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_10069_stored_10078, __G_T_10069_stored_10127, __G_T_10069_stored_10157, __frontier_10065_alt_10099, __frontier_10065_in_dense_10102, _G_T_10069, _G_stored_10074, _G_stored_10111, _G_stored_10141, _frontier_10065, _frontier_alt_10083, G, frontier, level, level_idx, unvisited, ) = kernel_56db6fb921fb40f5bbebc644f07309f0(__frontier_10065_use_dense_10149, __G_T_10069_stored_10078, __G_T_10069_stored_10127, __G_T_10069_stored_10157, __frontier_10065_alt_10099, _G_T_10069, _G_stored_10074, _G_stored_10111, _G_stored_10141, _frontier_10065, _frontier_alt_10083, G, frontier, level, level_idx, unvisited, __frontier_10065_in_dense_10102)
                __frontier_10065_use_dense_10149 = glam_release!(__frontier_10065_use_dense_10149, glam_args)
            end
        end
        __frontier_alt_10083_size_10089 = glam_size(_frontier_alt_10083, 0)
        __frontier_alt_10083_size_10090 = glam_size(_frontier_alt_10083, 1)
        if __frontier_10065_in_dense_10102[]
            __frontier_10065_stored_10091 = glam_nnz(__frontier_10065_alt_10099, ___frontier_10065_alt_10099_nnz_count_10103, 0)
            __frontier_10065_stored_10092 = glam_nnz(__frontier_10065_alt_10099, ___frontier_10065_alt_10099_nnz_count_10103, 1)
            _frontier_est_10093 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _frontier_use_dense_10088 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__G_T_10069_stored_10078, __G_T_10069_stored_10127, __G_T_10069_stored_10157, __frontier_10065_alt_10099, __frontier_10065_in_dense_10102, _G_T_10069, _G_stored_10074, _G_stored_10111, _G_stored_10141, _frontier_10065, _frontier_alt_10083, _frontier_use_dense_10088, G, frontier, level, level_idx, unvisited, ) = kernel_7359e142787b459abe4d0adb091ca101(__frontier_10065_stored_10091, __frontier_10065_stored_10092, __frontier_alt_10083_size_10089, __frontier_alt_10083_size_10090, __G_T_10069_stored_10078, __G_T_10069_stored_10127, __G_T_10069_stored_10157, __frontier_10065_alt_10099, __frontier_10065_in_dense_10102, _G_T_10069, _G_stored_10074, _G_stored_10111, _G_stored_10141, _frontier_10065, _frontier_alt_10083, G, frontier, level, level_idx, unvisited, _frontier_est_10093, _frontier_use_dense_10088)
            __frontier_10065_stored_10091 = glam_release!(__frontier_10065_stored_10091, glam_args)
            __frontier_10065_stored_10092 = glam_release!(__frontier_10065_stored_10092, glam_args)
            __frontier_alt_10083_size_10089 = glam_release!(__frontier_alt_10083_size_10089, glam_args)
            __frontier_alt_10083_size_10090 = glam_release!(__frontier_alt_10083_size_10090, glam_args)
            _frontier_est_10093 = glam_release!(_frontier_est_10093, glam_args)
            if _frontier_use_dense_10088[]
                __frontier_alt_10083_nnz_count_10087 = glam_release!(__frontier_alt_10083_nnz_count_10087, glam_args)
                _frontier_alt_10083 = glam_release!(_frontier_alt_10083, glam_args)
                _frontier_alt_10083 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(__frontier_10065_alt_10099, 0), finch_size(__frontier_10065_alt_10099, 1), ))
                __frontier_alt_10083_nnz_count_10087 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                ___frontier_alt_10083_nnz_count_10087_local_12029 = Finch.Scalar{0, Int64}(0)
                (__G_T_10069_stored_10078, __G_T_10069_stored_10127, __G_T_10069_stored_10157, __frontier_10065_alt_10099, __frontier_10065_in_dense_10102, _G_T_10069, _G_stored_10074, _G_stored_10111, _G_stored_10141, _frontier_10065, _frontier_alt_10083, G, frontier, level, level_idx, unvisited, __frontier_alt_10083_nnz_count_10087, ) = kernel_9e0ffacda81a47cd8cf5b3b309afa8f1(__frontier_10065_alt_10099, __G_T_10069_stored_10078, __G_T_10069_stored_10127, __G_T_10069_stored_10157, __frontier_10065_in_dense_10102, _G_T_10069, _G_stored_10074, _G_stored_10111, _G_stored_10141, _frontier_10065, G, frontier, level, level_idx, unvisited, _frontier_alt_10083, __frontier_alt_10083_nnz_count_10087, ___frontier_alt_10083_nnz_count_10087_local_12029, finch_size(__frontier_10065_alt_10099, 0), finch_size(__frontier_10065_alt_10099, 1))
                ___frontier_alt_10083_nnz_count_10087_local_12029 = glam_release!(___frontier_alt_10083_nnz_count_10087_local_12029, glam_args)
                _frontier_use_dense_10088 = glam_release!(_frontier_use_dense_10088, glam_args)
                __frontier_alt_10083_stored_10094 = glam_nnz(_frontier_alt_10083, __frontier_alt_10083_nnz_count_10087, 0)
                __frontier_alt_10083_stored_10095 = glam_nnz(_frontier_alt_10083, __frontier_alt_10083_nnz_count_10087, 1)
                __frontier_alt_10083_size_10096 = glam_size(_frontier_alt_10083, 0)
                __frontier_alt_10083_size_10097 = glam_size(_frontier_alt_10083, 1)
                _frontier_use_dense_10088 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _frontier_to_sparse_10098 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_10069_stored_10078, __G_T_10069_stored_10127, __G_T_10069_stored_10157, __frontier_10065_alt_10099, __frontier_10065_in_dense_10102, _G_T_10069, _G_stored_10074, _G_stored_10111, _G_stored_10141, _frontier_10065, _frontier_alt_10083, _frontier_to_sparse_10098, _frontier_use_dense_10088, G, frontier, level, level_idx, unvisited, ) = kernel_038f2315a67a4455a1f35a528e076990(__frontier_alt_10083_stored_10094, __frontier_alt_10083_stored_10095, __frontier_alt_10083_size_10096, __frontier_alt_10083_size_10097, __G_T_10069_stored_10078, __G_T_10069_stored_10127, __G_T_10069_stored_10157, __frontier_10065_alt_10099, __frontier_10065_in_dense_10102, _G_T_10069, _G_stored_10074, _G_stored_10111, _G_stored_10141, _frontier_10065, _frontier_alt_10083, G, frontier, level, level_idx, unvisited, _frontier_use_dense_10088, _frontier_to_sparse_10098)
                __frontier_alt_10083_size_10096 = glam_release!(__frontier_alt_10083_size_10096, glam_args)
                __frontier_alt_10083_size_10097 = glam_release!(__frontier_alt_10083_size_10097, glam_args)
                __frontier_alt_10083_stored_10094 = glam_release!(__frontier_alt_10083_stored_10094, glam_args)
                __frontier_alt_10083_stored_10095 = glam_release!(__frontier_alt_10083_stored_10095, glam_args)
                if _frontier_to_sparse_10098[]
                    _frontier_to_sparse_10098 = glam_release!(_frontier_to_sparse_10098, glam_args)
                    frontier = glam_release!(frontier, glam_args)
                    frontier = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_10065_alt_10099, 0), finch_size(__frontier_10065_alt_10099, 1), ))
                    (__G_T_10069_stored_10078, __G_T_10069_stored_10127, __G_T_10069_stored_10157, __frontier_10065_alt_10099, __frontier_10065_in_dense_10102, _G_T_10069, _G_stored_10074, _G_stored_10111, _G_stored_10141, _frontier_10065, _frontier_alt_10083, _frontier_use_dense_10088, G, frontier, level, level_idx, unvisited, ) = kernel_d46c13a4fcab4b2b84479a261b28bf44(__frontier_10065_alt_10099, __G_T_10069_stored_10078, __G_T_10069_stored_10127, __G_T_10069_stored_10157, __frontier_10065_in_dense_10102, _G_T_10069, _G_stored_10074, _G_stored_10111, _G_stored_10141, _frontier_10065, _frontier_alt_10083, _frontier_use_dense_10088, G, level, level_idx, unvisited, frontier, finch_size(__frontier_10065_alt_10099, 0), finch_size(__frontier_10065_alt_10099, 1))
                else
                    _frontier_to_sparse_10098 = glam_release!(_frontier_to_sparse_10098, glam_args)
                end
            else
                frontier = glam_release!(frontier, glam_args)
                frontier = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_10065_alt_10099, 0), finch_size(__frontier_10065_alt_10099, 1), ))
                (__G_T_10069_stored_10078, __G_T_10069_stored_10127, __G_T_10069_stored_10157, __frontier_10065_alt_10099, __frontier_10065_in_dense_10102, _G_T_10069, _G_stored_10074, _G_stored_10111, _G_stored_10141, _frontier_10065, _frontier_alt_10083, _frontier_use_dense_10088, G, frontier, level, level_idx, unvisited, ) = kernel_d46c13a4fcab4b2b84479a261b28bf44(__frontier_10065_alt_10099, __G_T_10069_stored_10078, __G_T_10069_stored_10127, __G_T_10069_stored_10157, __frontier_10065_in_dense_10102, _G_T_10069, _G_stored_10074, _G_stored_10111, _G_stored_10141, _frontier_10065, _frontier_alt_10083, _frontier_use_dense_10088, G, level, level_idx, unvisited, frontier, finch_size(__frontier_10065_alt_10099, 0), finch_size(__frontier_10065_alt_10099, 1))
            end
        else
            __frontier_10065_stored_10091 = glam_dimension_size(_frontier_10065, 0)
            __frontier_10065_stored_10092 = glam_dimension_size(_frontier_10065, 1)
            _frontier_est_10093 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _frontier_use_dense_10088 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__G_T_10069_stored_10078, __G_T_10069_stored_10127, __G_T_10069_stored_10157, __frontier_10065_alt_10099, __frontier_10065_in_dense_10102, _G_T_10069, _G_stored_10074, _G_stored_10111, _G_stored_10141, _frontier_10065, _frontier_alt_10083, _frontier_use_dense_10088, G, frontier, level, level_idx, unvisited, ) = kernel_7359e142787b459abe4d0adb091ca101(__frontier_10065_stored_10091, __frontier_10065_stored_10092, __frontier_alt_10083_size_10089, __frontier_alt_10083_size_10090, __G_T_10069_stored_10078, __G_T_10069_stored_10127, __G_T_10069_stored_10157, __frontier_10065_alt_10099, __frontier_10065_in_dense_10102, _G_T_10069, _G_stored_10074, _G_stored_10111, _G_stored_10141, _frontier_10065, _frontier_alt_10083, G, frontier, level, level_idx, unvisited, _frontier_est_10093, _frontier_use_dense_10088)
            __frontier_10065_stored_10091 = glam_release!(__frontier_10065_stored_10091, glam_args)
            __frontier_10065_stored_10092 = glam_release!(__frontier_10065_stored_10092, glam_args)
            __frontier_alt_10083_size_10089 = glam_release!(__frontier_alt_10083_size_10089, glam_args)
            __frontier_alt_10083_size_10090 = glam_release!(__frontier_alt_10083_size_10090, glam_args)
            _frontier_est_10093 = glam_release!(_frontier_est_10093, glam_args)
            if _frontier_use_dense_10088[]
                __frontier_alt_10083_nnz_count_10087 = glam_release!(__frontier_alt_10083_nnz_count_10087, glam_args)
                _frontier_alt_10083 = glam_release!(_frontier_alt_10083, glam_args)
                _frontier_alt_10083 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_frontier_10065, 0), finch_size(_frontier_10065, 1), ))
                __frontier_alt_10083_nnz_count_10087 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                ___frontier_alt_10083_nnz_count_10087_local_12308 = Finch.Scalar{0, Int64}(0)
                (__G_T_10069_stored_10078, __G_T_10069_stored_10127, __G_T_10069_stored_10157, __frontier_10065_alt_10099, __frontier_10065_in_dense_10102, _G_T_10069, _G_stored_10074, _G_stored_10111, _G_stored_10141, _frontier_10065, _frontier_alt_10083, G, frontier, level, level_idx, unvisited, __frontier_alt_10083_nnz_count_10087, ) = kernel_9281f6f7620045d89b5cb261686e6a46(_frontier_10065, __G_T_10069_stored_10078, __G_T_10069_stored_10127, __G_T_10069_stored_10157, __frontier_10065_alt_10099, __frontier_10065_in_dense_10102, _G_T_10069, _G_stored_10074, _G_stored_10111, _G_stored_10141, G, frontier, level, level_idx, unvisited, _frontier_alt_10083, __frontier_alt_10083_nnz_count_10087, ___frontier_alt_10083_nnz_count_10087_local_12308, finch_size(_frontier_10065, 0), finch_size(_frontier_10065, 1))
                ___frontier_alt_10083_nnz_count_10087_local_12308 = glam_release!(___frontier_alt_10083_nnz_count_10087_local_12308, glam_args)
                _frontier_use_dense_10088 = glam_release!(_frontier_use_dense_10088, glam_args)
                __frontier_alt_10083_stored_10094 = glam_nnz(_frontier_alt_10083, __frontier_alt_10083_nnz_count_10087, 0)
                __frontier_alt_10083_stored_10095 = glam_nnz(_frontier_alt_10083, __frontier_alt_10083_nnz_count_10087, 1)
                __frontier_alt_10083_size_10096 = glam_size(_frontier_alt_10083, 0)
                __frontier_alt_10083_size_10097 = glam_size(_frontier_alt_10083, 1)
                _frontier_use_dense_10088 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _frontier_to_sparse_10098 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_10069_stored_10078, __G_T_10069_stored_10127, __G_T_10069_stored_10157, __frontier_10065_alt_10099, __frontier_10065_in_dense_10102, _G_T_10069, _G_stored_10074, _G_stored_10111, _G_stored_10141, _frontier_10065, _frontier_alt_10083, _frontier_to_sparse_10098, _frontier_use_dense_10088, G, frontier, level, level_idx, unvisited, ) = kernel_038f2315a67a4455a1f35a528e076990(__frontier_alt_10083_stored_10094, __frontier_alt_10083_stored_10095, __frontier_alt_10083_size_10096, __frontier_alt_10083_size_10097, __G_T_10069_stored_10078, __G_T_10069_stored_10127, __G_T_10069_stored_10157, __frontier_10065_alt_10099, __frontier_10065_in_dense_10102, _G_T_10069, _G_stored_10074, _G_stored_10111, _G_stored_10141, _frontier_10065, _frontier_alt_10083, G, frontier, level, level_idx, unvisited, _frontier_use_dense_10088, _frontier_to_sparse_10098)
                __frontier_alt_10083_size_10096 = glam_release!(__frontier_alt_10083_size_10096, glam_args)
                __frontier_alt_10083_size_10097 = glam_release!(__frontier_alt_10083_size_10097, glam_args)
                __frontier_alt_10083_stored_10094 = glam_release!(__frontier_alt_10083_stored_10094, glam_args)
                __frontier_alt_10083_stored_10095 = glam_release!(__frontier_alt_10083_stored_10095, glam_args)
                if _frontier_to_sparse_10098[]
                    _frontier_to_sparse_10098 = glam_release!(_frontier_to_sparse_10098, glam_args)
                    frontier = glam_release!(frontier, glam_args)
                    frontier = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_frontier_alt_10083, 0), finch_size(_frontier_alt_10083, 1), ))
                    (__G_T_10069_stored_10078, __G_T_10069_stored_10127, __G_T_10069_stored_10157, __frontier_10065_alt_10099, __frontier_10065_in_dense_10102, _G_T_10069, _G_stored_10074, _G_stored_10111, _G_stored_10141, _frontier_10065, _frontier_alt_10083, _frontier_use_dense_10088, G, frontier, level, level_idx, unvisited, ) = kernel_9048ccedbff24c349e77c4c817e02e79(_frontier_alt_10083, __G_T_10069_stored_10078, __G_T_10069_stored_10127, __G_T_10069_stored_10157, __frontier_10065_alt_10099, __frontier_10065_in_dense_10102, _G_T_10069, _G_stored_10074, _G_stored_10111, _G_stored_10141, _frontier_10065, _frontier_use_dense_10088, G, level, level_idx, unvisited, frontier, finch_size(_frontier_alt_10083, 0), finch_size(_frontier_alt_10083, 1))
                else
                    _frontier_to_sparse_10098 = glam_release!(_frontier_to_sparse_10098, glam_args)
                end
            else
                frontier = glam_release!(frontier, glam_args)
                frontier = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_frontier_10065, 0), finch_size(_frontier_10065, 1), ))
                (__G_T_10069_stored_10078, __G_T_10069_stored_10127, __G_T_10069_stored_10157, __frontier_10065_alt_10099, __frontier_10065_in_dense_10102, _G_T_10069, _G_stored_10074, _G_stored_10111, _G_stored_10141, _frontier_10065, _frontier_alt_10083, _frontier_use_dense_10088, G, frontier, level, level_idx, unvisited, ) = kernel_03f9d6f8d88f4af589db706d99886455(_frontier_10065, __G_T_10069_stored_10078, __G_T_10069_stored_10127, __G_T_10069_stored_10157, __frontier_10065_alt_10099, __frontier_10065_in_dense_10102, _G_T_10069, _G_stored_10074, _G_stored_10111, _G_stored_10141, _frontier_alt_10083, _frontier_use_dense_10088, G, level, level_idx, unvisited, frontier, finch_size(_frontier_10065, 0), finch_size(_frontier_10065, 1))
            end
        end
        _frontier_in_dense_10086 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (__G_T_10069_stored_10078, __G_T_10069_stored_10127, __G_T_10069_stored_10157, __frontier_10065_alt_10099, __frontier_10065_in_dense_10102, _G_T_10069, _G_stored_10074, _G_stored_10111, _G_stored_10141, _frontier_10065, _frontier_alt_10083, _frontier_in_dense_10086, _frontier_use_dense_10088, G, frontier, level, level_idx, unvisited, ) = kernel_4e1e24e16e4547d4aac184bdb75ac72e(_frontier_use_dense_10088, level_idx, __G_T_10069_stored_10078, __G_T_10069_stored_10127, __G_T_10069_stored_10157, __frontier_10065_alt_10099, __frontier_10065_in_dense_10102, _G_T_10069, _G_stored_10074, _G_stored_10111, _G_stored_10141, _frontier_10065, _frontier_alt_10083, G, frontier, level, unvisited, _frontier_in_dense_10086)
        if _frontier_use_dense_10088[]
            _frontier_use_dense_10088 = glam_release!(_frontier_use_dense_10088, glam_args)
            __frontier_alt_10083_stored_10165 = glam_nnz(_frontier_alt_10083, __frontier_alt_10083_nnz_count_10087, 1)
            nonempty = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__G_T_10069_stored_10078, __G_T_10069_stored_10127, __G_T_10069_stored_10157, __frontier_10065_alt_10099, __frontier_10065_in_dense_10102, _G_T_10069, _G_stored_10074, _G_stored_10111, _G_stored_10141, _frontier_10065, _frontier_alt_10083, _frontier_in_dense_10086, G, frontier, level, level_idx, nonempty, unvisited, ) = kernel_7280847e0ea44a14ab05b98b72f973da(__frontier_alt_10083_stored_10165, __G_T_10069_stored_10078, __G_T_10069_stored_10127, __G_T_10069_stored_10157, __frontier_10065_alt_10099, __frontier_10065_in_dense_10102, _G_T_10069, _G_stored_10074, _G_stored_10111, _G_stored_10141, _frontier_10065, _frontier_alt_10083, _frontier_in_dense_10086, G, frontier, level, level_idx, unvisited, nonempty)
            __frontier_alt_10083_stored_10165 = glam_release!(__frontier_alt_10083_stored_10165, glam_args)
        else
            _frontier_use_dense_10088 = glam_release!(_frontier_use_dense_10088, glam_args)
            nonempty = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            _nonempty_local_12529 = Finch.Scalar{false, Bool}(false)
            (__G_T_10069_stored_10078, __G_T_10069_stored_10127, __G_T_10069_stored_10157, __frontier_10065_alt_10099, __frontier_10065_in_dense_10102, _G_T_10069, _G_stored_10074, _G_stored_10111, _G_stored_10141, _frontier_10065, _frontier_alt_10083, _frontier_in_dense_10086, G, frontier, level, level_idx, nonempty, unvisited, ) = kernel_d993ab28dd75429096c7826019eff459(frontier, __G_T_10069_stored_10078, __G_T_10069_stored_10127, __G_T_10069_stored_10157, __frontier_10065_alt_10099, __frontier_10065_in_dense_10102, _G_T_10069, _G_stored_10074, _G_stored_10111, _G_stored_10141, _frontier_10065, _frontier_alt_10083, _frontier_in_dense_10086, G, level, level_idx, unvisited, nonempty, _nonempty_local_12529, finch_size(frontier, 0), finch_size(frontier, 1))
            _nonempty_local_12529 = glam_release!(_nonempty_local_12529, glam_args)
        end
    end
    nonempty = glam_release!(nonempty, glam_args)
    ___frontier_10065_alt_10099_nnz_count_10103 = glam_release!(___frontier_10065_alt_10099_nnz_count_10103, glam_args)
    __G_T_10069_stored_10078 = glam_release!(__G_T_10069_stored_10078, glam_args)
    __G_T_10069_stored_10127 = glam_release!(__G_T_10069_stored_10127, glam_args)
    __G_T_10069_stored_10157 = glam_release!(__G_T_10069_stored_10157, glam_args)
    __frontier_10065_alt_10099 = glam_release!(__frontier_10065_alt_10099, glam_args)
    __frontier_alt_10083_nnz_count_10087 = glam_release!(__frontier_alt_10083_nnz_count_10087, glam_args)
    _G_T_10069 = glam_release!(_G_T_10069, glam_args)
    _G_stored_10074 = glam_release!(_G_stored_10074, glam_args)
    _G_stored_10111 = glam_release!(_G_stored_10111, glam_args)
    _G_stored_10141 = glam_release!(_G_stored_10141, glam_args)
    _frontier_10065 = glam_release!(_frontier_10065, glam_args)
    _frontier_alt_10083 = glam_release!(_frontier_alt_10083, glam_args)
    _unvisited_nnz_count_10075 = glam_release!(_unvisited_nnz_count_10075, glam_args)
    frontier = glam_release!(frontier, glam_args)
    level_idx = glam_release!(level_idx, glam_args)
    unvisited = glam_release!(unvisited, glam_args)
    if _frontier_in_dense_10086[]
        _frontier_in_dense_10086 = glam_release!(_frontier_in_dense_10086, glam_args)
    else
        _frontier_in_dense_10086 = glam_release!(_frontier_in_dense_10086, glam_args)
    end
    if __frontier_10065_in_dense_10102[]
        __frontier_10065_in_dense_10102 = glam_release!(__frontier_10065_in_dense_10102, glam_args)
    else
        __frontier_10065_in_dense_10102 = glam_release!(__frontier_10065_in_dense_10102, glam_args)
    end
    return (level, )
end

function glam_call(sources, perms, targets, args...)
    empty!(GLAM_TRANSPOSES)
    empty!(GLAM_PROVIDED)
    glam_register_transposes!(sources, perms, targets)
    results = multi_source_bfs(args...)
    empty!(GLAM_TRANSPOSES)
    empty!(GLAM_PROVIDED)
    return results
end

end
