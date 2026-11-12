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
# arguments: S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_nnz_count#10081 :: FiberTensorFType(ElementLevelFType(fv=0)), ##unvisited_nnz_count#10081_local#10201 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: G, frontier, level, level_idx, nonempty, unvisited, #unvisited_nnz_count#10081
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
    Finch.@finch_kernel function kernel_a7876d691c7648fb8222c9f8f254fb46(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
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
# arguments: ##G_T#10075_stored#10084 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#10075 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#10080 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#10071 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#10089 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#10092 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#10075_stored#10084, #G_T#10075, #G_stored#10080, #frontier#10071, #frontier_alt#10089, #frontier_in_dense#10092, G, frontier, level, level_idx, nonempty, unvisited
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
    Finch.@finch_kernel function kernel_44ec796eddad4a909c117006846c5b94(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v11[] := false
        return v0,v1,v2,v3,v4,v11,v5,v6,v7,v8,v9,v10
    end
end)

# block kernel 2
# arguments: ##G_T#10075_stored#10084 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#10071_alt#10105 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#10075 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#10080 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#10071 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#10089 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#10092 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#10071_in_dense#10108 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#10075_stored#10084, ##frontier#10071_alt#10105, ##frontier#10071_in_dense#10108, #G_T#10075, #G_stored#10080, #frontier#10071, #frontier_alt#10089, #frontier_in_dense#10092, G, frontier, level, level_idx, nonempty, unvisited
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
    Finch.@finch_kernel function kernel_64526851d51a45099513beddb24f41bc(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v13[] := false
        return v0,v1,v13,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12
    end
end)

# block kernel 3
# arguments: level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), #frontier_alt#10089 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#10075_stored#10084 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#10075_stored#10133 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#10075_stored#10163 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#10071_alt#10105 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#10075 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#10080 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10117 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10147 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#10071 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_nnz_count#10081 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_nnz_delta#10286 :: FiberTensorFType(ElementLevelFType(fv=0)), #level_idx_local#10343 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64), ##unvisited_nnz_delta#10286_local#10346 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##G_T#10075_stored#10084, ##G_T#10075_stored#10133, ##G_T#10075_stored#10163, ##frontier#10071_alt#10105, #G_T#10075, #G_stored#10080, #G_stored#10117, #G_stored#10147, #frontier#10071, #frontier_alt#10089, G, frontier, level, level_idx, unvisited, #unvisited_nnz_count#10081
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
    Finch.@finch_kernel function kernel_5db61f0d6d7949c1ba669fa456f84593(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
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
# arguments: #frontier_stored#10076 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#10077 :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_stored#10078 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_size#10079 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#10080 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#10082 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#10075_size#10083 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#10075_stored#10084 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_size#10085 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#10075_stored#10133 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#10075_stored#10163 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#10071_alt#10105 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#10075 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#10117 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10147 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#10071 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#10089 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #push_pull_cost#10086 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#10087 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#10088 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#10075_stored#10084, ##G_T#10075_stored#10133, ##G_T#10075_stored#10163, ##frontier#10071_alt#10105, #G_T#10075, #G_stored#10080, #G_stored#10117, #G_stored#10147, #frontier#10071, #frontier_alt#10089, #push_pull_condition#10088, G, frontier, level, level_idx, unvisited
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
    Finch.@finch_kernel function kernel_53df38cb349b40aab0f04e5a6db7d9e4(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
        v22[] := ((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)) * max(min(v4[],v5[]),1))
        v23[] := ((max(min(v0[],v1[]),1) * max(min(v6[],v5[]),1)) * max(min(min(v2[],v7[]),(v8[] / max(max(v2[],v7[]),1))),1))
        v24[] := (v22[] <= v23[])
        return v7,v9,v10,v11,v12,v4,v13,v14,v15,v16,v24,v17,v18,v19,v20,v21
    end
end)

# block kernel 5
# arguments: ##frontier_alt#10089_size#10113 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#10114 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier_alt#10089_size#10115 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_size#10116 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#10117 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#10118 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#10071_alt#10105_size#10111 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#10071_alt#10105_size#10112 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#10075_stored#10084 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#10075_stored#10133 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#10075_stored#10163 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#10071_alt#10105 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#10075 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#10080 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10147 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#10071 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#10089 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#10071_est#10119 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#10071_use_dense#10110 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#10075_stored#10084, ##G_T#10075_stored#10133, ##G_T#10075_stored#10163, ##frontier#10071_alt#10105, ##frontier#10071_use_dense#10110, #G_T#10075, #G_stored#10080, #G_stored#10117, #G_stored#10147, #frontier#10071, #frontier_alt#10089, G, frontier, level, level_idx, unvisited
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
    Finch.@finch_kernel function kernel_8b220bdee33b4c87b239009ad7d02f07(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
        v22[] := min(((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)) * max(min(v4[],v5[]),1)),(v6[] * v7[]))
        v23[] := (v22[] > (0.04 * (v6[] * v7[])))
        return v8,v9,v10,v11,v23,v12,v13,v4,v14,v15,v16,v17,v18,v19,v20,v21
    end
end)

# block kernel 6
# arguments: #frontier_alt#10089 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#10075_stored#10084 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#10075_stored#10133 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#10075_stored#10163 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#10075 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#10080 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10117 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10147 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#10071 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#10071_alt#10105 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ###frontier#10071_alt#10105_nnz_count#10109 :: FiberTensorFType(ElementLevelFType(fv=0)), ####frontier#10071_alt#10105_nnz_count#10109_local#10595 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##G_T#10075_stored#10084, ##G_T#10075_stored#10133, ##G_T#10075_stored#10163, ##frontier#10071_alt#10105, #G_T#10075, #G_stored#10080, #G_stored#10117, #G_stored#10147, #frontier#10071, #frontier_alt#10089, G, frontier, level, level_idx, unvisited, ###frontier#10071_alt#10105_nnz_count#10109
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
    Finch.@finch_kernel function kernel_00233dc675914b8cb855188c0f96578f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v20)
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
# arguments: ###frontier#10071_alt#10105_stored#10120 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#10071_alt#10105_stored#10121 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#10071_alt#10105_size#10122 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#10071_alt#10105_size#10123 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#10075_stored#10084 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#10075_stored#10133 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#10075_stored#10163 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#10071_alt#10105 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#10075 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#10080 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10117 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10147 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#10071 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#10089 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#10071_use_dense#10110 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#10071_to_sparse#10124 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#10075_stored#10084, ##G_T#10075_stored#10133, ##G_T#10075_stored#10163, ##frontier#10071_alt#10105, ##frontier#10071_to_sparse#10124, ##frontier#10071_use_dense#10110, #G_T#10075, #G_stored#10080, #G_stored#10117, #G_stored#10147, #frontier#10071, #frontier_alt#10089, G, frontier, level, level_idx, unvisited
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
    Finch.@finch_kernel function kernel_9a2aa372a95043ca9974f534514d8ff6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v19[] := ((v0[] * v1[]) > (0.04 * (v2[] * v3[])))
        v20 .= false
        v20[] <<Finch.initwrite(false)>>= !(v19[])
        return v4,v5,v6,v7,v20,v19,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18
    end
end)

# block kernel 8
# arguments: ##frontier#10071_alt#10105 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#10075_stored#10084 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#10075_stored#10133 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#10075_stored#10163 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#10071_use_dense#10110 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#10075 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#10080 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10117 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10147 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#10089 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier#10071 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#10075_stored#10084, ##G_T#10075_stored#10133, ##G_T#10075_stored#10163, ##frontier#10071_alt#10105, ##frontier#10071_use_dense#10110, #G_T#10075, #G_stored#10080, #G_stored#10117, #G_stored#10147, #frontier#10071, #frontier_alt#10089, G, frontier, level, level_idx, unvisited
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
    Finch.@finch_kernel function kernel_62e660ccc1bd425c91ba0729b791f060(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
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
# arguments: #frontier_alt#10089 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#10075_stored#10084 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#10075_stored#10133 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#10075_stored#10163 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#10071_alt#10105 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#10071_use_dense#10110 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#10075 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#10080 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10117 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10147 :: FiberTensorFType(ElementLevelFType(fv=0.0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier#10071 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#10075_stored#10084, ##G_T#10075_stored#10133, ##G_T#10075_stored#10163, ##frontier#10071_alt#10105, ##frontier#10071_use_dense#10110, #G_T#10075, #G_stored#10080, #G_stored#10117, #G_stored#10147, #frontier#10071, #frontier_alt#10089, G, frontier, level, level_idx, unvisited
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
    Finch.@finch_kernel function kernel_fecd3c5ccf9b4611b8480152fd821d0f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v19)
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
# arguments: ##frontier#10071_use_dense#10110 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#10075_stored#10084 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#10075_stored#10133 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#10075_stored#10163 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#10071_alt#10105 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#10075 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#10080 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10117 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10147 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#10071 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#10089 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#10071_in_dense#10108 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#10075_stored#10084, ##G_T#10075_stored#10133, ##G_T#10075_stored#10163, ##frontier#10071_alt#10105, ##frontier#10071_in_dense#10108, #G_T#10075, #G_stored#10080, #G_stored#10117, #G_stored#10147, #frontier#10071, #frontier_alt#10089, G, frontier, level, level_idx, unvisited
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
    Finch.@finch_kernel function kernel_1fe13f1735fa462882c540dc4a36b174(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v16,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 11
# arguments: ##frontier_alt#10089_size#10128 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#10129 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#10075_size#10130 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#10131 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier_alt#10089_size#10132 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#10075_stored#10133 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#10071_alt#10105_size#10126 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#10071_alt#10105_size#10127 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#10075_stored#10084 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#10075_stored#10163 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#10071_alt#10105 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#10075 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#10080 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10117 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10147 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#10071 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#10089 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#10071_est#10134 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#10071_use_dense#10125 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#10075_stored#10084, ##G_T#10075_stored#10133, ##G_T#10075_stored#10163, ##frontier#10071_alt#10105, ##frontier#10071_use_dense#10125, #G_T#10075, #G_stored#10080, #G_stored#10117, #G_stored#10147, #frontier#10071, #frontier_alt#10089, G, frontier, level, level_idx, unvisited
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
    Finch.@finch_kernel function kernel_00dd4ccbc6b54b899cee0e315b234b09(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
        v22[] := min(((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)) * max(min(min(v4[],v5[]),(v4[] / max(max(v4[],v5[]),1))),1)),(v6[] * v7[]))
        v23[] := (v22[] > (0.04 * (v6[] * v7[])))
        return v8,v5,v9,v10,v23,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21
    end
end)

# block kernel 12
# arguments: #frontier_alt#10089 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#10075 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#10075_stored#10084 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#10075_stored#10133 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#10075_stored#10163 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10080 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10117 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10147 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#10071 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#10071_alt#10105 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ###frontier#10071_alt#10105_nnz_count#10109 :: FiberTensorFType(ElementLevelFType(fv=0)), #short_circuit#10871 :: ShortCircuitScalarFType(_fill_value=StaticFill(False), _element_type=finch.bool), ####frontier#10071_alt#10105_nnz_count#10109_local#10925 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##G_T#10075_stored#10084, ##G_T#10075_stored#10133, ##G_T#10075_stored#10163, ##frontier#10071_alt#10105, #G_T#10075, #G_stored#10080, #G_stored#10117, #G_stored#10147, #frontier#10071, #frontier_alt#10089, G, frontier, level, level_idx, unvisited, ###frontier#10071_alt#10105_nnz_count#10109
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
    Finch.@finch_kernel function kernel_f06f1898e76f4881a159ea8d95483b66(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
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
# arguments: ###frontier#10071_alt#10105_stored#10135 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#10071_alt#10105_stored#10136 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#10071_alt#10105_size#10137 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#10071_alt#10105_size#10138 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#10075_stored#10084 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#10075_stored#10133 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#10075_stored#10163 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#10071_alt#10105 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#10075 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#10080 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10117 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10147 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#10071 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#10089 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#10071_use_dense#10125 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#10071_to_sparse#10139 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#10075_stored#10084, ##G_T#10075_stored#10133, ##G_T#10075_stored#10163, ##frontier#10071_alt#10105, ##frontier#10071_to_sparse#10139, ##frontier#10071_use_dense#10125, #G_T#10075, #G_stored#10080, #G_stored#10117, #G_stored#10147, #frontier#10071, #frontier_alt#10089, G, frontier, level, level_idx, unvisited
# reuses kernel_9a2aa372a95043ca9974f534514d8ff6

# block kernel 14
# arguments: ##frontier#10071_alt#10105 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#10075_stored#10084 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#10075_stored#10133 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#10075_stored#10163 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#10071_use_dense#10125 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#10075 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#10080 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10117 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10147 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#10089 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier#10071 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#10075_stored#10084, ##G_T#10075_stored#10133, ##G_T#10075_stored#10163, ##frontier#10071_alt#10105, ##frontier#10071_use_dense#10125, #G_T#10075, #G_stored#10080, #G_stored#10117, #G_stored#10147, #frontier#10071, #frontier_alt#10089, G, frontier, level, level_idx, unvisited
# reuses kernel_62e660ccc1bd425c91ba0729b791f060

# block kernel 15
# arguments: #frontier_alt#10089 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#10075 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#10075_stored#10084 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#10075_stored#10133 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#10075_stored#10163 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#10071_alt#10105 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#10071_use_dense#10125 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#10080 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10117 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10147 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier#10071 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #short_circuit#10928 :: ShortCircuitScalarFType(_fill_value=StaticFill(False), _element_type=finch.bool)
# produces: ##G_T#10075_stored#10084, ##G_T#10075_stored#10133, ##G_T#10075_stored#10163, ##frontier#10071_alt#10105, ##frontier#10071_use_dense#10125, #G_T#10075, #G_stored#10080, #G_stored#10117, #G_stored#10147, #frontier#10071, #frontier_alt#10089, G, frontier, level, level_idx, unvisited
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
    Finch.@finch_kernel function kernel_d6250853a1d74b938cdc96e8edde9674(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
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
# arguments: ##frontier#10071_use_dense#10125 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#10075_stored#10084 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#10075_stored#10133 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#10075_stored#10163 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#10071_alt#10105 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#10075 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#10080 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10117 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10147 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#10071 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#10089 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#10071_in_dense#10108 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#10075_stored#10084, ##G_T#10075_stored#10133, ##G_T#10075_stored#10163, ##frontier#10071_alt#10105, ##frontier#10071_in_dense#10108, #G_T#10075, #G_stored#10080, #G_stored#10117, #G_stored#10147, #frontier#10071, #frontier_alt#10089, G, frontier, level, level_idx, unvisited
# reuses kernel_1fe13f1735fa462882c540dc4a36b174

# block kernel 17
# arguments: level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#10075_stored#10084 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#10075_stored#10133 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#10075_stored#10163 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#10071_alt#10105 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#10075 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#10080 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10117 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10147 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#10071 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#10089 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_nnz_count#10081 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_nnz_delta#10349 :: FiberTensorFType(ElementLevelFType(fv=0)), #level_idx_local#10406 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64), ##unvisited_nnz_delta#10349_local#10409 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##G_T#10075_stored#10084, ##G_T#10075_stored#10133, ##G_T#10075_stored#10163, ##frontier#10071_alt#10105, #G_T#10075, #G_stored#10080, #G_stored#10117, #G_stored#10147, #frontier#10071, #frontier_alt#10089, G, frontier, level, level_idx, unvisited, #unvisited_nnz_count#10081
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
    Finch.@finch_kernel function kernel_500ca61cad09467da1d7c65ae59f67cc(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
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
# arguments: #frontier_stored#10076 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#10077 :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_stored#10078 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_size#10079 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#10080 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#10082 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#10075_size#10083 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#10075_stored#10084 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_size#10085 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#10075_stored#10133 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#10075_stored#10163 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#10071_alt#10105 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#10075 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#10117 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10147 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#10071 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#10089 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #push_pull_cost#10086 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#10087 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#10088 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#10075_stored#10084, ##G_T#10075_stored#10133, ##G_T#10075_stored#10163, ##frontier#10071_alt#10105, #G_T#10075, #G_stored#10080, #G_stored#10117, #G_stored#10147, #frontier#10071, #frontier_alt#10089, #push_pull_condition#10088, G, frontier, level, level_idx, unvisited
# reuses kernel_53df38cb349b40aab0f04e5a6db7d9e4

# block kernel 19
# arguments: #frontier_stored#10143 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#10144 :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_stored#10145 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_size#10146 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#10147 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#10148 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#10071_alt#10105_size#10141 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#10071_alt#10105_size#10142 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#10075_stored#10084 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#10075_stored#10133 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#10075_stored#10163 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#10071_alt#10105 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#10075 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#10080 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10117 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#10071 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#10089 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#10071_est#10149 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#10071_use_dense#10140 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#10075_stored#10084, ##G_T#10075_stored#10133, ##G_T#10075_stored#10163, ##frontier#10071_alt#10105, ##frontier#10071_use_dense#10140, #G_T#10075, #G_stored#10080, #G_stored#10117, #G_stored#10147, #frontier#10071, #frontier_alt#10089, G, frontier, level, level_idx, unvisited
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
    Finch.@finch_kernel function kernel_3215fd8eaf824dc4969d53f22852c69c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
        v22[] := min(((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)) * max(min(v4[],v5[]),1)),(v6[] * v7[]))
        v23[] := (v22[] > (0.04 * (v6[] * v7[])))
        return v8,v9,v10,v11,v23,v12,v13,v14,v4,v15,v16,v17,v18,v19,v20,v21
    end
end)

# block kernel 20
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#10075_stored#10084 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#10075_stored#10133 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#10075_stored#10163 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#10075 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#10080 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10117 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10147 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#10071 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#10089 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#10071_alt#10105 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ###frontier#10071_alt#10105_nnz_count#10109 :: FiberTensorFType(ElementLevelFType(fv=0)), ####frontier#10071_alt#10105_nnz_count#10109_local#11323 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##G_T#10075_stored#10084, ##G_T#10075_stored#10133, ##G_T#10075_stored#10163, ##frontier#10071_alt#10105, #G_T#10075, #G_stored#10080, #G_stored#10117, #G_stored#10147, #frontier#10071, #frontier_alt#10089, G, frontier, level, level_idx, unvisited, ###frontier#10071_alt#10105_nnz_count#10109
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
    Finch.@finch_kernel function kernel_d9e04d189bc649108ab90f87ebef0952(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v20)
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
# arguments: ###frontier#10071_alt#10105_stored#10150 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#10071_alt#10105_stored#10151 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#10071_alt#10105_size#10152 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#10071_alt#10105_size#10153 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#10075_stored#10084 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#10075_stored#10133 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#10075_stored#10163 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#10071_alt#10105 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#10075 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#10080 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10117 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10147 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#10071 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#10089 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#10071_use_dense#10140 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#10071_to_sparse#10154 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#10075_stored#10084, ##G_T#10075_stored#10133, ##G_T#10075_stored#10163, ##frontier#10071_alt#10105, ##frontier#10071_to_sparse#10154, ##frontier#10071_use_dense#10140, #G_T#10075, #G_stored#10080, #G_stored#10117, #G_stored#10147, #frontier#10071, #frontier_alt#10089, G, frontier, level, level_idx, unvisited
# reuses kernel_9a2aa372a95043ca9974f534514d8ff6

# block kernel 22
# arguments: ##frontier#10071_alt#10105 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#10075_stored#10084 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#10075_stored#10133 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#10075_stored#10163 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#10071_use_dense#10140 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#10075 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#10080 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10117 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10147 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#10089 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier#10071 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#10075_stored#10084, ##G_T#10075_stored#10133, ##G_T#10075_stored#10163, ##frontier#10071_alt#10105, ##frontier#10071_use_dense#10140, #G_T#10075, #G_stored#10080, #G_stored#10117, #G_stored#10147, #frontier#10071, #frontier_alt#10089, G, frontier, level, level_idx, unvisited
# reuses kernel_62e660ccc1bd425c91ba0729b791f060

# block kernel 23
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#10075_stored#10084 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#10075_stored#10133 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#10075_stored#10163 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#10071_alt#10105 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#10071_use_dense#10140 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#10075 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#10080 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10117 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10147 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#10089 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier#10071 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#10075_stored#10084, ##G_T#10075_stored#10133, ##G_T#10075_stored#10163, ##frontier#10071_alt#10105, ##frontier#10071_use_dense#10140, #G_T#10075, #G_stored#10080, #G_stored#10117, #G_stored#10147, #frontier#10071, #frontier_alt#10089, G, frontier, level, level_idx, unvisited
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
    Finch.@finch_kernel function kernel_f5e0c65dc1314bef9f25e442e0753333(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v19)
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
# arguments: ##frontier#10071_use_dense#10140 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#10075_stored#10084 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#10075_stored#10133 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#10075_stored#10163 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#10071_alt#10105 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#10075 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#10080 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10117 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10147 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#10071 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#10089 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#10071_in_dense#10108 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#10075_stored#10084, ##G_T#10075_stored#10133, ##G_T#10075_stored#10163, ##frontier#10071_alt#10105, ##frontier#10071_in_dense#10108, #G_T#10075, #G_stored#10080, #G_stored#10117, #G_stored#10147, #frontier#10071, #frontier_alt#10089, G, frontier, level, level_idx, unvisited
# reuses kernel_1fe13f1735fa462882c540dc4a36b174

# block kernel 25
# arguments: #frontier_stored#10158 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#10159 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#10075_size#10160 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#10161 :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_stored#10162 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#10075_stored#10163 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_size#10164 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#10071_alt#10105_size#10156 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#10071_alt#10105_size#10157 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#10075_stored#10084 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#10075_stored#10133 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#10071_alt#10105 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#10075 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#10080 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10117 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10147 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#10071 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#10089 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#10071_est#10165 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#10071_use_dense#10155 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#10075_stored#10084, ##G_T#10075_stored#10133, ##G_T#10075_stored#10163, ##frontier#10071_alt#10105, ##frontier#10071_use_dense#10155, #G_T#10075, #G_stored#10080, #G_stored#10117, #G_stored#10147, #frontier#10071, #frontier_alt#10089, G, frontier, level, level_idx, unvisited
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
    Finch.@finch_kernel function kernel_df0cdbd966de459ca66afcd05ab4d877(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
        v23[] := min(((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)) * max(min(min(v4[],v5[]),(v6[] / max(max(v4[],v5[]),1))),1)),(v7[] * v8[]))
        v24[] := (v23[] > (0.04 * (v7[] * v8[])))
        return v9,v10,v5,v11,v24,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22
    end
end)

# block kernel 26
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #G_T#10075 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#10075_stored#10084 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#10075_stored#10133 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#10075_stored#10163 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10080 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10117 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10147 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#10071 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#10089 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#10071_alt#10105 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ###frontier#10071_alt#10105_nnz_count#10109 :: FiberTensorFType(ElementLevelFType(fv=0)), #short_circuit#11601 :: ShortCircuitScalarFType(_fill_value=StaticFill(False), _element_type=finch.bool), ####frontier#10071_alt#10105_nnz_count#10109_local#11655 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##G_T#10075_stored#10084, ##G_T#10075_stored#10133, ##G_T#10075_stored#10163, ##frontier#10071_alt#10105, #G_T#10075, #G_stored#10080, #G_stored#10117, #G_stored#10147, #frontier#10071, #frontier_alt#10089, G, frontier, level, level_idx, unvisited, ###frontier#10071_alt#10105_nnz_count#10109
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
    Finch.@finch_kernel function kernel_65cff7a73bff46ef9bd091fcd1cdfda4(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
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
# arguments: ###frontier#10071_alt#10105_stored#10166 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#10071_alt#10105_stored#10167 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#10071_alt#10105_size#10168 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#10071_alt#10105_size#10169 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#10075_stored#10084 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#10075_stored#10133 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#10075_stored#10163 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#10071_alt#10105 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#10075 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#10080 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10117 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10147 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#10071 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#10089 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#10071_use_dense#10155 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#10071_to_sparse#10170 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#10075_stored#10084, ##G_T#10075_stored#10133, ##G_T#10075_stored#10163, ##frontier#10071_alt#10105, ##frontier#10071_to_sparse#10170, ##frontier#10071_use_dense#10155, #G_T#10075, #G_stored#10080, #G_stored#10117, #G_stored#10147, #frontier#10071, #frontier_alt#10089, G, frontier, level, level_idx, unvisited
# reuses kernel_9a2aa372a95043ca9974f534514d8ff6

# block kernel 28
# arguments: ##frontier#10071_alt#10105 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#10075_stored#10084 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#10075_stored#10133 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#10075_stored#10163 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#10071_use_dense#10155 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#10075 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#10080 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10117 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10147 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#10089 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier#10071 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#10075_stored#10084, ##G_T#10075_stored#10133, ##G_T#10075_stored#10163, ##frontier#10071_alt#10105, ##frontier#10071_use_dense#10155, #G_T#10075, #G_stored#10080, #G_stored#10117, #G_stored#10147, #frontier#10071, #frontier_alt#10089, G, frontier, level, level_idx, unvisited
# reuses kernel_62e660ccc1bd425c91ba0729b791f060

# block kernel 29
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #G_T#10075 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#10075_stored#10084 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#10075_stored#10133 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#10075_stored#10163 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#10071_alt#10105 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#10071_use_dense#10155 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#10080 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10117 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10147 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#10089 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier#10071 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #short_circuit#11658 :: ShortCircuitScalarFType(_fill_value=StaticFill(False), _element_type=finch.bool)
# produces: ##G_T#10075_stored#10084, ##G_T#10075_stored#10133, ##G_T#10075_stored#10163, ##frontier#10071_alt#10105, ##frontier#10071_use_dense#10155, #G_T#10075, #G_stored#10080, #G_stored#10117, #G_stored#10147, #frontier#10071, #frontier_alt#10089, G, frontier, level, level_idx, unvisited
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
    Finch.@finch_kernel function kernel_0b1fe8a4fc934670836268c1b1ef9e46(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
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
# arguments: ##frontier#10071_use_dense#10155 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#10075_stored#10084 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#10075_stored#10133 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#10075_stored#10163 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#10071_alt#10105 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#10075 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#10080 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10117 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10147 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#10071 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#10089 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#10071_in_dense#10108 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#10075_stored#10084, ##G_T#10075_stored#10133, ##G_T#10075_stored#10163, ##frontier#10071_alt#10105, ##frontier#10071_in_dense#10108, #G_T#10075, #G_stored#10080, #G_stored#10117, #G_stored#10147, #frontier#10071, #frontier_alt#10089, G, frontier, level, level_idx, unvisited
# reuses kernel_1fe13f1735fa462882c540dc4a36b174

# block kernel 31
# arguments: ##frontier#10071_stored#10097 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#10071_stored#10098 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#10089_size#10095 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier_alt#10089_size#10096 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#10075_stored#10084 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#10075_stored#10133 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#10075_stored#10163 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#10071_alt#10105 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#10071_in_dense#10108 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#10075 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#10080 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10117 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10147 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#10071 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#10089 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_est#10099 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_use_dense#10094 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#10075_stored#10084, ##G_T#10075_stored#10133, ##G_T#10075_stored#10163, ##frontier#10071_alt#10105, ##frontier#10071_in_dense#10108, #G_T#10075, #G_stored#10080, #G_stored#10117, #G_stored#10147, #frontier#10071, #frontier_alt#10089, #frontier_use_dense#10094, G, frontier, level, level_idx, unvisited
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
    Finch.@finch_kernel function kernel_7a35a1e8d3a34131873080a425d384b3(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        v20[] := min((max(v0[],1) * max(v1[],1)),(v2[] * v3[]))
        v21[] := (v20[] > (0.04 * (v2[] * v3[])))
        return v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v21,v15,v16,v17,v18,v19
    end
end)

# block kernel 32
# arguments: ##frontier#10071_alt#10105 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#10075_stored#10084 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#10075_stored#10133 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#10075_stored#10163 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#10071_in_dense#10108 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#10075 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#10080 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10117 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10147 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#10071 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#10089 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier_alt#10089_nnz_count#10093 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier_alt#10089_nnz_count#10093_local#12034 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##G_T#10075_stored#10084, ##G_T#10075_stored#10133, ##G_T#10075_stored#10163, ##frontier#10071_alt#10105, ##frontier#10071_in_dense#10108, #G_T#10075, #G_stored#10080, #G_stored#10117, #G_stored#10147, #frontier#10071, #frontier_alt#10089, G, frontier, level, level_idx, unvisited, ##frontier_alt#10089_nnz_count#10093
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
    Finch.@finch_kernel function kernel_786d41b287c54f77828d9e81fe304314(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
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
# arguments: ##frontier_alt#10089_stored#10100 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#10089_stored#10101 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#10089_size#10102 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier_alt#10089_size#10103 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#10075_stored#10084 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#10075_stored#10133 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#10075_stored#10163 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#10071_alt#10105 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#10071_in_dense#10108 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#10075 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#10080 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10117 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10147 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#10071 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#10089 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_use_dense#10094 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_to_sparse#10104 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#10075_stored#10084, ##G_T#10075_stored#10133, ##G_T#10075_stored#10163, ##frontier#10071_alt#10105, ##frontier#10071_in_dense#10108, #G_T#10075, #G_stored#10080, #G_stored#10117, #G_stored#10147, #frontier#10071, #frontier_alt#10089, #frontier_to_sparse#10104, #frontier_use_dense#10094, G, frontier, level, level_idx, unvisited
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
    Finch.@finch_kernel function kernel_a4c050ee81b54471b8a62b1ae43b9458(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        v20[] := ((v0[] * v1[]) > (0.04 * (v2[] * v3[])))
        v21 .= false
        v21[] <<Finch.initwrite(false)>>= !(v20[])
        return v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v21,v20,v15,v16,v17,v18,v19
    end
end)

# block kernel 34
# arguments: ##frontier#10071_alt#10105 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#10075_stored#10084 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#10075_stored#10133 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#10075_stored#10163 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#10071_in_dense#10108 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#10075 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#10080 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10117 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10147 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#10071 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#10089 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_use_dense#10094 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#10075_stored#10084, ##G_T#10075_stored#10133, ##G_T#10075_stored#10163, ##frontier#10071_alt#10105, ##frontier#10071_in_dense#10108, #G_T#10075, #G_stored#10080, #G_stored#10117, #G_stored#10147, #frontier#10071, #frontier_alt#10089, #frontier_use_dense#10094, G, frontier, level, level_idx, unvisited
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
    Finch.@finch_kernel function kernel_3ed2feaec32841838c6968b709ac7f5b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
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
# arguments: ##frontier#10071_alt#10105 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#10075_stored#10084 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#10075_stored#10133 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#10075_stored#10163 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#10071_in_dense#10108 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#10075 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#10080 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10117 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10147 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#10071 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#10089 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_use_dense#10094 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#10075_stored#10084, ##G_T#10075_stored#10133, ##G_T#10075_stored#10163, ##frontier#10071_alt#10105, ##frontier#10071_in_dense#10108, #G_T#10075, #G_stored#10080, #G_stored#10117, #G_stored#10147, #frontier#10071, #frontier_alt#10089, #frontier_use_dense#10094, G, frontier, level, level_idx, unvisited
# reuses kernel_3ed2feaec32841838c6968b709ac7f5b

# block kernel 36
# arguments: ##frontier#10071_stored#10097 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#10071_stored#10098 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#10089_size#10095 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier_alt#10089_size#10096 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#10075_stored#10084 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#10075_stored#10133 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#10075_stored#10163 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#10071_alt#10105 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#10071_in_dense#10108 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#10075 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#10080 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10117 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10147 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#10071 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#10089 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_est#10099 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_use_dense#10094 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#10075_stored#10084, ##G_T#10075_stored#10133, ##G_T#10075_stored#10163, ##frontier#10071_alt#10105, ##frontier#10071_in_dense#10108, #G_T#10075, #G_stored#10080, #G_stored#10117, #G_stored#10147, #frontier#10071, #frontier_alt#10089, #frontier_use_dense#10094, G, frontier, level, level_idx, unvisited
# reuses kernel_7a35a1e8d3a34131873080a425d384b3

# block kernel 37
# arguments: #frontier#10071 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#10075_stored#10084 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#10075_stored#10133 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#10075_stored#10163 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#10071_alt#10105 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#10071_in_dense#10108 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#10075 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#10080 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10117 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10147 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#10089 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier_alt#10089_nnz_count#10093 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier_alt#10089_nnz_count#10093_local#12313 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##G_T#10075_stored#10084, ##G_T#10075_stored#10133, ##G_T#10075_stored#10163, ##frontier#10071_alt#10105, ##frontier#10071_in_dense#10108, #G_T#10075, #G_stored#10080, #G_stored#10117, #G_stored#10147, #frontier#10071, #frontier_alt#10089, G, frontier, level, level_idx, unvisited, ##frontier_alt#10089_nnz_count#10093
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
    Finch.@finch_kernel function kernel_e229873178414b75bfc29a8578448fde(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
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
# arguments: ##frontier_alt#10089_stored#10100 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#10089_stored#10101 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#10089_size#10102 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier_alt#10089_size#10103 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#10075_stored#10084 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#10075_stored#10133 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#10075_stored#10163 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#10071_alt#10105 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#10071_in_dense#10108 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#10075 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#10080 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10117 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10147 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#10071 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#10089 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_use_dense#10094 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_to_sparse#10104 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#10075_stored#10084, ##G_T#10075_stored#10133, ##G_T#10075_stored#10163, ##frontier#10071_alt#10105, ##frontier#10071_in_dense#10108, #G_T#10075, #G_stored#10080, #G_stored#10117, #G_stored#10147, #frontier#10071, #frontier_alt#10089, #frontier_to_sparse#10104, #frontier_use_dense#10094, G, frontier, level, level_idx, unvisited
# reuses kernel_a4c050ee81b54471b8a62b1ae43b9458

# block kernel 39
# arguments: #frontier_alt#10089 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#10075_stored#10084 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#10075_stored#10133 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#10075_stored#10163 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#10071_alt#10105 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#10071_in_dense#10108 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#10075 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#10080 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10117 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10147 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#10071 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_use_dense#10094 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#10075_stored#10084, ##G_T#10075_stored#10133, ##G_T#10075_stored#10163, ##frontier#10071_alt#10105, ##frontier#10071_in_dense#10108, #G_T#10075, #G_stored#10080, #G_stored#10117, #G_stored#10147, #frontier#10071, #frontier_alt#10089, #frontier_use_dense#10094, G, frontier, level, level_idx, unvisited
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
    Finch.@finch_kernel function kernel_dabaecc834844635bc43876430d28fe7(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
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
# arguments: #frontier#10071 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#10075_stored#10084 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#10075_stored#10133 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#10075_stored#10163 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#10071_alt#10105 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#10071_in_dense#10108 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#10075 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#10080 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10117 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10147 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#10089 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_use_dense#10094 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#10075_stored#10084, ##G_T#10075_stored#10133, ##G_T#10075_stored#10163, ##frontier#10071_alt#10105, ##frontier#10071_in_dense#10108, #G_T#10075, #G_stored#10080, #G_stored#10117, #G_stored#10147, #frontier#10071, #frontier_alt#10089, #frontier_use_dense#10094, G, frontier, level, level_idx, unvisited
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
    Finch.@finch_kernel function kernel_3a23f832ae114ea9b3346e267b780c73(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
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
# arguments: #frontier_use_dense#10094 :: FiberTensorFType(ElementLevelFType(fv=False)), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#10075_stored#10084 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#10075_stored#10133 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#10075_stored#10163 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#10071_alt#10105 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#10071_in_dense#10108 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#10075 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#10080 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10117 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10147 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#10071 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#10089 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#10092 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#10075_stored#10084, ##G_T#10075_stored#10133, ##G_T#10075_stored#10163, ##frontier#10071_alt#10105, ##frontier#10071_in_dense#10108, #G_T#10075, #G_stored#10080, #G_stored#10117, #G_stored#10147, #frontier#10071, #frontier_alt#10089, #frontier_in_dense#10092, #frontier_use_dense#10094, G, frontier, level, level_idx, unvisited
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
    Finch.@finch_kernel function kernel_b2b41b53958c4e5e9cb6948582f55584(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v17 .= false
        v17[] <<Finch.initwrite(false)>>= v0[]
        v1[] += 1
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v17,v0,v13,v14,v15,v1,v16
    end
end)

# block kernel 42
# arguments: #frontier_alt#10089 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#10075_stored#10084 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#10075_stored#10133 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#10075_stored#10163 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#10071_alt#10105 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#10071_in_dense#10108 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#10075 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#10080 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10117 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10147 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#10071 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#10092 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), #nonempty_local#12534 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool)
# produces: ##G_T#10075_stored#10084, ##G_T#10075_stored#10133, ##G_T#10075_stored#10163, ##frontier#10071_alt#10105, ##frontier#10071_in_dense#10108, #G_T#10075, #G_stored#10080, #G_stored#10117, #G_stored#10147, #frontier#10071, #frontier_alt#10089, #frontier_in_dense#10092, G, frontier, level, level_idx, nonempty, unvisited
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
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v18 = Finch.Scalar{false, Bool}(false)
        v19 = 1
        v20 = 1
    Finch.@finch_kernel function kernel_9f94f70fdfbf419f9c4716974313d122(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v18 .= false
        for v35 = 1:v19
            for v36 = 1:v20
                v18[] |= v0[v36,v35]
            end
        end
        v17 .= false
        v17[] := v18[]
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v0,v11,v12,v13,v14,v15,v17,v16
    end
end)

# block kernel 43
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#10075_stored#10084 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#10075_stored#10133 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#10075_stored#10163 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#10071_alt#10105 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#10071_in_dense#10108 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#10075 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#10080 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10117 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10147 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#10071 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#10089 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#10092 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), #nonempty_local#12591 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool)
# produces: ##G_T#10075_stored#10084, ##G_T#10075_stored#10133, ##G_T#10075_stored#10163, ##frontier#10071_alt#10105, ##frontier#10071_in_dense#10108, #G_T#10075, #G_stored#10080, #G_stored#10117, #G_stored#10147, #frontier#10071, #frontier_alt#10089, #frontier_in_dense#10092, G, frontier, level, level_idx, nonempty, unvisited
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
    Finch.@finch_kernel function kernel_29e5e6d14e7d4b87aefa8cc6716c4f9c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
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
    local nS0, nG0, level, unvisited, _unvisited_nnz_count_10081, frontier, level_idx, nonempty, __unvisited_nnz_count_10081_local_10201, _init_arg_10072, _init_arg_10073, _frontier_10071, _G_T_10075, _G_stored_10080, __G_T_10075_stored_10084, _init_arg_10090, _init_arg_10091, _frontier_alt_10089, __frontier_alt_10089_nnz_count_10093, _frontier_in_dense_10092, _init_arg_10106, _init_arg_10107, __frontier_10071_alt_10105, ___frontier_10071_alt_10105_nnz_count_10109, __frontier_10071_in_dense_10108, _G_stored_10117, __G_T_10075_stored_10133, _G_stored_10147, __G_T_10075_stored_10163, _unvisited_nnz_delta_10286, _level_idx_local_10343, __unvisited_nnz_delta_10286_local_10346, _frontier_stored_10076, _unvisited_size_10077, _frontier_stored_10078, _G_size_10079, _unvisited_stored_10082, __G_T_10075_size_10083, _frontier_size_10085, _push_pull_cost_10086, _push_pull_cost_10087, _push_pull_condition_10088, ___frontier_10071_alt_10105_size_10111, ___frontier_10071_alt_10105_size_10112, __frontier_alt_10089_size_10113, _unvisited_size_10114, __frontier_alt_10089_size_10115, _G_size_10116, _unvisited_size_10118, __frontier_10071_est_10119, __frontier_10071_use_dense_10110, ____frontier_10071_alt_10105_nnz_count_10109_local_10595, ___frontier_10071_alt_10105_stored_10120, ___frontier_10071_alt_10105_stored_10121, ___frontier_10071_alt_10105_size_10122, ___frontier_10071_alt_10105_size_10123, __frontier_10071_to_sparse_10124, ___frontier_10071_alt_10105_size_10126, ___frontier_10071_alt_10105_size_10127, __frontier_alt_10089_size_10128, _unvisited_size_10129, __G_T_10075_size_10130, _unvisited_size_10131, __frontier_alt_10089_size_10132, __frontier_10071_est_10134, __frontier_10071_use_dense_10125, _short_circuit_10871, ____frontier_10071_alt_10105_nnz_count_10109_local_10925, ___frontier_10071_alt_10105_stored_10135, ___frontier_10071_alt_10105_stored_10136, ___frontier_10071_alt_10105_size_10137, ___frontier_10071_alt_10105_size_10138, __frontier_10071_to_sparse_10139, _short_circuit_10928, _unvisited_nnz_delta_10349, _level_idx_local_10406, __unvisited_nnz_delta_10349_local_10409, ___frontier_10071_alt_10105_size_10141, ___frontier_10071_alt_10105_size_10142, _frontier_stored_10143, _unvisited_size_10144, _frontier_stored_10145, _G_size_10146, _unvisited_size_10148, __frontier_10071_est_10149, __frontier_10071_use_dense_10140, ____frontier_10071_alt_10105_nnz_count_10109_local_11323, ___frontier_10071_alt_10105_stored_10150, ___frontier_10071_alt_10105_stored_10151, ___frontier_10071_alt_10105_size_10152, ___frontier_10071_alt_10105_size_10153, __frontier_10071_to_sparse_10154, ___frontier_10071_alt_10105_size_10156, ___frontier_10071_alt_10105_size_10157, _frontier_stored_10158, _unvisited_size_10159, __G_T_10075_size_10160, _unvisited_size_10161, _frontier_stored_10162, _frontier_size_10164, __frontier_10071_est_10165, __frontier_10071_use_dense_10155, _short_circuit_11601, ____frontier_10071_alt_10105_nnz_count_10109_local_11655, ___frontier_10071_alt_10105_stored_10166, ___frontier_10071_alt_10105_stored_10167, ___frontier_10071_alt_10105_size_10168, ___frontier_10071_alt_10105_size_10169, __frontier_10071_to_sparse_10170, _short_circuit_11658, __frontier_alt_10089_size_10095, __frontier_alt_10089_size_10096, __frontier_10071_stored_10097, __frontier_10071_stored_10098, _frontier_est_10099, _frontier_use_dense_10094, ___frontier_alt_10089_nnz_count_10093_local_12034, __frontier_alt_10089_stored_10100, __frontier_alt_10089_stored_10101, __frontier_alt_10089_size_10102, __frontier_alt_10089_size_10103, _frontier_to_sparse_10104, ___frontier_alt_10089_nnz_count_10093_local_12313, _nonempty_local_12534, _nonempty_local_12591
    glam_args = (G, S, )
    nS0 = glam_size(S, 0)
    nG0 = glam_size(G, 0)
    level = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, fill(Int64(0), Int(nS0[]) * Int(nG0[]))), Int(nG0[])), Int(nS0[])))
    unvisited = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(nS0[]) * Int(nG0[]))), Int(nG0[])), Int(nS0[])))
    nG0 = glam_release!(nG0, glam_args)
    nS0 = glam_release!(nS0, glam_args)
    _unvisited_nnz_count_10081 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
    _unvisited_nnz_count_10081 = glam_release!(_unvisited_nnz_count_10081, glam_args)
    frontier = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(S, 0), finch_size(S, 1), ))
    level_idx = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    nonempty = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    _unvisited_nnz_count_10081 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    __unvisited_nnz_count_10081_local_10201 = Finch.Scalar{0, Int64}(0)
    (G, frontier, level, level_idx, nonempty, unvisited, _unvisited_nnz_count_10081, ) = kernel_a7876d691c7648fb8222c9f8f254fb46(S, unvisited, G, level, frontier, level_idx, nonempty, _unvisited_nnz_count_10081, __unvisited_nnz_count_10081_local_10201, finch_size(S, 0), finch_size(S, 1), finch_size(unvisited, 0), finch_size(unvisited, 1))
    __unvisited_nnz_count_10081_local_10201 = glam_release!(__unvisited_nnz_count_10081_local_10201, glam_args)
    _init_arg_10072 = glam_size(frontier, 0)
    _init_arg_10073 = glam_size(frontier, 1)
    _frontier_10071 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_10072[]) * Int(_init_arg_10073[]))), Int(_init_arg_10073[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_10072[]) + 1)), zeros(Bool, Int(_init_arg_10072[]) * Int(_init_arg_10073[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_10072[])))
    _init_arg_10072 = glam_release!(_init_arg_10072, glam_args)
    _init_arg_10073 = glam_release!(_init_arg_10073, glam_args)
    _G_T_10075 = glam_transpose(G, (1, 0,))
    _G_stored_10080 = glam_dimension_size(G, 1)
    __G_T_10075_stored_10084 = glam_dimension_size(_G_T_10075, 1)
    _init_arg_10090 = glam_size(frontier, 0)
    _init_arg_10091 = glam_size(frontier, 1)
    _frontier_alt_10089 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_10090[]) * Int(_init_arg_10091[]))), Int(_init_arg_10091[])), Int(_init_arg_10090[])))
    _init_arg_10090 = glam_release!(_init_arg_10090, glam_args)
    _init_arg_10091 = glam_release!(_init_arg_10091, glam_args)
    __frontier_alt_10089_nnz_count_10093 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
    _frontier_in_dense_10092 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (__G_T_10075_stored_10084, _G_T_10075, _G_stored_10080, _frontier_10071, _frontier_alt_10089, _frontier_in_dense_10092, G, frontier, level, level_idx, nonempty, unvisited, ) = kernel_44ec796eddad4a909c117006846c5b94(__G_T_10075_stored_10084, _G_T_10075, _G_stored_10080, _frontier_10071, _frontier_alt_10089, G, frontier, level, level_idx, nonempty, unvisited, _frontier_in_dense_10092)
    _init_arg_10106 = glam_size(_frontier_10071, 0)
    _init_arg_10107 = glam_size(_frontier_10071, 1)
    __frontier_10071_alt_10105 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_10106[]) * Int(_init_arg_10107[]))), Int(_init_arg_10107[])), Int(_init_arg_10106[])))
    _init_arg_10106 = glam_release!(_init_arg_10106, glam_args)
    _init_arg_10107 = glam_release!(_init_arg_10107, glam_args)
    ___frontier_10071_alt_10105_nnz_count_10109 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
    __frontier_10071_in_dense_10108 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (__G_T_10075_stored_10084, __frontier_10071_alt_10105, __frontier_10071_in_dense_10108, _G_T_10075, _G_stored_10080, _frontier_10071, _frontier_alt_10089, _frontier_in_dense_10092, G, frontier, level, level_idx, nonempty, unvisited, ) = kernel_64526851d51a45099513beddb24f41bc(__G_T_10075_stored_10084, __frontier_10071_alt_10105, _G_T_10075, _G_stored_10080, _frontier_10071, _frontier_alt_10089, _frontier_in_dense_10092, G, frontier, level, level_idx, nonempty, unvisited, __frontier_10071_in_dense_10108)
    _G_stored_10117 = glam_dimension_size(G, 1)
    __G_T_10075_stored_10133 = glam_dimension_size(_G_T_10075, 1)
    _G_stored_10147 = glam_dimension_size(G, 1)
    __G_T_10075_stored_10163 = glam_dimension_size(_G_T_10075, 1)
    while nonempty[]
        nonempty = glam_release!(nonempty, glam_args)
        __frontier_10071_in_dense_10108 = glam_release!(__frontier_10071_in_dense_10108, glam_args)
        if _frontier_in_dense_10092[]
            _frontier_in_dense_10092 = glam_release!(_frontier_in_dense_10092, glam_args)
            _unvisited_nnz_delta_10286 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            _level_idx_local_10343 = Finch.Scalar{0, Int64}(0)
            __unvisited_nnz_delta_10286_local_10346 = Finch.Scalar{0, Int64}(0)
            (__G_T_10075_stored_10084, __G_T_10075_stored_10133, __G_T_10075_stored_10163, __frontier_10071_alt_10105, _G_T_10075, _G_stored_10080, _G_stored_10117, _G_stored_10147, _frontier_10071, _frontier_alt_10089, G, frontier, level, level_idx, unvisited, _unvisited_nnz_count_10081, ) = kernel_5db61f0d6d7949c1ba669fa456f84593(level, _frontier_alt_10089, level_idx, unvisited, __G_T_10075_stored_10084, __G_T_10075_stored_10133, __G_T_10075_stored_10163, __frontier_10071_alt_10105, _G_T_10075, _G_stored_10080, _G_stored_10117, _G_stored_10147, _frontier_10071, G, frontier, _unvisited_nnz_count_10081, _unvisited_nnz_delta_10286, _level_idx_local_10343, __unvisited_nnz_delta_10286_local_10346, finch_size(level, 0), finch_size(level, 1))
            __unvisited_nnz_delta_10286_local_10346 = glam_release!(__unvisited_nnz_delta_10286_local_10346, glam_args)
            _level_idx_local_10343 = glam_release!(_level_idx_local_10343, glam_args)
            _unvisited_nnz_delta_10286 = glam_release!(_unvisited_nnz_delta_10286, glam_args)
            _frontier_stored_10076 = glam_nnz(_frontier_alt_10089, __frontier_alt_10089_nnz_count_10093, 0)
            _unvisited_size_10077 = glam_size(unvisited, 0)
            _frontier_stored_10078 = glam_nnz(_frontier_alt_10089, __frontier_alt_10089_nnz_count_10093, 1)
            _G_size_10079 = glam_size(G, 0)
            _unvisited_stored_10082 = glam_nnz(unvisited, _unvisited_nnz_count_10081, 1)
            __G_T_10075_size_10083 = glam_size(_G_T_10075, 0)
            _frontier_size_10085 = glam_size(_frontier_alt_10089, 1)
            _push_pull_cost_10086 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _push_pull_cost_10087 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _push_pull_condition_10088 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__G_T_10075_stored_10084, __G_T_10075_stored_10133, __G_T_10075_stored_10163, __frontier_10071_alt_10105, _G_T_10075, _G_stored_10080, _G_stored_10117, _G_stored_10147, _frontier_10071, _frontier_alt_10089, _push_pull_condition_10088, G, frontier, level, level_idx, unvisited, ) = kernel_53df38cb349b40aab0f04e5a6db7d9e4(_frontier_stored_10076, _unvisited_size_10077, _frontier_stored_10078, _G_size_10079, _G_stored_10080, _unvisited_stored_10082, __G_T_10075_size_10083, __G_T_10075_stored_10084, _frontier_size_10085, __G_T_10075_stored_10133, __G_T_10075_stored_10163, __frontier_10071_alt_10105, _G_T_10075, _G_stored_10117, _G_stored_10147, _frontier_10071, _frontier_alt_10089, G, frontier, level, level_idx, unvisited, _push_pull_cost_10086, _push_pull_cost_10087, _push_pull_condition_10088)
            __G_T_10075_size_10083 = glam_release!(__G_T_10075_size_10083, glam_args)
            _G_size_10079 = glam_release!(_G_size_10079, glam_args)
            _frontier_size_10085 = glam_release!(_frontier_size_10085, glam_args)
            _frontier_stored_10076 = glam_release!(_frontier_stored_10076, glam_args)
            _frontier_stored_10078 = glam_release!(_frontier_stored_10078, glam_args)
            _push_pull_cost_10086 = glam_release!(_push_pull_cost_10086, glam_args)
            _push_pull_cost_10087 = glam_release!(_push_pull_cost_10087, glam_args)
            _unvisited_size_10077 = glam_release!(_unvisited_size_10077, glam_args)
            _unvisited_stored_10082 = glam_release!(_unvisited_stored_10082, glam_args)
            if _push_pull_condition_10088[]
                _push_pull_condition_10088 = glam_release!(_push_pull_condition_10088, glam_args)
                ___frontier_10071_alt_10105_size_10111 = glam_size(__frontier_10071_alt_10105, 0)
                ___frontier_10071_alt_10105_size_10112 = glam_size(__frontier_10071_alt_10105, 1)
                __frontier_alt_10089_size_10113 = glam_size(_frontier_alt_10089, 0)
                _unvisited_size_10114 = glam_size(unvisited, 0)
                __frontier_alt_10089_size_10115 = glam_size(_frontier_alt_10089, 1)
                _G_size_10116 = glam_size(G, 0)
                _unvisited_size_10118 = glam_size(unvisited, 1)
                __frontier_10071_est_10119 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                __frontier_10071_use_dense_10110 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_10075_stored_10084, __G_T_10075_stored_10133, __G_T_10075_stored_10163, __frontier_10071_alt_10105, __frontier_10071_use_dense_10110, _G_T_10075, _G_stored_10080, _G_stored_10117, _G_stored_10147, _frontier_10071, _frontier_alt_10089, G, frontier, level, level_idx, unvisited, ) = kernel_8b220bdee33b4c87b239009ad7d02f07(__frontier_alt_10089_size_10113, _unvisited_size_10114, __frontier_alt_10089_size_10115, _G_size_10116, _G_stored_10117, _unvisited_size_10118, ___frontier_10071_alt_10105_size_10111, ___frontier_10071_alt_10105_size_10112, __G_T_10075_stored_10084, __G_T_10075_stored_10133, __G_T_10075_stored_10163, __frontier_10071_alt_10105, _G_T_10075, _G_stored_10080, _G_stored_10147, _frontier_10071, _frontier_alt_10089, G, frontier, level, level_idx, unvisited, __frontier_10071_est_10119, __frontier_10071_use_dense_10110)
                ___frontier_10071_alt_10105_size_10111 = glam_release!(___frontier_10071_alt_10105_size_10111, glam_args)
                ___frontier_10071_alt_10105_size_10112 = glam_release!(___frontier_10071_alt_10105_size_10112, glam_args)
                __frontier_10071_est_10119 = glam_release!(__frontier_10071_est_10119, glam_args)
                __frontier_alt_10089_size_10113 = glam_release!(__frontier_alt_10089_size_10113, glam_args)
                __frontier_alt_10089_size_10115 = glam_release!(__frontier_alt_10089_size_10115, glam_args)
                _G_size_10116 = glam_release!(_G_size_10116, glam_args)
                _unvisited_size_10114 = glam_release!(_unvisited_size_10114, glam_args)
                _unvisited_size_10118 = glam_release!(_unvisited_size_10118, glam_args)
                if __frontier_10071_use_dense_10110[]
                    ___frontier_10071_alt_10105_nnz_count_10109 = glam_release!(___frontier_10071_alt_10105_nnz_count_10109, glam_args)
                    __frontier_10071_alt_10105 = glam_release!(__frontier_10071_alt_10105, glam_args)
                    __frontier_10071_alt_10105 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_frontier_alt_10089, 0), finch_size(G, 1), ))
                    ___frontier_10071_alt_10105_nnz_count_10109 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    ____frontier_10071_alt_10105_nnz_count_10109_local_10595 = Finch.Scalar{0, Int64}(0)
                    (__G_T_10075_stored_10084, __G_T_10075_stored_10133, __G_T_10075_stored_10163, __frontier_10071_alt_10105, _G_T_10075, _G_stored_10080, _G_stored_10117, _G_stored_10147, _frontier_10071, _frontier_alt_10089, G, frontier, level, level_idx, unvisited, ___frontier_10071_alt_10105_nnz_count_10109, ) = kernel_00233dc675914b8cb855188c0f96578f(_frontier_alt_10089, G, unvisited, __G_T_10075_stored_10084, __G_T_10075_stored_10133, __G_T_10075_stored_10163, _G_T_10075, _G_stored_10080, _G_stored_10117, _G_stored_10147, _frontier_10071, frontier, level, level_idx, __frontier_10071_alt_10105, ___frontier_10071_alt_10105_nnz_count_10109, ____frontier_10071_alt_10105_nnz_count_10109_local_10595, finch_size(_frontier_alt_10089, 0), finch_size(_frontier_alt_10089, 1), finch_size(G, 1))
                    ____frontier_10071_alt_10105_nnz_count_10109_local_10595 = glam_release!(____frontier_10071_alt_10105_nnz_count_10109_local_10595, glam_args)
                    __frontier_10071_use_dense_10110 = glam_release!(__frontier_10071_use_dense_10110, glam_args)
                    ___frontier_10071_alt_10105_stored_10120 = glam_nnz(__frontier_10071_alt_10105, ___frontier_10071_alt_10105_nnz_count_10109, 0)
                    ___frontier_10071_alt_10105_stored_10121 = glam_nnz(__frontier_10071_alt_10105, ___frontier_10071_alt_10105_nnz_count_10109, 1)
                    ___frontier_10071_alt_10105_size_10122 = glam_size(__frontier_10071_alt_10105, 0)
                    ___frontier_10071_alt_10105_size_10123 = glam_size(__frontier_10071_alt_10105, 1)
                    __frontier_10071_use_dense_10110 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __frontier_10071_to_sparse_10124 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_10075_stored_10084, __G_T_10075_stored_10133, __G_T_10075_stored_10163, __frontier_10071_alt_10105, __frontier_10071_to_sparse_10124, __frontier_10071_use_dense_10110, _G_T_10075, _G_stored_10080, _G_stored_10117, _G_stored_10147, _frontier_10071, _frontier_alt_10089, G, frontier, level, level_idx, unvisited, ) = kernel_9a2aa372a95043ca9974f534514d8ff6(___frontier_10071_alt_10105_stored_10120, ___frontier_10071_alt_10105_stored_10121, ___frontier_10071_alt_10105_size_10122, ___frontier_10071_alt_10105_size_10123, __G_T_10075_stored_10084, __G_T_10075_stored_10133, __G_T_10075_stored_10163, __frontier_10071_alt_10105, _G_T_10075, _G_stored_10080, _G_stored_10117, _G_stored_10147, _frontier_10071, _frontier_alt_10089, G, frontier, level, level_idx, unvisited, __frontier_10071_use_dense_10110, __frontier_10071_to_sparse_10124)
                    ___frontier_10071_alt_10105_size_10122 = glam_release!(___frontier_10071_alt_10105_size_10122, glam_args)
                    ___frontier_10071_alt_10105_size_10123 = glam_release!(___frontier_10071_alt_10105_size_10123, glam_args)
                    ___frontier_10071_alt_10105_stored_10120 = glam_release!(___frontier_10071_alt_10105_stored_10120, glam_args)
                    ___frontier_10071_alt_10105_stored_10121 = glam_release!(___frontier_10071_alt_10105_stored_10121, glam_args)
                    if __frontier_10071_to_sparse_10124[]
                        __frontier_10071_to_sparse_10124 = glam_release!(__frontier_10071_to_sparse_10124, glam_args)
                        _frontier_10071 = glam_release!(_frontier_10071, glam_args)
                        _frontier_10071 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_10071_alt_10105, 0), finch_size(__frontier_10071_alt_10105, 1), ))
                        (__G_T_10075_stored_10084, __G_T_10075_stored_10133, __G_T_10075_stored_10163, __frontier_10071_alt_10105, __frontier_10071_use_dense_10110, _G_T_10075, _G_stored_10080, _G_stored_10117, _G_stored_10147, _frontier_10071, _frontier_alt_10089, G, frontier, level, level_idx, unvisited, ) = kernel_62e660ccc1bd425c91ba0729b791f060(__frontier_10071_alt_10105, __G_T_10075_stored_10084, __G_T_10075_stored_10133, __G_T_10075_stored_10163, __frontier_10071_use_dense_10110, _G_T_10075, _G_stored_10080, _G_stored_10117, _G_stored_10147, _frontier_alt_10089, G, frontier, level, level_idx, unvisited, _frontier_10071, finch_size(__frontier_10071_alt_10105, 0), finch_size(__frontier_10071_alt_10105, 1))
                    else
                        __frontier_10071_to_sparse_10124 = glam_release!(__frontier_10071_to_sparse_10124, glam_args)
                    end
                else
                    _frontier_10071 = glam_release!(_frontier_10071, glam_args)
                    _frontier_10071 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_frontier_alt_10089, 0), finch_size(G, 1), ))
                    (__G_T_10075_stored_10084, __G_T_10075_stored_10133, __G_T_10075_stored_10163, __frontier_10071_alt_10105, __frontier_10071_use_dense_10110, _G_T_10075, _G_stored_10080, _G_stored_10117, _G_stored_10147, _frontier_10071, _frontier_alt_10089, G, frontier, level, level_idx, unvisited, ) = kernel_fecd3c5ccf9b4611b8480152fd821d0f(_frontier_alt_10089, G, unvisited, __G_T_10075_stored_10084, __G_T_10075_stored_10133, __G_T_10075_stored_10163, __frontier_10071_alt_10105, __frontier_10071_use_dense_10110, _G_T_10075, _G_stored_10080, _G_stored_10117, _G_stored_10147, frontier, level, level_idx, _frontier_10071, finch_size(_frontier_alt_10089, 0), finch_size(_frontier_alt_10089, 1), finch_size(G, 1))
                end
                __frontier_10071_in_dense_10108 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_10075_stored_10084, __G_T_10075_stored_10133, __G_T_10075_stored_10163, __frontier_10071_alt_10105, __frontier_10071_in_dense_10108, _G_T_10075, _G_stored_10080, _G_stored_10117, _G_stored_10147, _frontier_10071, _frontier_alt_10089, G, frontier, level, level_idx, unvisited, ) = kernel_1fe13f1735fa462882c540dc4a36b174(__frontier_10071_use_dense_10110, __G_T_10075_stored_10084, __G_T_10075_stored_10133, __G_T_10075_stored_10163, __frontier_10071_alt_10105, _G_T_10075, _G_stored_10080, _G_stored_10117, _G_stored_10147, _frontier_10071, _frontier_alt_10089, G, frontier, level, level_idx, unvisited, __frontier_10071_in_dense_10108)
                __frontier_10071_use_dense_10110 = glam_release!(__frontier_10071_use_dense_10110, glam_args)
            else
                _push_pull_condition_10088 = glam_release!(_push_pull_condition_10088, glam_args)
                ___frontier_10071_alt_10105_size_10126 = glam_size(__frontier_10071_alt_10105, 0)
                ___frontier_10071_alt_10105_size_10127 = glam_size(__frontier_10071_alt_10105, 1)
                __frontier_alt_10089_size_10128 = glam_size(_frontier_alt_10089, 0)
                _unvisited_size_10129 = glam_size(unvisited, 0)
                __G_T_10075_size_10130 = glam_size(_G_T_10075, 0)
                _unvisited_size_10131 = glam_size(unvisited, 1)
                __frontier_alt_10089_size_10132 = glam_size(_frontier_alt_10089, 1)
                __frontier_10071_est_10134 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                __frontier_10071_use_dense_10125 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_10075_stored_10084, __G_T_10075_stored_10133, __G_T_10075_stored_10163, __frontier_10071_alt_10105, __frontier_10071_use_dense_10125, _G_T_10075, _G_stored_10080, _G_stored_10117, _G_stored_10147, _frontier_10071, _frontier_alt_10089, G, frontier, level, level_idx, unvisited, ) = kernel_00dd4ccbc6b54b899cee0e315b234b09(__frontier_alt_10089_size_10128, _unvisited_size_10129, __G_T_10075_size_10130, _unvisited_size_10131, __frontier_alt_10089_size_10132, __G_T_10075_stored_10133, ___frontier_10071_alt_10105_size_10126, ___frontier_10071_alt_10105_size_10127, __G_T_10075_stored_10084, __G_T_10075_stored_10163, __frontier_10071_alt_10105, _G_T_10075, _G_stored_10080, _G_stored_10117, _G_stored_10147, _frontier_10071, _frontier_alt_10089, G, frontier, level, level_idx, unvisited, __frontier_10071_est_10134, __frontier_10071_use_dense_10125)
                ___frontier_10071_alt_10105_size_10126 = glam_release!(___frontier_10071_alt_10105_size_10126, glam_args)
                ___frontier_10071_alt_10105_size_10127 = glam_release!(___frontier_10071_alt_10105_size_10127, glam_args)
                __G_T_10075_size_10130 = glam_release!(__G_T_10075_size_10130, glam_args)
                __frontier_10071_est_10134 = glam_release!(__frontier_10071_est_10134, glam_args)
                __frontier_alt_10089_size_10128 = glam_release!(__frontier_alt_10089_size_10128, glam_args)
                __frontier_alt_10089_size_10132 = glam_release!(__frontier_alt_10089_size_10132, glam_args)
                _unvisited_size_10129 = glam_release!(_unvisited_size_10129, glam_args)
                _unvisited_size_10131 = glam_release!(_unvisited_size_10131, glam_args)
                if __frontier_10071_use_dense_10125[]
                    ___frontier_10071_alt_10105_nnz_count_10109 = glam_release!(___frontier_10071_alt_10105_nnz_count_10109, glam_args)
                    __frontier_10071_alt_10105 = glam_release!(__frontier_10071_alt_10105, glam_args)
                    __frontier_10071_alt_10105 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_frontier_alt_10089, 0), finch_size(_G_T_10075, 0), ))
                    ___frontier_10071_alt_10105_nnz_count_10109 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    _short_circuit_10871 = Finch.ShortCircuitScalar{false, Bool}()
                    ____frontier_10071_alt_10105_nnz_count_10109_local_10925 = Finch.Scalar{0, Int64}(0)
                    (__G_T_10075_stored_10084, __G_T_10075_stored_10133, __G_T_10075_stored_10163, __frontier_10071_alt_10105, _G_T_10075, _G_stored_10080, _G_stored_10117, _G_stored_10147, _frontier_10071, _frontier_alt_10089, G, frontier, level, level_idx, unvisited, ___frontier_10071_alt_10105_nnz_count_10109, ) = kernel_f06f1898e76f4881a159ea8d95483b66(_frontier_alt_10089, _G_T_10075, unvisited, __G_T_10075_stored_10084, __G_T_10075_stored_10133, __G_T_10075_stored_10163, _G_stored_10080, _G_stored_10117, _G_stored_10147, _frontier_10071, G, frontier, level, level_idx, __frontier_10071_alt_10105, ___frontier_10071_alt_10105_nnz_count_10109, _short_circuit_10871, ____frontier_10071_alt_10105_nnz_count_10109_local_10925, finch_size(_frontier_alt_10089, 0), finch_size(_frontier_alt_10089, 1), finch_size(_G_T_10075, 0))
                    ____frontier_10071_alt_10105_nnz_count_10109_local_10925 = glam_release!(____frontier_10071_alt_10105_nnz_count_10109_local_10925, glam_args)
                    __frontier_10071_use_dense_10125 = glam_release!(__frontier_10071_use_dense_10125, glam_args)
                    _short_circuit_10871 = glam_release!(_short_circuit_10871, glam_args)
                    ___frontier_10071_alt_10105_stored_10135 = glam_nnz(__frontier_10071_alt_10105, ___frontier_10071_alt_10105_nnz_count_10109, 0)
                    ___frontier_10071_alt_10105_stored_10136 = glam_nnz(__frontier_10071_alt_10105, ___frontier_10071_alt_10105_nnz_count_10109, 1)
                    ___frontier_10071_alt_10105_size_10137 = glam_size(__frontier_10071_alt_10105, 0)
                    ___frontier_10071_alt_10105_size_10138 = glam_size(__frontier_10071_alt_10105, 1)
                    __frontier_10071_use_dense_10125 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __frontier_10071_to_sparse_10139 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_10075_stored_10084, __G_T_10075_stored_10133, __G_T_10075_stored_10163, __frontier_10071_alt_10105, __frontier_10071_to_sparse_10139, __frontier_10071_use_dense_10125, _G_T_10075, _G_stored_10080, _G_stored_10117, _G_stored_10147, _frontier_10071, _frontier_alt_10089, G, frontier, level, level_idx, unvisited, ) = kernel_9a2aa372a95043ca9974f534514d8ff6(___frontier_10071_alt_10105_stored_10135, ___frontier_10071_alt_10105_stored_10136, ___frontier_10071_alt_10105_size_10137, ___frontier_10071_alt_10105_size_10138, __G_T_10075_stored_10084, __G_T_10075_stored_10133, __G_T_10075_stored_10163, __frontier_10071_alt_10105, _G_T_10075, _G_stored_10080, _G_stored_10117, _G_stored_10147, _frontier_10071, _frontier_alt_10089, G, frontier, level, level_idx, unvisited, __frontier_10071_use_dense_10125, __frontier_10071_to_sparse_10139)
                    ___frontier_10071_alt_10105_size_10137 = glam_release!(___frontier_10071_alt_10105_size_10137, glam_args)
                    ___frontier_10071_alt_10105_size_10138 = glam_release!(___frontier_10071_alt_10105_size_10138, glam_args)
                    ___frontier_10071_alt_10105_stored_10135 = glam_release!(___frontier_10071_alt_10105_stored_10135, glam_args)
                    ___frontier_10071_alt_10105_stored_10136 = glam_release!(___frontier_10071_alt_10105_stored_10136, glam_args)
                    if __frontier_10071_to_sparse_10139[]
                        __frontier_10071_to_sparse_10139 = glam_release!(__frontier_10071_to_sparse_10139, glam_args)
                        _frontier_10071 = glam_release!(_frontier_10071, glam_args)
                        _frontier_10071 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_10071_alt_10105, 0), finch_size(__frontier_10071_alt_10105, 1), ))
                        (__G_T_10075_stored_10084, __G_T_10075_stored_10133, __G_T_10075_stored_10163, __frontier_10071_alt_10105, __frontier_10071_use_dense_10125, _G_T_10075, _G_stored_10080, _G_stored_10117, _G_stored_10147, _frontier_10071, _frontier_alt_10089, G, frontier, level, level_idx, unvisited, ) = kernel_62e660ccc1bd425c91ba0729b791f060(__frontier_10071_alt_10105, __G_T_10075_stored_10084, __G_T_10075_stored_10133, __G_T_10075_stored_10163, __frontier_10071_use_dense_10125, _G_T_10075, _G_stored_10080, _G_stored_10117, _G_stored_10147, _frontier_alt_10089, G, frontier, level, level_idx, unvisited, _frontier_10071, finch_size(__frontier_10071_alt_10105, 0), finch_size(__frontier_10071_alt_10105, 1))
                    else
                        __frontier_10071_to_sparse_10139 = glam_release!(__frontier_10071_to_sparse_10139, glam_args)
                    end
                else
                    _frontier_10071 = glam_release!(_frontier_10071, glam_args)
                    _frontier_10071 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_frontier_alt_10089, 0), finch_size(_G_T_10075, 0), ))
                    _short_circuit_10928 = Finch.ShortCircuitScalar{false, Bool}()
                    (__G_T_10075_stored_10084, __G_T_10075_stored_10133, __G_T_10075_stored_10163, __frontier_10071_alt_10105, __frontier_10071_use_dense_10125, _G_T_10075, _G_stored_10080, _G_stored_10117, _G_stored_10147, _frontier_10071, _frontier_alt_10089, G, frontier, level, level_idx, unvisited, ) = kernel_d6250853a1d74b938cdc96e8edde9674(_frontier_alt_10089, _G_T_10075, unvisited, __G_T_10075_stored_10084, __G_T_10075_stored_10133, __G_T_10075_stored_10163, __frontier_10071_alt_10105, __frontier_10071_use_dense_10125, _G_stored_10080, _G_stored_10117, _G_stored_10147, G, frontier, level, level_idx, _frontier_10071, _short_circuit_10928, finch_size(_frontier_alt_10089, 0), finch_size(_frontier_alt_10089, 1), finch_size(_G_T_10075, 0))
                    _short_circuit_10928 = glam_release!(_short_circuit_10928, glam_args)
                end
                __frontier_10071_in_dense_10108 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_10075_stored_10084, __G_T_10075_stored_10133, __G_T_10075_stored_10163, __frontier_10071_alt_10105, __frontier_10071_in_dense_10108, _G_T_10075, _G_stored_10080, _G_stored_10117, _G_stored_10147, _frontier_10071, _frontier_alt_10089, G, frontier, level, level_idx, unvisited, ) = kernel_1fe13f1735fa462882c540dc4a36b174(__frontier_10071_use_dense_10125, __G_T_10075_stored_10084, __G_T_10075_stored_10133, __G_T_10075_stored_10163, __frontier_10071_alt_10105, _G_T_10075, _G_stored_10080, _G_stored_10117, _G_stored_10147, _frontier_10071, _frontier_alt_10089, G, frontier, level, level_idx, unvisited, __frontier_10071_in_dense_10108)
                __frontier_10071_use_dense_10125 = glam_release!(__frontier_10071_use_dense_10125, glam_args)
            end
        else
            _frontier_in_dense_10092 = glam_release!(_frontier_in_dense_10092, glam_args)
            _unvisited_nnz_delta_10349 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            _level_idx_local_10406 = Finch.Scalar{0, Int64}(0)
            __unvisited_nnz_delta_10349_local_10409 = Finch.Scalar{0, Int64}(0)
            (__G_T_10075_stored_10084, __G_T_10075_stored_10133, __G_T_10075_stored_10163, __frontier_10071_alt_10105, _G_T_10075, _G_stored_10080, _G_stored_10117, _G_stored_10147, _frontier_10071, _frontier_alt_10089, G, frontier, level, level_idx, unvisited, _unvisited_nnz_count_10081, ) = kernel_500ca61cad09467da1d7c65ae59f67cc(level, frontier, level_idx, unvisited, __G_T_10075_stored_10084, __G_T_10075_stored_10133, __G_T_10075_stored_10163, __frontier_10071_alt_10105, _G_T_10075, _G_stored_10080, _G_stored_10117, _G_stored_10147, _frontier_10071, _frontier_alt_10089, G, _unvisited_nnz_count_10081, _unvisited_nnz_delta_10349, _level_idx_local_10406, __unvisited_nnz_delta_10349_local_10409, finch_size(level, 0), finch_size(level, 1))
            __unvisited_nnz_delta_10349_local_10409 = glam_release!(__unvisited_nnz_delta_10349_local_10409, glam_args)
            _level_idx_local_10406 = glam_release!(_level_idx_local_10406, glam_args)
            _unvisited_nnz_delta_10349 = glam_release!(_unvisited_nnz_delta_10349, glam_args)
            _frontier_stored_10076 = glam_dimension_size(frontier, 0)
            _unvisited_size_10077 = glam_size(unvisited, 0)
            _frontier_stored_10078 = glam_dimension_size(frontier, 1)
            _G_size_10079 = glam_size(G, 0)
            _unvisited_stored_10082 = glam_nnz(unvisited, _unvisited_nnz_count_10081, 1)
            __G_T_10075_size_10083 = glam_size(_G_T_10075, 0)
            _frontier_size_10085 = glam_size(frontier, 1)
            _push_pull_cost_10086 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _push_pull_cost_10087 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _push_pull_condition_10088 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__G_T_10075_stored_10084, __G_T_10075_stored_10133, __G_T_10075_stored_10163, __frontier_10071_alt_10105, _G_T_10075, _G_stored_10080, _G_stored_10117, _G_stored_10147, _frontier_10071, _frontier_alt_10089, _push_pull_condition_10088, G, frontier, level, level_idx, unvisited, ) = kernel_53df38cb349b40aab0f04e5a6db7d9e4(_frontier_stored_10076, _unvisited_size_10077, _frontier_stored_10078, _G_size_10079, _G_stored_10080, _unvisited_stored_10082, __G_T_10075_size_10083, __G_T_10075_stored_10084, _frontier_size_10085, __G_T_10075_stored_10133, __G_T_10075_stored_10163, __frontier_10071_alt_10105, _G_T_10075, _G_stored_10117, _G_stored_10147, _frontier_10071, _frontier_alt_10089, G, frontier, level, level_idx, unvisited, _push_pull_cost_10086, _push_pull_cost_10087, _push_pull_condition_10088)
            __G_T_10075_size_10083 = glam_release!(__G_T_10075_size_10083, glam_args)
            _G_size_10079 = glam_release!(_G_size_10079, glam_args)
            _frontier_size_10085 = glam_release!(_frontier_size_10085, glam_args)
            _frontier_stored_10076 = glam_release!(_frontier_stored_10076, glam_args)
            _frontier_stored_10078 = glam_release!(_frontier_stored_10078, glam_args)
            _push_pull_cost_10086 = glam_release!(_push_pull_cost_10086, glam_args)
            _push_pull_cost_10087 = glam_release!(_push_pull_cost_10087, glam_args)
            _unvisited_size_10077 = glam_release!(_unvisited_size_10077, glam_args)
            _unvisited_stored_10082 = glam_release!(_unvisited_stored_10082, glam_args)
            if _push_pull_condition_10088[]
                _push_pull_condition_10088 = glam_release!(_push_pull_condition_10088, glam_args)
                ___frontier_10071_alt_10105_size_10141 = glam_size(__frontier_10071_alt_10105, 0)
                ___frontier_10071_alt_10105_size_10142 = glam_size(__frontier_10071_alt_10105, 1)
                _frontier_stored_10143 = glam_dimension_size(frontier, 0)
                _unvisited_size_10144 = glam_size(unvisited, 0)
                _frontier_stored_10145 = glam_dimension_size(frontier, 1)
                _G_size_10146 = glam_size(G, 0)
                _unvisited_size_10148 = glam_size(unvisited, 1)
                __frontier_10071_est_10149 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                __frontier_10071_use_dense_10140 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_10075_stored_10084, __G_T_10075_stored_10133, __G_T_10075_stored_10163, __frontier_10071_alt_10105, __frontier_10071_use_dense_10140, _G_T_10075, _G_stored_10080, _G_stored_10117, _G_stored_10147, _frontier_10071, _frontier_alt_10089, G, frontier, level, level_idx, unvisited, ) = kernel_3215fd8eaf824dc4969d53f22852c69c(_frontier_stored_10143, _unvisited_size_10144, _frontier_stored_10145, _G_size_10146, _G_stored_10147, _unvisited_size_10148, ___frontier_10071_alt_10105_size_10141, ___frontier_10071_alt_10105_size_10142, __G_T_10075_stored_10084, __G_T_10075_stored_10133, __G_T_10075_stored_10163, __frontier_10071_alt_10105, _G_T_10075, _G_stored_10080, _G_stored_10117, _frontier_10071, _frontier_alt_10089, G, frontier, level, level_idx, unvisited, __frontier_10071_est_10149, __frontier_10071_use_dense_10140)
                ___frontier_10071_alt_10105_size_10141 = glam_release!(___frontier_10071_alt_10105_size_10141, glam_args)
                ___frontier_10071_alt_10105_size_10142 = glam_release!(___frontier_10071_alt_10105_size_10142, glam_args)
                __frontier_10071_est_10149 = glam_release!(__frontier_10071_est_10149, glam_args)
                _G_size_10146 = glam_release!(_G_size_10146, glam_args)
                _frontier_stored_10143 = glam_release!(_frontier_stored_10143, glam_args)
                _frontier_stored_10145 = glam_release!(_frontier_stored_10145, glam_args)
                _unvisited_size_10144 = glam_release!(_unvisited_size_10144, glam_args)
                _unvisited_size_10148 = glam_release!(_unvisited_size_10148, glam_args)
                if __frontier_10071_use_dense_10140[]
                    ___frontier_10071_alt_10105_nnz_count_10109 = glam_release!(___frontier_10071_alt_10105_nnz_count_10109, glam_args)
                    __frontier_10071_alt_10105 = glam_release!(__frontier_10071_alt_10105, glam_args)
                    __frontier_10071_alt_10105 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(frontier, 0), finch_size(G, 1), ))
                    ___frontier_10071_alt_10105_nnz_count_10109 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    ____frontier_10071_alt_10105_nnz_count_10109_local_11323 = Finch.Scalar{0, Int64}(0)
                    (__G_T_10075_stored_10084, __G_T_10075_stored_10133, __G_T_10075_stored_10163, __frontier_10071_alt_10105, _G_T_10075, _G_stored_10080, _G_stored_10117, _G_stored_10147, _frontier_10071, _frontier_alt_10089, G, frontier, level, level_idx, unvisited, ___frontier_10071_alt_10105_nnz_count_10109, ) = kernel_d9e04d189bc649108ab90f87ebef0952(frontier, G, unvisited, __G_T_10075_stored_10084, __G_T_10075_stored_10133, __G_T_10075_stored_10163, _G_T_10075, _G_stored_10080, _G_stored_10117, _G_stored_10147, _frontier_10071, _frontier_alt_10089, level, level_idx, __frontier_10071_alt_10105, ___frontier_10071_alt_10105_nnz_count_10109, ____frontier_10071_alt_10105_nnz_count_10109_local_11323, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(G, 1))
                    ____frontier_10071_alt_10105_nnz_count_10109_local_11323 = glam_release!(____frontier_10071_alt_10105_nnz_count_10109_local_11323, glam_args)
                    __frontier_10071_use_dense_10140 = glam_release!(__frontier_10071_use_dense_10140, glam_args)
                    ___frontier_10071_alt_10105_stored_10150 = glam_nnz(__frontier_10071_alt_10105, ___frontier_10071_alt_10105_nnz_count_10109, 0)
                    ___frontier_10071_alt_10105_stored_10151 = glam_nnz(__frontier_10071_alt_10105, ___frontier_10071_alt_10105_nnz_count_10109, 1)
                    ___frontier_10071_alt_10105_size_10152 = glam_size(__frontier_10071_alt_10105, 0)
                    ___frontier_10071_alt_10105_size_10153 = glam_size(__frontier_10071_alt_10105, 1)
                    __frontier_10071_use_dense_10140 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __frontier_10071_to_sparse_10154 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_10075_stored_10084, __G_T_10075_stored_10133, __G_T_10075_stored_10163, __frontier_10071_alt_10105, __frontier_10071_to_sparse_10154, __frontier_10071_use_dense_10140, _G_T_10075, _G_stored_10080, _G_stored_10117, _G_stored_10147, _frontier_10071, _frontier_alt_10089, G, frontier, level, level_idx, unvisited, ) = kernel_9a2aa372a95043ca9974f534514d8ff6(___frontier_10071_alt_10105_stored_10150, ___frontier_10071_alt_10105_stored_10151, ___frontier_10071_alt_10105_size_10152, ___frontier_10071_alt_10105_size_10153, __G_T_10075_stored_10084, __G_T_10075_stored_10133, __G_T_10075_stored_10163, __frontier_10071_alt_10105, _G_T_10075, _G_stored_10080, _G_stored_10117, _G_stored_10147, _frontier_10071, _frontier_alt_10089, G, frontier, level, level_idx, unvisited, __frontier_10071_use_dense_10140, __frontier_10071_to_sparse_10154)
                    ___frontier_10071_alt_10105_size_10152 = glam_release!(___frontier_10071_alt_10105_size_10152, glam_args)
                    ___frontier_10071_alt_10105_size_10153 = glam_release!(___frontier_10071_alt_10105_size_10153, glam_args)
                    ___frontier_10071_alt_10105_stored_10150 = glam_release!(___frontier_10071_alt_10105_stored_10150, glam_args)
                    ___frontier_10071_alt_10105_stored_10151 = glam_release!(___frontier_10071_alt_10105_stored_10151, glam_args)
                    if __frontier_10071_to_sparse_10154[]
                        __frontier_10071_to_sparse_10154 = glam_release!(__frontier_10071_to_sparse_10154, glam_args)
                        _frontier_10071 = glam_release!(_frontier_10071, glam_args)
                        _frontier_10071 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_10071_alt_10105, 0), finch_size(__frontier_10071_alt_10105, 1), ))
                        (__G_T_10075_stored_10084, __G_T_10075_stored_10133, __G_T_10075_stored_10163, __frontier_10071_alt_10105, __frontier_10071_use_dense_10140, _G_T_10075, _G_stored_10080, _G_stored_10117, _G_stored_10147, _frontier_10071, _frontier_alt_10089, G, frontier, level, level_idx, unvisited, ) = kernel_62e660ccc1bd425c91ba0729b791f060(__frontier_10071_alt_10105, __G_T_10075_stored_10084, __G_T_10075_stored_10133, __G_T_10075_stored_10163, __frontier_10071_use_dense_10140, _G_T_10075, _G_stored_10080, _G_stored_10117, _G_stored_10147, _frontier_alt_10089, G, frontier, level, level_idx, unvisited, _frontier_10071, finch_size(__frontier_10071_alt_10105, 0), finch_size(__frontier_10071_alt_10105, 1))
                    else
                        __frontier_10071_to_sparse_10154 = glam_release!(__frontier_10071_to_sparse_10154, glam_args)
                    end
                else
                    _frontier_10071 = glam_release!(_frontier_10071, glam_args)
                    _frontier_10071 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(frontier, 0), finch_size(G, 1), ))
                    (__G_T_10075_stored_10084, __G_T_10075_stored_10133, __G_T_10075_stored_10163, __frontier_10071_alt_10105, __frontier_10071_use_dense_10140, _G_T_10075, _G_stored_10080, _G_stored_10117, _G_stored_10147, _frontier_10071, _frontier_alt_10089, G, frontier, level, level_idx, unvisited, ) = kernel_f5e0c65dc1314bef9f25e442e0753333(frontier, G, unvisited, __G_T_10075_stored_10084, __G_T_10075_stored_10133, __G_T_10075_stored_10163, __frontier_10071_alt_10105, __frontier_10071_use_dense_10140, _G_T_10075, _G_stored_10080, _G_stored_10117, _G_stored_10147, _frontier_alt_10089, level, level_idx, _frontier_10071, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(G, 1))
                end
                __frontier_10071_in_dense_10108 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_10075_stored_10084, __G_T_10075_stored_10133, __G_T_10075_stored_10163, __frontier_10071_alt_10105, __frontier_10071_in_dense_10108, _G_T_10075, _G_stored_10080, _G_stored_10117, _G_stored_10147, _frontier_10071, _frontier_alt_10089, G, frontier, level, level_idx, unvisited, ) = kernel_1fe13f1735fa462882c540dc4a36b174(__frontier_10071_use_dense_10140, __G_T_10075_stored_10084, __G_T_10075_stored_10133, __G_T_10075_stored_10163, __frontier_10071_alt_10105, _G_T_10075, _G_stored_10080, _G_stored_10117, _G_stored_10147, _frontier_10071, _frontier_alt_10089, G, frontier, level, level_idx, unvisited, __frontier_10071_in_dense_10108)
                __frontier_10071_use_dense_10140 = glam_release!(__frontier_10071_use_dense_10140, glam_args)
            else
                _push_pull_condition_10088 = glam_release!(_push_pull_condition_10088, glam_args)
                ___frontier_10071_alt_10105_size_10156 = glam_size(__frontier_10071_alt_10105, 0)
                ___frontier_10071_alt_10105_size_10157 = glam_size(__frontier_10071_alt_10105, 1)
                _frontier_stored_10158 = glam_dimension_size(frontier, 0)
                _unvisited_size_10159 = glam_size(unvisited, 0)
                __G_T_10075_size_10160 = glam_size(_G_T_10075, 0)
                _unvisited_size_10161 = glam_size(unvisited, 1)
                _frontier_stored_10162 = glam_dimension_size(frontier, 1)
                _frontier_size_10164 = glam_size(frontier, 1)
                __frontier_10071_est_10165 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                __frontier_10071_use_dense_10155 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_10075_stored_10084, __G_T_10075_stored_10133, __G_T_10075_stored_10163, __frontier_10071_alt_10105, __frontier_10071_use_dense_10155, _G_T_10075, _G_stored_10080, _G_stored_10117, _G_stored_10147, _frontier_10071, _frontier_alt_10089, G, frontier, level, level_idx, unvisited, ) = kernel_df0cdbd966de459ca66afcd05ab4d877(_frontier_stored_10158, _unvisited_size_10159, __G_T_10075_size_10160, _unvisited_size_10161, _frontier_stored_10162, __G_T_10075_stored_10163, _frontier_size_10164, ___frontier_10071_alt_10105_size_10156, ___frontier_10071_alt_10105_size_10157, __G_T_10075_stored_10084, __G_T_10075_stored_10133, __frontier_10071_alt_10105, _G_T_10075, _G_stored_10080, _G_stored_10117, _G_stored_10147, _frontier_10071, _frontier_alt_10089, G, frontier, level, level_idx, unvisited, __frontier_10071_est_10165, __frontier_10071_use_dense_10155)
                ___frontier_10071_alt_10105_size_10156 = glam_release!(___frontier_10071_alt_10105_size_10156, glam_args)
                ___frontier_10071_alt_10105_size_10157 = glam_release!(___frontier_10071_alt_10105_size_10157, glam_args)
                __G_T_10075_size_10160 = glam_release!(__G_T_10075_size_10160, glam_args)
                __frontier_10071_est_10165 = glam_release!(__frontier_10071_est_10165, glam_args)
                _frontier_size_10164 = glam_release!(_frontier_size_10164, glam_args)
                _frontier_stored_10158 = glam_release!(_frontier_stored_10158, glam_args)
                _frontier_stored_10162 = glam_release!(_frontier_stored_10162, glam_args)
                _unvisited_size_10159 = glam_release!(_unvisited_size_10159, glam_args)
                _unvisited_size_10161 = glam_release!(_unvisited_size_10161, glam_args)
                if __frontier_10071_use_dense_10155[]
                    ___frontier_10071_alt_10105_nnz_count_10109 = glam_release!(___frontier_10071_alt_10105_nnz_count_10109, glam_args)
                    __frontier_10071_alt_10105 = glam_release!(__frontier_10071_alt_10105, glam_args)
                    __frontier_10071_alt_10105 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(frontier, 0), finch_size(_G_T_10075, 0), ))
                    ___frontier_10071_alt_10105_nnz_count_10109 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    _short_circuit_11601 = Finch.ShortCircuitScalar{false, Bool}()
                    ____frontier_10071_alt_10105_nnz_count_10109_local_11655 = Finch.Scalar{0, Int64}(0)
                    (__G_T_10075_stored_10084, __G_T_10075_stored_10133, __G_T_10075_stored_10163, __frontier_10071_alt_10105, _G_T_10075, _G_stored_10080, _G_stored_10117, _G_stored_10147, _frontier_10071, _frontier_alt_10089, G, frontier, level, level_idx, unvisited, ___frontier_10071_alt_10105_nnz_count_10109, ) = kernel_65cff7a73bff46ef9bd091fcd1cdfda4(frontier, _G_T_10075, unvisited, __G_T_10075_stored_10084, __G_T_10075_stored_10133, __G_T_10075_stored_10163, _G_stored_10080, _G_stored_10117, _G_stored_10147, _frontier_10071, _frontier_alt_10089, G, level, level_idx, __frontier_10071_alt_10105, ___frontier_10071_alt_10105_nnz_count_10109, _short_circuit_11601, ____frontier_10071_alt_10105_nnz_count_10109_local_11655, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(_G_T_10075, 0))
                    ____frontier_10071_alt_10105_nnz_count_10109_local_11655 = glam_release!(____frontier_10071_alt_10105_nnz_count_10109_local_11655, glam_args)
                    __frontier_10071_use_dense_10155 = glam_release!(__frontier_10071_use_dense_10155, glam_args)
                    _short_circuit_11601 = glam_release!(_short_circuit_11601, glam_args)
                    ___frontier_10071_alt_10105_stored_10166 = glam_nnz(__frontier_10071_alt_10105, ___frontier_10071_alt_10105_nnz_count_10109, 0)
                    ___frontier_10071_alt_10105_stored_10167 = glam_nnz(__frontier_10071_alt_10105, ___frontier_10071_alt_10105_nnz_count_10109, 1)
                    ___frontier_10071_alt_10105_size_10168 = glam_size(__frontier_10071_alt_10105, 0)
                    ___frontier_10071_alt_10105_size_10169 = glam_size(__frontier_10071_alt_10105, 1)
                    __frontier_10071_use_dense_10155 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __frontier_10071_to_sparse_10170 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_10075_stored_10084, __G_T_10075_stored_10133, __G_T_10075_stored_10163, __frontier_10071_alt_10105, __frontier_10071_to_sparse_10170, __frontier_10071_use_dense_10155, _G_T_10075, _G_stored_10080, _G_stored_10117, _G_stored_10147, _frontier_10071, _frontier_alt_10089, G, frontier, level, level_idx, unvisited, ) = kernel_9a2aa372a95043ca9974f534514d8ff6(___frontier_10071_alt_10105_stored_10166, ___frontier_10071_alt_10105_stored_10167, ___frontier_10071_alt_10105_size_10168, ___frontier_10071_alt_10105_size_10169, __G_T_10075_stored_10084, __G_T_10075_stored_10133, __G_T_10075_stored_10163, __frontier_10071_alt_10105, _G_T_10075, _G_stored_10080, _G_stored_10117, _G_stored_10147, _frontier_10071, _frontier_alt_10089, G, frontier, level, level_idx, unvisited, __frontier_10071_use_dense_10155, __frontier_10071_to_sparse_10170)
                    ___frontier_10071_alt_10105_size_10168 = glam_release!(___frontier_10071_alt_10105_size_10168, glam_args)
                    ___frontier_10071_alt_10105_size_10169 = glam_release!(___frontier_10071_alt_10105_size_10169, glam_args)
                    ___frontier_10071_alt_10105_stored_10166 = glam_release!(___frontier_10071_alt_10105_stored_10166, glam_args)
                    ___frontier_10071_alt_10105_stored_10167 = glam_release!(___frontier_10071_alt_10105_stored_10167, glam_args)
                    if __frontier_10071_to_sparse_10170[]
                        __frontier_10071_to_sparse_10170 = glam_release!(__frontier_10071_to_sparse_10170, glam_args)
                        _frontier_10071 = glam_release!(_frontier_10071, glam_args)
                        _frontier_10071 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_10071_alt_10105, 0), finch_size(__frontier_10071_alt_10105, 1), ))
                        (__G_T_10075_stored_10084, __G_T_10075_stored_10133, __G_T_10075_stored_10163, __frontier_10071_alt_10105, __frontier_10071_use_dense_10155, _G_T_10075, _G_stored_10080, _G_stored_10117, _G_stored_10147, _frontier_10071, _frontier_alt_10089, G, frontier, level, level_idx, unvisited, ) = kernel_62e660ccc1bd425c91ba0729b791f060(__frontier_10071_alt_10105, __G_T_10075_stored_10084, __G_T_10075_stored_10133, __G_T_10075_stored_10163, __frontier_10071_use_dense_10155, _G_T_10075, _G_stored_10080, _G_stored_10117, _G_stored_10147, _frontier_alt_10089, G, frontier, level, level_idx, unvisited, _frontier_10071, finch_size(__frontier_10071_alt_10105, 0), finch_size(__frontier_10071_alt_10105, 1))
                    else
                        __frontier_10071_to_sparse_10170 = glam_release!(__frontier_10071_to_sparse_10170, glam_args)
                    end
                else
                    _frontier_10071 = glam_release!(_frontier_10071, glam_args)
                    _frontier_10071 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(frontier, 0), finch_size(_G_T_10075, 0), ))
                    _short_circuit_11658 = Finch.ShortCircuitScalar{false, Bool}()
                    (__G_T_10075_stored_10084, __G_T_10075_stored_10133, __G_T_10075_stored_10163, __frontier_10071_alt_10105, __frontier_10071_use_dense_10155, _G_T_10075, _G_stored_10080, _G_stored_10117, _G_stored_10147, _frontier_10071, _frontier_alt_10089, G, frontier, level, level_idx, unvisited, ) = kernel_0b1fe8a4fc934670836268c1b1ef9e46(frontier, _G_T_10075, unvisited, __G_T_10075_stored_10084, __G_T_10075_stored_10133, __G_T_10075_stored_10163, __frontier_10071_alt_10105, __frontier_10071_use_dense_10155, _G_stored_10080, _G_stored_10117, _G_stored_10147, _frontier_alt_10089, G, level, level_idx, _frontier_10071, _short_circuit_11658, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(_G_T_10075, 0))
                    _short_circuit_11658 = glam_release!(_short_circuit_11658, glam_args)
                end
                __frontier_10071_in_dense_10108 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_10075_stored_10084, __G_T_10075_stored_10133, __G_T_10075_stored_10163, __frontier_10071_alt_10105, __frontier_10071_in_dense_10108, _G_T_10075, _G_stored_10080, _G_stored_10117, _G_stored_10147, _frontier_10071, _frontier_alt_10089, G, frontier, level, level_idx, unvisited, ) = kernel_1fe13f1735fa462882c540dc4a36b174(__frontier_10071_use_dense_10155, __G_T_10075_stored_10084, __G_T_10075_stored_10133, __G_T_10075_stored_10163, __frontier_10071_alt_10105, _G_T_10075, _G_stored_10080, _G_stored_10117, _G_stored_10147, _frontier_10071, _frontier_alt_10089, G, frontier, level, level_idx, unvisited, __frontier_10071_in_dense_10108)
                __frontier_10071_use_dense_10155 = glam_release!(__frontier_10071_use_dense_10155, glam_args)
            end
        end
        __frontier_alt_10089_size_10095 = glam_size(_frontier_alt_10089, 0)
        __frontier_alt_10089_size_10096 = glam_size(_frontier_alt_10089, 1)
        if __frontier_10071_in_dense_10108[]
            __frontier_10071_stored_10097 = glam_nnz(__frontier_10071_alt_10105, ___frontier_10071_alt_10105_nnz_count_10109, 0)
            __frontier_10071_stored_10098 = glam_nnz(__frontier_10071_alt_10105, ___frontier_10071_alt_10105_nnz_count_10109, 1)
            _frontier_est_10099 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _frontier_use_dense_10094 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__G_T_10075_stored_10084, __G_T_10075_stored_10133, __G_T_10075_stored_10163, __frontier_10071_alt_10105, __frontier_10071_in_dense_10108, _G_T_10075, _G_stored_10080, _G_stored_10117, _G_stored_10147, _frontier_10071, _frontier_alt_10089, _frontier_use_dense_10094, G, frontier, level, level_idx, unvisited, ) = kernel_7a35a1e8d3a34131873080a425d384b3(__frontier_10071_stored_10097, __frontier_10071_stored_10098, __frontier_alt_10089_size_10095, __frontier_alt_10089_size_10096, __G_T_10075_stored_10084, __G_T_10075_stored_10133, __G_T_10075_stored_10163, __frontier_10071_alt_10105, __frontier_10071_in_dense_10108, _G_T_10075, _G_stored_10080, _G_stored_10117, _G_stored_10147, _frontier_10071, _frontier_alt_10089, G, frontier, level, level_idx, unvisited, _frontier_est_10099, _frontier_use_dense_10094)
            __frontier_10071_stored_10097 = glam_release!(__frontier_10071_stored_10097, glam_args)
            __frontier_10071_stored_10098 = glam_release!(__frontier_10071_stored_10098, glam_args)
            __frontier_alt_10089_size_10095 = glam_release!(__frontier_alt_10089_size_10095, glam_args)
            __frontier_alt_10089_size_10096 = glam_release!(__frontier_alt_10089_size_10096, glam_args)
            _frontier_est_10099 = glam_release!(_frontier_est_10099, glam_args)
            if _frontier_use_dense_10094[]
                __frontier_alt_10089_nnz_count_10093 = glam_release!(__frontier_alt_10089_nnz_count_10093, glam_args)
                _frontier_alt_10089 = glam_release!(_frontier_alt_10089, glam_args)
                _frontier_alt_10089 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(__frontier_10071_alt_10105, 0), finch_size(__frontier_10071_alt_10105, 1), ))
                __frontier_alt_10089_nnz_count_10093 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                ___frontier_alt_10089_nnz_count_10093_local_12034 = Finch.Scalar{0, Int64}(0)
                (__G_T_10075_stored_10084, __G_T_10075_stored_10133, __G_T_10075_stored_10163, __frontier_10071_alt_10105, __frontier_10071_in_dense_10108, _G_T_10075, _G_stored_10080, _G_stored_10117, _G_stored_10147, _frontier_10071, _frontier_alt_10089, G, frontier, level, level_idx, unvisited, __frontier_alt_10089_nnz_count_10093, ) = kernel_786d41b287c54f77828d9e81fe304314(__frontier_10071_alt_10105, __G_T_10075_stored_10084, __G_T_10075_stored_10133, __G_T_10075_stored_10163, __frontier_10071_in_dense_10108, _G_T_10075, _G_stored_10080, _G_stored_10117, _G_stored_10147, _frontier_10071, G, frontier, level, level_idx, unvisited, _frontier_alt_10089, __frontier_alt_10089_nnz_count_10093, ___frontier_alt_10089_nnz_count_10093_local_12034, finch_size(__frontier_10071_alt_10105, 0), finch_size(__frontier_10071_alt_10105, 1))
                ___frontier_alt_10089_nnz_count_10093_local_12034 = glam_release!(___frontier_alt_10089_nnz_count_10093_local_12034, glam_args)
                _frontier_use_dense_10094 = glam_release!(_frontier_use_dense_10094, glam_args)
                __frontier_alt_10089_stored_10100 = glam_nnz(_frontier_alt_10089, __frontier_alt_10089_nnz_count_10093, 0)
                __frontier_alt_10089_stored_10101 = glam_nnz(_frontier_alt_10089, __frontier_alt_10089_nnz_count_10093, 1)
                __frontier_alt_10089_size_10102 = glam_size(_frontier_alt_10089, 0)
                __frontier_alt_10089_size_10103 = glam_size(_frontier_alt_10089, 1)
                _frontier_use_dense_10094 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _frontier_to_sparse_10104 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_10075_stored_10084, __G_T_10075_stored_10133, __G_T_10075_stored_10163, __frontier_10071_alt_10105, __frontier_10071_in_dense_10108, _G_T_10075, _G_stored_10080, _G_stored_10117, _G_stored_10147, _frontier_10071, _frontier_alt_10089, _frontier_to_sparse_10104, _frontier_use_dense_10094, G, frontier, level, level_idx, unvisited, ) = kernel_a4c050ee81b54471b8a62b1ae43b9458(__frontier_alt_10089_stored_10100, __frontier_alt_10089_stored_10101, __frontier_alt_10089_size_10102, __frontier_alt_10089_size_10103, __G_T_10075_stored_10084, __G_T_10075_stored_10133, __G_T_10075_stored_10163, __frontier_10071_alt_10105, __frontier_10071_in_dense_10108, _G_T_10075, _G_stored_10080, _G_stored_10117, _G_stored_10147, _frontier_10071, _frontier_alt_10089, G, frontier, level, level_idx, unvisited, _frontier_use_dense_10094, _frontier_to_sparse_10104)
                __frontier_alt_10089_size_10102 = glam_release!(__frontier_alt_10089_size_10102, glam_args)
                __frontier_alt_10089_size_10103 = glam_release!(__frontier_alt_10089_size_10103, glam_args)
                __frontier_alt_10089_stored_10100 = glam_release!(__frontier_alt_10089_stored_10100, glam_args)
                __frontier_alt_10089_stored_10101 = glam_release!(__frontier_alt_10089_stored_10101, glam_args)
                if _frontier_to_sparse_10104[]
                    _frontier_to_sparse_10104 = glam_release!(_frontier_to_sparse_10104, glam_args)
                    frontier = glam_release!(frontier, glam_args)
                    frontier = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_10071_alt_10105, 0), finch_size(__frontier_10071_alt_10105, 1), ))
                    (__G_T_10075_stored_10084, __G_T_10075_stored_10133, __G_T_10075_stored_10163, __frontier_10071_alt_10105, __frontier_10071_in_dense_10108, _G_T_10075, _G_stored_10080, _G_stored_10117, _G_stored_10147, _frontier_10071, _frontier_alt_10089, _frontier_use_dense_10094, G, frontier, level, level_idx, unvisited, ) = kernel_3ed2feaec32841838c6968b709ac7f5b(__frontier_10071_alt_10105, __G_T_10075_stored_10084, __G_T_10075_stored_10133, __G_T_10075_stored_10163, __frontier_10071_in_dense_10108, _G_T_10075, _G_stored_10080, _G_stored_10117, _G_stored_10147, _frontier_10071, _frontier_alt_10089, _frontier_use_dense_10094, G, level, level_idx, unvisited, frontier, finch_size(__frontier_10071_alt_10105, 0), finch_size(__frontier_10071_alt_10105, 1))
                else
                    _frontier_to_sparse_10104 = glam_release!(_frontier_to_sparse_10104, glam_args)
                end
            else
                frontier = glam_release!(frontier, glam_args)
                frontier = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_10071_alt_10105, 0), finch_size(__frontier_10071_alt_10105, 1), ))
                (__G_T_10075_stored_10084, __G_T_10075_stored_10133, __G_T_10075_stored_10163, __frontier_10071_alt_10105, __frontier_10071_in_dense_10108, _G_T_10075, _G_stored_10080, _G_stored_10117, _G_stored_10147, _frontier_10071, _frontier_alt_10089, _frontier_use_dense_10094, G, frontier, level, level_idx, unvisited, ) = kernel_3ed2feaec32841838c6968b709ac7f5b(__frontier_10071_alt_10105, __G_T_10075_stored_10084, __G_T_10075_stored_10133, __G_T_10075_stored_10163, __frontier_10071_in_dense_10108, _G_T_10075, _G_stored_10080, _G_stored_10117, _G_stored_10147, _frontier_10071, _frontier_alt_10089, _frontier_use_dense_10094, G, level, level_idx, unvisited, frontier, finch_size(__frontier_10071_alt_10105, 0), finch_size(__frontier_10071_alt_10105, 1))
            end
        else
            __frontier_10071_stored_10097 = glam_dimension_size(_frontier_10071, 0)
            __frontier_10071_stored_10098 = glam_dimension_size(_frontier_10071, 1)
            _frontier_est_10099 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _frontier_use_dense_10094 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__G_T_10075_stored_10084, __G_T_10075_stored_10133, __G_T_10075_stored_10163, __frontier_10071_alt_10105, __frontier_10071_in_dense_10108, _G_T_10075, _G_stored_10080, _G_stored_10117, _G_stored_10147, _frontier_10071, _frontier_alt_10089, _frontier_use_dense_10094, G, frontier, level, level_idx, unvisited, ) = kernel_7a35a1e8d3a34131873080a425d384b3(__frontier_10071_stored_10097, __frontier_10071_stored_10098, __frontier_alt_10089_size_10095, __frontier_alt_10089_size_10096, __G_T_10075_stored_10084, __G_T_10075_stored_10133, __G_T_10075_stored_10163, __frontier_10071_alt_10105, __frontier_10071_in_dense_10108, _G_T_10075, _G_stored_10080, _G_stored_10117, _G_stored_10147, _frontier_10071, _frontier_alt_10089, G, frontier, level, level_idx, unvisited, _frontier_est_10099, _frontier_use_dense_10094)
            __frontier_10071_stored_10097 = glam_release!(__frontier_10071_stored_10097, glam_args)
            __frontier_10071_stored_10098 = glam_release!(__frontier_10071_stored_10098, glam_args)
            __frontier_alt_10089_size_10095 = glam_release!(__frontier_alt_10089_size_10095, glam_args)
            __frontier_alt_10089_size_10096 = glam_release!(__frontier_alt_10089_size_10096, glam_args)
            _frontier_est_10099 = glam_release!(_frontier_est_10099, glam_args)
            if _frontier_use_dense_10094[]
                __frontier_alt_10089_nnz_count_10093 = glam_release!(__frontier_alt_10089_nnz_count_10093, glam_args)
                _frontier_alt_10089 = glam_release!(_frontier_alt_10089, glam_args)
                _frontier_alt_10089 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_frontier_10071, 0), finch_size(_frontier_10071, 1), ))
                __frontier_alt_10089_nnz_count_10093 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                ___frontier_alt_10089_nnz_count_10093_local_12313 = Finch.Scalar{0, Int64}(0)
                (__G_T_10075_stored_10084, __G_T_10075_stored_10133, __G_T_10075_stored_10163, __frontier_10071_alt_10105, __frontier_10071_in_dense_10108, _G_T_10075, _G_stored_10080, _G_stored_10117, _G_stored_10147, _frontier_10071, _frontier_alt_10089, G, frontier, level, level_idx, unvisited, __frontier_alt_10089_nnz_count_10093, ) = kernel_e229873178414b75bfc29a8578448fde(_frontier_10071, __G_T_10075_stored_10084, __G_T_10075_stored_10133, __G_T_10075_stored_10163, __frontier_10071_alt_10105, __frontier_10071_in_dense_10108, _G_T_10075, _G_stored_10080, _G_stored_10117, _G_stored_10147, G, frontier, level, level_idx, unvisited, _frontier_alt_10089, __frontier_alt_10089_nnz_count_10093, ___frontier_alt_10089_nnz_count_10093_local_12313, finch_size(_frontier_10071, 0), finch_size(_frontier_10071, 1))
                ___frontier_alt_10089_nnz_count_10093_local_12313 = glam_release!(___frontier_alt_10089_nnz_count_10093_local_12313, glam_args)
                _frontier_use_dense_10094 = glam_release!(_frontier_use_dense_10094, glam_args)
                __frontier_alt_10089_stored_10100 = glam_nnz(_frontier_alt_10089, __frontier_alt_10089_nnz_count_10093, 0)
                __frontier_alt_10089_stored_10101 = glam_nnz(_frontier_alt_10089, __frontier_alt_10089_nnz_count_10093, 1)
                __frontier_alt_10089_size_10102 = glam_size(_frontier_alt_10089, 0)
                __frontier_alt_10089_size_10103 = glam_size(_frontier_alt_10089, 1)
                _frontier_use_dense_10094 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _frontier_to_sparse_10104 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_10075_stored_10084, __G_T_10075_stored_10133, __G_T_10075_stored_10163, __frontier_10071_alt_10105, __frontier_10071_in_dense_10108, _G_T_10075, _G_stored_10080, _G_stored_10117, _G_stored_10147, _frontier_10071, _frontier_alt_10089, _frontier_to_sparse_10104, _frontier_use_dense_10094, G, frontier, level, level_idx, unvisited, ) = kernel_a4c050ee81b54471b8a62b1ae43b9458(__frontier_alt_10089_stored_10100, __frontier_alt_10089_stored_10101, __frontier_alt_10089_size_10102, __frontier_alt_10089_size_10103, __G_T_10075_stored_10084, __G_T_10075_stored_10133, __G_T_10075_stored_10163, __frontier_10071_alt_10105, __frontier_10071_in_dense_10108, _G_T_10075, _G_stored_10080, _G_stored_10117, _G_stored_10147, _frontier_10071, _frontier_alt_10089, G, frontier, level, level_idx, unvisited, _frontier_use_dense_10094, _frontier_to_sparse_10104)
                __frontier_alt_10089_size_10102 = glam_release!(__frontier_alt_10089_size_10102, glam_args)
                __frontier_alt_10089_size_10103 = glam_release!(__frontier_alt_10089_size_10103, glam_args)
                __frontier_alt_10089_stored_10100 = glam_release!(__frontier_alt_10089_stored_10100, glam_args)
                __frontier_alt_10089_stored_10101 = glam_release!(__frontier_alt_10089_stored_10101, glam_args)
                if _frontier_to_sparse_10104[]
                    _frontier_to_sparse_10104 = glam_release!(_frontier_to_sparse_10104, glam_args)
                    frontier = glam_release!(frontier, glam_args)
                    frontier = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_frontier_alt_10089, 0), finch_size(_frontier_alt_10089, 1), ))
                    (__G_T_10075_stored_10084, __G_T_10075_stored_10133, __G_T_10075_stored_10163, __frontier_10071_alt_10105, __frontier_10071_in_dense_10108, _G_T_10075, _G_stored_10080, _G_stored_10117, _G_stored_10147, _frontier_10071, _frontier_alt_10089, _frontier_use_dense_10094, G, frontier, level, level_idx, unvisited, ) = kernel_dabaecc834844635bc43876430d28fe7(_frontier_alt_10089, __G_T_10075_stored_10084, __G_T_10075_stored_10133, __G_T_10075_stored_10163, __frontier_10071_alt_10105, __frontier_10071_in_dense_10108, _G_T_10075, _G_stored_10080, _G_stored_10117, _G_stored_10147, _frontier_10071, _frontier_use_dense_10094, G, level, level_idx, unvisited, frontier, finch_size(_frontier_alt_10089, 0), finch_size(_frontier_alt_10089, 1))
                else
                    _frontier_to_sparse_10104 = glam_release!(_frontier_to_sparse_10104, glam_args)
                end
            else
                frontier = glam_release!(frontier, glam_args)
                frontier = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_frontier_10071, 0), finch_size(_frontier_10071, 1), ))
                (__G_T_10075_stored_10084, __G_T_10075_stored_10133, __G_T_10075_stored_10163, __frontier_10071_alt_10105, __frontier_10071_in_dense_10108, _G_T_10075, _G_stored_10080, _G_stored_10117, _G_stored_10147, _frontier_10071, _frontier_alt_10089, _frontier_use_dense_10094, G, frontier, level, level_idx, unvisited, ) = kernel_3a23f832ae114ea9b3346e267b780c73(_frontier_10071, __G_T_10075_stored_10084, __G_T_10075_stored_10133, __G_T_10075_stored_10163, __frontier_10071_alt_10105, __frontier_10071_in_dense_10108, _G_T_10075, _G_stored_10080, _G_stored_10117, _G_stored_10147, _frontier_alt_10089, _frontier_use_dense_10094, G, level, level_idx, unvisited, frontier, finch_size(_frontier_10071, 0), finch_size(_frontier_10071, 1))
            end
        end
        _frontier_in_dense_10092 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (__G_T_10075_stored_10084, __G_T_10075_stored_10133, __G_T_10075_stored_10163, __frontier_10071_alt_10105, __frontier_10071_in_dense_10108, _G_T_10075, _G_stored_10080, _G_stored_10117, _G_stored_10147, _frontier_10071, _frontier_alt_10089, _frontier_in_dense_10092, _frontier_use_dense_10094, G, frontier, level, level_idx, unvisited, ) = kernel_b2b41b53958c4e5e9cb6948582f55584(_frontier_use_dense_10094, level_idx, __G_T_10075_stored_10084, __G_T_10075_stored_10133, __G_T_10075_stored_10163, __frontier_10071_alt_10105, __frontier_10071_in_dense_10108, _G_T_10075, _G_stored_10080, _G_stored_10117, _G_stored_10147, _frontier_10071, _frontier_alt_10089, G, frontier, level, unvisited, _frontier_in_dense_10092)
        if _frontier_use_dense_10094[]
            _frontier_use_dense_10094 = glam_release!(_frontier_use_dense_10094, glam_args)
            nonempty = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            _nonempty_local_12534 = Finch.Scalar{false, Bool}(false)
            (__G_T_10075_stored_10084, __G_T_10075_stored_10133, __G_T_10075_stored_10163, __frontier_10071_alt_10105, __frontier_10071_in_dense_10108, _G_T_10075, _G_stored_10080, _G_stored_10117, _G_stored_10147, _frontier_10071, _frontier_alt_10089, _frontier_in_dense_10092, G, frontier, level, level_idx, nonempty, unvisited, ) = kernel_9f94f70fdfbf419f9c4716974313d122(_frontier_alt_10089, __G_T_10075_stored_10084, __G_T_10075_stored_10133, __G_T_10075_stored_10163, __frontier_10071_alt_10105, __frontier_10071_in_dense_10108, _G_T_10075, _G_stored_10080, _G_stored_10117, _G_stored_10147, _frontier_10071, _frontier_in_dense_10092, G, frontier, level, level_idx, unvisited, nonempty, _nonempty_local_12534, finch_size(_frontier_alt_10089, 0), finch_size(_frontier_alt_10089, 1))
            _nonempty_local_12534 = glam_release!(_nonempty_local_12534, glam_args)
        else
            _frontier_use_dense_10094 = glam_release!(_frontier_use_dense_10094, glam_args)
            nonempty = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            _nonempty_local_12591 = Finch.Scalar{false, Bool}(false)
            (__G_T_10075_stored_10084, __G_T_10075_stored_10133, __G_T_10075_stored_10163, __frontier_10071_alt_10105, __frontier_10071_in_dense_10108, _G_T_10075, _G_stored_10080, _G_stored_10117, _G_stored_10147, _frontier_10071, _frontier_alt_10089, _frontier_in_dense_10092, G, frontier, level, level_idx, nonempty, unvisited, ) = kernel_29e5e6d14e7d4b87aefa8cc6716c4f9c(frontier, __G_T_10075_stored_10084, __G_T_10075_stored_10133, __G_T_10075_stored_10163, __frontier_10071_alt_10105, __frontier_10071_in_dense_10108, _G_T_10075, _G_stored_10080, _G_stored_10117, _G_stored_10147, _frontier_10071, _frontier_alt_10089, _frontier_in_dense_10092, G, level, level_idx, unvisited, nonempty, _nonempty_local_12591, finch_size(frontier, 0), finch_size(frontier, 1))
            _nonempty_local_12591 = glam_release!(_nonempty_local_12591, glam_args)
        end
    end
    nonempty = glam_release!(nonempty, glam_args)
    ___frontier_10071_alt_10105_nnz_count_10109 = glam_release!(___frontier_10071_alt_10105_nnz_count_10109, glam_args)
    __G_T_10075_stored_10084 = glam_release!(__G_T_10075_stored_10084, glam_args)
    __G_T_10075_stored_10133 = glam_release!(__G_T_10075_stored_10133, glam_args)
    __G_T_10075_stored_10163 = glam_release!(__G_T_10075_stored_10163, glam_args)
    __frontier_10071_alt_10105 = glam_release!(__frontier_10071_alt_10105, glam_args)
    __frontier_alt_10089_nnz_count_10093 = glam_release!(__frontier_alt_10089_nnz_count_10093, glam_args)
    _G_T_10075 = glam_release!(_G_T_10075, glam_args)
    _G_stored_10080 = glam_release!(_G_stored_10080, glam_args)
    _G_stored_10117 = glam_release!(_G_stored_10117, glam_args)
    _G_stored_10147 = glam_release!(_G_stored_10147, glam_args)
    _frontier_10071 = glam_release!(_frontier_10071, glam_args)
    _frontier_alt_10089 = glam_release!(_frontier_alt_10089, glam_args)
    _unvisited_nnz_count_10081 = glam_release!(_unvisited_nnz_count_10081, glam_args)
    frontier = glam_release!(frontier, glam_args)
    level_idx = glam_release!(level_idx, glam_args)
    unvisited = glam_release!(unvisited, glam_args)
    if _frontier_in_dense_10092[]
        _frontier_in_dense_10092 = glam_release!(_frontier_in_dense_10092, glam_args)
    else
        _frontier_in_dense_10092 = glam_release!(_frontier_in_dense_10092, glam_args)
    end
    if __frontier_10071_in_dense_10108[]
        __frontier_10071_in_dense_10108 = glam_release!(__frontier_10071_in_dense_10108, glam_args)
    else
        __frontier_10071_in_dense_10108 = glam_release!(__frontier_10071_in_dense_10108, glam_args)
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
