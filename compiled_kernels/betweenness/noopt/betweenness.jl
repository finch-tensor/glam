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
# arguments: S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_nnz_count#20879 :: FiberTensorFType(ElementLevelFType(fv=0)), ##unvisited_nnz_count#20879_local#21080 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, #unvisited_nnz_count#20879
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
    Finch.@finch_kernel function kernel_03ea1893c062401689232391d2f61aaf(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v18,v19)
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
# arguments: #frontier#20848 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#20859 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_in_dense#20862 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #frontier#20848, #frontier_alt#20859, #frontier_in_dense#20862, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_5fcd1cbf2ad546d6bd7f0e4b7405ee28(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v13[] := false
        return v0,v1,v13,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12
    end
end)

# block kernel 2
# arguments: #frontier#20848 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#20859 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_in_dense#20862 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#20875 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_dense#20878 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #frontier#20848, #frontier_alt#20859, #frontier_in_dense#20862, #unvisited_alt#20875, #unvisited_in_dense#20878, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_0d1f6d2af15f4275896458feed0b1189(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v15[] := true
        return v0,v1,v2,v3,v15,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 3
# arguments: ##frontier#20848_alt#20923 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier#20848 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#20859 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_in_dense#20862 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#20875 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#20878 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#20848_in_dense#20926 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#20848_alt#20923, ##frontier#20848_in_dense#20926, #frontier#20848, #frontier_alt#20859, #frontier_in_dense#20862, #unvisited_alt#20875, #unvisited_in_dense#20878, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_3a4a7801f54647eca42fdbb6f2cafdfa(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v17[] := false
        return v0,v17,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16
    end
end)

# block kernel 4
# arguments: d :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#20848_alt#20923 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#20935 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20950 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20965 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20980 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#20848 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#20859 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_in_dense#20862 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#20875 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#20878 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##frontier#20848_alt#20923, #G_stored#20935, #G_stored#20950, #G_stored#20965, #G_stored#20980, #frontier#20848, #frontier_alt#20859, #frontier_in_dense#20862, #unvisited_alt#20875, #unvisited_in_dense#20878, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_3f2d6f910eb44325be11918ac93e17e3(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v0[] += 1
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v0,v15,v16,v17,v18,v19
    end
end)

# block kernel 5
# arguments: paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#20859 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), ##frontier#20848_alt#20923 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#20935 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20950 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20965 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20980 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#20848 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#20875 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#20878 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #init_arg#20855 :: FiberTensorFType(ElementLevelFType(fv=0)), ##init_arg#20855_local#21382 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##frontier#20848_alt#20923, #G_stored#20935, #G_stored#20950, #G_stored#20965, #G_stored#20980, #frontier#20848, #frontier_alt#20859, #unvisited_alt#20875, #unvisited_in_dense#20878, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_6d0b77769ac742d78647d8b025bb58d7(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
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
# arguments: #unvisited_stored#20883 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#20884 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#20881 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#20882 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#20848_alt#20923 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#20935 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20950 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20965 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20980 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#20848 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#20859 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#20875 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_est#20885 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_use_dense#20880 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#20848_alt#20923, #G_stored#20935, #G_stored#20950, #G_stored#20965, #G_stored#20980, #frontier#20848, #frontier_alt#20859, #unvisited_alt#20875, #unvisited_use_dense#20880, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_75c5e892c0f545e585e71692d00351e5(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
        v22[] := min((v0[] * v1[]),(v2[] * v3[]))
        v23[] := (v22[] > (0.04 * (v2[] * v3[])))
        return v4,v5,v6,v7,v8,v9,v10,v11,v23,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21
    end
end)

# block kernel 7
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#20859 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#20848_alt#20923 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#20935 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20950 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20965 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20980 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#20848 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#20875 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_nnz_count#20879 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_nnz_delta#21595 :: FiberTensorFType(ElementLevelFType(fv=0)), ##unvisited_nnz_delta#21595_local#21665 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##frontier#20848_alt#20923, #G_stored#20935, #G_stored#20950, #G_stored#20965, #G_stored#20980, #frontier#20848, #frontier_alt#20859, #unvisited_alt#20875, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, #unvisited_nnz_count#20879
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
    Finch.@finch_kernel function kernel_3ea715c57f7346e781b3c8d12f0f10a3(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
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
# arguments: #unvisited_stored#20886 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#20887 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#20888 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#20889 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#20848_alt#20923 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#20935 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20950 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20965 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20980 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#20848 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#20859 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#20875 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#20880 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_to_sparse#20890 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#20848_alt#20923, #G_stored#20935, #G_stored#20950, #G_stored#20965, #G_stored#20980, #frontier#20848, #frontier_alt#20859, #unvisited_alt#20875, #unvisited_to_sparse#20890, #unvisited_use_dense#20880, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_6213a180d8af4ac0bbc2780e48e622db(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
        v22[] := ((v0[] * v1[]) > (0.04 * (v2[] * v3[])))
        v23 .= false
        v23[] <<Finch.initwrite(false)>>= !(v22[])
        return v4,v5,v6,v7,v8,v9,v10,v11,v23,v22,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21
    end
end)

# block kernel 9
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#20848_alt#20923 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#20935 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20950 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20965 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20980 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#20848 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#20859 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#20880 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#20875 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#20848_alt#20923, #G_stored#20935, #G_stored#20950, #G_stored#20965, #G_stored#20980, #frontier#20848, #frontier_alt#20859, #unvisited_alt#20875, #unvisited_use_dense#20880, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_aba9839149e14575bcbbf0d1353cf4f1(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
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
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#20859 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#20848_alt#20923 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#20935 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20950 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20965 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20980 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#20848 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#20880 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#20875 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#20848_alt#20923, #G_stored#20935, #G_stored#20950, #G_stored#20965, #G_stored#20980, #frontier#20848, #frontier_alt#20859, #unvisited_alt#20875, #unvisited_use_dense#20880, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_e7c0bfbaaf14417da32767fb2a979991(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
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
# arguments: ##unvisited_alt#20875_stored#20893 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##unvisited_alt#20875_stored#20894 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#20891 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#20892 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#20848_alt#20923 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#20935 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20950 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20965 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20980 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#20848 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#20859 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#20875 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_est#20895 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_use_dense#20880 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#20848_alt#20923, #G_stored#20935, #G_stored#20950, #G_stored#20965, #G_stored#20980, #frontier#20848, #frontier_alt#20859, #unvisited_alt#20875, #unvisited_use_dense#20880, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_75c5e892c0f545e585e71692d00351e5

# block kernel 12
# arguments: #unvisited_alt#20875 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#20859 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#20848_alt#20923 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#20935 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20950 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20965 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20980 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#20848 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #unvisited_nnz_count#20879 :: FiberTensorFType(ElementLevelFType(fv=0)), ##unvisited_nnz_count#20879_local#22009 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##frontier#20848_alt#20923, #G_stored#20935, #G_stored#20950, #G_stored#20965, #G_stored#20980, #frontier#20848, #frontier_alt#20859, #unvisited_alt#20875, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, #unvisited_nnz_count#20879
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
    Finch.@finch_kernel function kernel_a83547bc00264d3d976e7f71dbd67cee(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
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
# arguments: #unvisited_stored#20896 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#20897 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#20898 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#20899 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#20848_alt#20923 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#20935 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20950 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20965 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20980 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#20848 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#20859 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#20875 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#20880 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_to_sparse#20900 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#20848_alt#20923, #G_stored#20935, #G_stored#20950, #G_stored#20965, #G_stored#20980, #frontier#20848, #frontier_alt#20859, #unvisited_alt#20875, #unvisited_to_sparse#20900, #unvisited_use_dense#20880, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_6213a180d8af4ac0bbc2780e48e622db

# block kernel 14
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#20848_alt#20923 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#20935 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20950 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20965 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20980 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#20848 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#20859 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#20880 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#20875 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#20848_alt#20923, #G_stored#20935, #G_stored#20950, #G_stored#20965, #G_stored#20980, #frontier#20848, #frontier_alt#20859, #unvisited_alt#20875, #unvisited_use_dense#20880, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_aba9839149e14575bcbbf0d1353cf4f1

# block kernel 15
# arguments: #unvisited_alt#20875 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#20859 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#20848_alt#20923 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#20935 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20950 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20965 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20980 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#20848 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#20880 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##frontier#20848_alt#20923, #G_stored#20935, #G_stored#20950, #G_stored#20965, #G_stored#20980, #frontier#20848, #frontier_alt#20859, #unvisited_alt#20875, #unvisited_use_dense#20880, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_7930ec0843824f74b69b3e13a4a2ed6f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        for v44 = 1:v19
            for v45 = 1:v20
                v0[v45,v44] &= isequal(v1[v45,v44],0.0)
            end
        end
        return v2,v3,v4,v5,v6,v7,v1,v0,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18
    end
end)

# block kernel 16
# arguments: #unvisited_use_dense#20880 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#20848_alt#20923 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#20935 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20950 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20965 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20980 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#20848 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#20859 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#20875 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_dense#20878 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#20848_alt#20923, #G_stored#20935, #G_stored#20950, #G_stored#20965, #G_stored#20980, #frontier#20848, #frontier_alt#20859, #unvisited_alt#20875, #unvisited_in_dense#20878, #unvisited_use_dense#20880, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_21d8c44e4ebc4d4fbf8b3010e61661c3(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v19 .= false
        v19[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v5,v6,v7,v8,v19,v0,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18
    end
end)

# block kernel 17
# arguments: ##frontier_alt#20859_size#20931 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_stored#20932 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#20859_size#20933 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_size#20934 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#20935 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#20936 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#20848_alt#20923_size#20929 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#20848_alt#20923_size#20930 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#20848_alt#20923 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#20950 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20965 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20980 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#20848 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#20859 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#20875 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#20878 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#20848_est#20937 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#20848_use_dense#20928 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#20848_alt#20923, ##frontier#20848_use_dense#20928, #G_stored#20935, #G_stored#20950, #G_stored#20965, #G_stored#20980, #frontier#20848, #frontier_alt#20859, #unvisited_alt#20875, #unvisited_in_dense#20878, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_ff729d5cbe9e4b7a9fa3061d3eb41c38(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27)
        v26[] := min(((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)) * max(min(v4[],v5[]),1)),(v6[] * v7[]))
        v27[] := (v26[] > (0.04 * (v6[] * v7[])))
        return v8,v27,v4,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25
    end
end)

# block kernel 18
# arguments: #frontier_alt#20859 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_stored#20935 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20950 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20965 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20980 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#20848 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#20875 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#20878 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#20848_alt#20923 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ###frontier#20848_alt#20923_nnz_count#20927 :: FiberTensorFType(ElementLevelFType(fv=0)), ####frontier#20848_alt#20923_nnz_count#20927_local#22366 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##frontier#20848_alt#20923, #G_stored#20935, #G_stored#20950, #G_stored#20965, #G_stored#20980, #frontier#20848, #frontier_alt#20859, #unvisited_alt#20875, #unvisited_in_dense#20878, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ###frontier#20848_alt#20923_nnz_count#20927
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
    Finch.@finch_kernel function kernel_b00c914e10004c788d15449246be14bd(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v24)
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
# arguments: ###frontier#20848_alt#20923_stored#20938 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#20848_alt#20923_stored#20939 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#20848_alt#20923_size#20940 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#20848_alt#20923_size#20941 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#20848_alt#20923 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#20935 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20950 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20965 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20980 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#20848 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#20859 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#20875 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#20878 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#20848_use_dense#20928 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#20848_to_sparse#20942 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#20848_alt#20923, ##frontier#20848_to_sparse#20942, ##frontier#20848_use_dense#20928, #G_stored#20935, #G_stored#20950, #G_stored#20965, #G_stored#20980, #frontier#20848, #frontier_alt#20859, #unvisited_alt#20875, #unvisited_in_dense#20878, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_87ca1e6719ee4f53a93e82ea65638cb4(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
        v23[] := ((v0[] * v1[]) > (0.04 * (v2[] * v3[])))
        v24 .= false
        v24[] <<Finch.initwrite(false)>>= !(v23[])
        return v4,v24,v23,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22
    end
end)

# block kernel 20
# arguments: ##frontier#20848_alt#20923 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#20848_use_dense#20928 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#20935 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20950 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20965 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20980 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#20859 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#20875 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#20878 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#20848 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##frontier#20848_alt#20923, ##frontier#20848_use_dense#20928, #G_stored#20935, #G_stored#20950, #G_stored#20965, #G_stored#20980, #frontier#20848, #frontier_alt#20859, #unvisited_alt#20875, #unvisited_in_dense#20878, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_64a4c91c32ca40d1b574eca15cd9d4ca(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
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
# arguments: #frontier_alt#20859 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#20848_alt#20923 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#20848_use_dense#20928 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#20935 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20950 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20965 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20980 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_alt#20875 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#20878 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#20848 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##frontier#20848_alt#20923, ##frontier#20848_use_dense#20928, #G_stored#20935, #G_stored#20950, #G_stored#20965, #G_stored#20980, #frontier#20848, #frontier_alt#20859, #unvisited_alt#20875, #unvisited_in_dense#20878, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_bc95ea8858644436a52b9fdf8e6a8543(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v23)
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
# arguments: ##frontier#20848_use_dense#20928 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#20848_alt#20923 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#20935 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20950 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20965 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20980 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#20848 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#20859 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#20875 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#20878 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#20848_in_dense#20926 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#20848_alt#20923, ##frontier#20848_in_dense#20926, #G_stored#20935, #G_stored#20950, #G_stored#20965, #G_stored#20980, #frontier#20848, #frontier_alt#20859, #unvisited_alt#20875, #unvisited_in_dense#20878, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_d78e8b07d5f44ae1b1e5bccd4e0306dc(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v20 .= false
        v20[] <<Finch.initwrite(false)>>= v0[]
        return v1,v20,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19
    end
end)

# block kernel 23
# arguments: ##frontier_alt#20859_size#20946 :: FiberTensorFType(ElementLevelFType(fv=0)), ##unvisited_alt#20875_size#20947 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier_alt#20859_size#20948 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_size#20949 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#20950 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##unvisited_alt#20875_stored#20951 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#20848_alt#20923_size#20944 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#20848_alt#20923_size#20945 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#20848_alt#20923 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#20935 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20965 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20980 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#20848 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#20859 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#20875 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#20878 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#20848_est#20952 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#20848_use_dense#20943 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#20848_alt#20923, ##frontier#20848_use_dense#20943, #G_stored#20935, #G_stored#20950, #G_stored#20965, #G_stored#20980, #frontier#20848, #frontier_alt#20859, #unvisited_alt#20875, #unvisited_in_dense#20878, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_dfe94cf594f94a03a9394ae6afd6889e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27)
        v26[] := min(((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)) * max(min(v4[],v5[]),1)),(v6[] * v7[]))
        v27[] := (v26[] > (0.04 * (v6[] * v7[])))
        return v8,v27,v9,v4,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25
    end
end)

# block kernel 24
# arguments: #frontier_alt#20859 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#20875 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #G_stored#20935 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20950 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20965 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20980 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#20848 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_dense#20878 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#20848_alt#20923 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ###frontier#20848_alt#20923_nnz_count#20927 :: FiberTensorFType(ElementLevelFType(fv=0)), ####frontier#20848_alt#20923_nnz_count#20927_local#22797 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##frontier#20848_alt#20923, #G_stored#20935, #G_stored#20950, #G_stored#20965, #G_stored#20980, #frontier#20848, #frontier_alt#20859, #unvisited_alt#20875, #unvisited_in_dense#20878, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ###frontier#20848_alt#20923_nnz_count#20927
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
    Finch.@finch_kernel function kernel_adc8148555ad466aaeb7e518585b3492(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v24)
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
# arguments: ###frontier#20848_alt#20923_stored#20953 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#20848_alt#20923_stored#20954 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#20848_alt#20923_size#20955 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#20848_alt#20923_size#20956 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#20848_alt#20923 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#20935 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20950 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20965 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20980 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#20848 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#20859 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#20875 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#20878 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#20848_use_dense#20943 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#20848_to_sparse#20957 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#20848_alt#20923, ##frontier#20848_to_sparse#20957, ##frontier#20848_use_dense#20943, #G_stored#20935, #G_stored#20950, #G_stored#20965, #G_stored#20980, #frontier#20848, #frontier_alt#20859, #unvisited_alt#20875, #unvisited_in_dense#20878, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_87ca1e6719ee4f53a93e82ea65638cb4

# block kernel 26
# arguments: ##frontier#20848_alt#20923 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#20848_use_dense#20943 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#20935 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20950 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20965 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20980 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#20859 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#20875 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#20878 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#20848 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##frontier#20848_alt#20923, ##frontier#20848_use_dense#20943, #G_stored#20935, #G_stored#20950, #G_stored#20965, #G_stored#20980, #frontier#20848, #frontier_alt#20859, #unvisited_alt#20875, #unvisited_in_dense#20878, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_64a4c91c32ca40d1b574eca15cd9d4ca

# block kernel 27
# arguments: #frontier_alt#20859 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#20875 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#20848_alt#20923 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#20848_use_dense#20943 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#20935 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20950 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20965 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20980 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_in_dense#20878 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#20848 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##frontier#20848_alt#20923, ##frontier#20848_use_dense#20943, #G_stored#20935, #G_stored#20950, #G_stored#20965, #G_stored#20980, #frontier#20848, #frontier_alt#20859, #unvisited_alt#20875, #unvisited_in_dense#20878, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_6f0f29743346498b911623811466fb87(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v23)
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
# arguments: ##frontier#20848_use_dense#20943 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#20848_alt#20923 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#20935 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20950 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20965 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20980 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#20848 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#20859 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#20875 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#20878 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#20848_in_dense#20926 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#20848_alt#20923, ##frontier#20848_in_dense#20926, #G_stored#20935, #G_stored#20950, #G_stored#20965, #G_stored#20980, #frontier#20848, #frontier_alt#20859, #unvisited_alt#20875, #unvisited_in_dense#20878, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_d78e8b07d5f44ae1b1e5bccd4e0306dc

# block kernel 29
# arguments: paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), ##frontier#20848_alt#20923 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#20935 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20950 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20965 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20980 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#20848 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#20859 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#20875 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#20878 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #init_arg#20855 :: FiberTensorFType(ElementLevelFType(fv=0)), ##init_arg#20855_local#21454 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##frontier#20848_alt#20923, #G_stored#20935, #G_stored#20950, #G_stored#20965, #G_stored#20980, #frontier#20848, #frontier_alt#20859, #unvisited_alt#20875, #unvisited_in_dense#20878, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_bb7a9732316f4fe08d13dc0dc4c6984c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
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
# arguments: #unvisited_stored#20904 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#20905 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#20902 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#20903 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#20848_alt#20923 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#20935 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20950 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20965 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20980 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#20848 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#20859 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#20875 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_est#20906 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_use_dense#20901 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#20848_alt#20923, #G_stored#20935, #G_stored#20950, #G_stored#20965, #G_stored#20980, #frontier#20848, #frontier_alt#20859, #unvisited_alt#20875, #unvisited_use_dense#20901, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_75c5e892c0f545e585e71692d00351e5

# block kernel 31
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#20848_alt#20923 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#20935 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20950 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20965 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20980 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#20848 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#20859 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#20875 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_nnz_count#20879 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_nnz_delta#23215 :: FiberTensorFType(ElementLevelFType(fv=0)), ##unvisited_nnz_delta#23215_local#23285 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##frontier#20848_alt#20923, #G_stored#20935, #G_stored#20950, #G_stored#20965, #G_stored#20980, #frontier#20848, #frontier_alt#20859, #unvisited_alt#20875, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, #unvisited_nnz_count#20879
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
    Finch.@finch_kernel function kernel_2f3e82f886d9441f99448b9e22a94baf(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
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
# arguments: #unvisited_stored#20907 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#20908 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#20909 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#20910 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#20848_alt#20923 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#20935 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20950 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20965 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20980 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#20848 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#20859 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#20875 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#20901 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_to_sparse#20911 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#20848_alt#20923, #G_stored#20935, #G_stored#20950, #G_stored#20965, #G_stored#20980, #frontier#20848, #frontier_alt#20859, #unvisited_alt#20875, #unvisited_to_sparse#20911, #unvisited_use_dense#20901, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_6213a180d8af4ac0bbc2780e48e622db

# block kernel 33
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#20848_alt#20923 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#20935 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20950 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20965 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20980 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#20848 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#20859 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#20901 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#20875 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#20848_alt#20923, #G_stored#20935, #G_stored#20950, #G_stored#20965, #G_stored#20980, #frontier#20848, #frontier_alt#20859, #unvisited_alt#20875, #unvisited_use_dense#20901, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_aba9839149e14575bcbbf0d1353cf4f1

# block kernel 34
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#20848_alt#20923 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#20935 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20950 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20965 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20980 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#20848 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#20859 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#20901 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#20875 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#20848_alt#20923, #G_stored#20935, #G_stored#20950, #G_stored#20965, #G_stored#20980, #frontier#20848, #frontier_alt#20859, #unvisited_alt#20875, #unvisited_use_dense#20901, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_171e907ad84c47c38dfc54ce0e1da3ef(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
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
# arguments: ##unvisited_alt#20875_stored#20914 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##unvisited_alt#20875_stored#20915 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#20912 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#20913 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#20848_alt#20923 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#20935 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20950 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20965 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20980 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#20848 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#20859 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#20875 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_est#20916 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_use_dense#20901 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#20848_alt#20923, #G_stored#20935, #G_stored#20950, #G_stored#20965, #G_stored#20980, #frontier#20848, #frontier_alt#20859, #unvisited_alt#20875, #unvisited_use_dense#20901, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_75c5e892c0f545e585e71692d00351e5

# block kernel 36
# arguments: #unvisited_alt#20875 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#20848_alt#20923 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#20935 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20950 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20965 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20980 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#20848 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#20859 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #unvisited_nnz_count#20879 :: FiberTensorFType(ElementLevelFType(fv=0)), ##unvisited_nnz_count#20879_local#23629 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##frontier#20848_alt#20923, #G_stored#20935, #G_stored#20950, #G_stored#20965, #G_stored#20980, #frontier#20848, #frontier_alt#20859, #unvisited_alt#20875, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, #unvisited_nnz_count#20879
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
    Finch.@finch_kernel function kernel_23479fa7d36743d9acf725fc5a791271(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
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
# arguments: #unvisited_stored#20917 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#20918 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#20919 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#20920 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#20848_alt#20923 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#20935 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20950 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20965 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20980 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#20848 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#20859 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#20875 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#20901 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_to_sparse#20921 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#20848_alt#20923, #G_stored#20935, #G_stored#20950, #G_stored#20965, #G_stored#20980, #frontier#20848, #frontier_alt#20859, #unvisited_alt#20875, #unvisited_to_sparse#20921, #unvisited_use_dense#20901, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_6213a180d8af4ac0bbc2780e48e622db

# block kernel 38
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#20848_alt#20923 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#20935 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20950 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20965 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20980 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#20848 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#20859 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#20901 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#20875 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#20848_alt#20923, #G_stored#20935, #G_stored#20950, #G_stored#20965, #G_stored#20980, #frontier#20848, #frontier_alt#20859, #unvisited_alt#20875, #unvisited_use_dense#20901, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_aba9839149e14575bcbbf0d1353cf4f1

# block kernel 39
# arguments: #unvisited_alt#20875 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#20848_alt#20923 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#20935 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20950 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20965 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20980 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#20848 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#20859 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#20901 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##frontier#20848_alt#20923, #G_stored#20935, #G_stored#20950, #G_stored#20965, #G_stored#20980, #frontier#20848, #frontier_alt#20859, #unvisited_alt#20875, #unvisited_use_dense#20901, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_797c199b3b6549468921f20be7f24909(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        for v44 = 1:v19
            for v45 = 1:v20
                v0[v45,v44] &= isequal(v1[v45,v44],0.0)
            end
        end
        return v2,v3,v4,v5,v6,v7,v8,v0,v9,v10,v11,v12,v13,v14,v1,v15,v16,v17,v18
    end
end)

# block kernel 40
# arguments: #unvisited_use_dense#20901 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#20848_alt#20923 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#20935 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20950 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20965 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20980 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#20848 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#20859 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#20875 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_dense#20878 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#20848_alt#20923, #G_stored#20935, #G_stored#20950, #G_stored#20965, #G_stored#20980, #frontier#20848, #frontier_alt#20859, #unvisited_alt#20875, #unvisited_in_dense#20878, #unvisited_use_dense#20901, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_21d8c44e4ebc4d4fbf8b3010e61661c3

# block kernel 41
# arguments: #frontier_stored#20961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#20962 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_stored#20963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_size#20964 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#20965 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#20966 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#20848_alt#20923_size#20959 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#20848_alt#20923_size#20960 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#20848_alt#20923 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#20935 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20950 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20980 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#20848 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#20859 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#20875 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#20878 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#20848_est#20967 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#20848_use_dense#20958 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#20848_alt#20923, ##frontier#20848_use_dense#20958, #G_stored#20935, #G_stored#20950, #G_stored#20965, #G_stored#20980, #frontier#20848, #frontier_alt#20859, #unvisited_alt#20875, #unvisited_in_dense#20878, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_7e69a371d1484d95bd411d522732534f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27)
        v26[] := min(((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)) * max(min(v4[],v5[]),1)),(v6[] * v7[]))
        v27[] := (v26[] > (0.04 * (v6[] * v7[])))
        return v8,v27,v9,v10,v4,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25
    end
end)

# block kernel 42
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_stored#20935 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20950 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20965 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20980 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#20848 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#20859 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#20875 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#20878 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#20848_alt#20923 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ###frontier#20848_alt#20923_nnz_count#20927 :: FiberTensorFType(ElementLevelFType(fv=0)), ####frontier#20848_alt#20923_nnz_count#20927_local#23986 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##frontier#20848_alt#20923, #G_stored#20935, #G_stored#20950, #G_stored#20965, #G_stored#20980, #frontier#20848, #frontier_alt#20859, #unvisited_alt#20875, #unvisited_in_dense#20878, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ###frontier#20848_alt#20923_nnz_count#20927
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
    Finch.@finch_kernel function kernel_ddc302c927c4412885707bf3da41a7d4(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v24)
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
# arguments: ###frontier#20848_alt#20923_stored#20968 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#20848_alt#20923_stored#20969 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#20848_alt#20923_size#20970 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#20848_alt#20923_size#20971 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#20848_alt#20923 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#20935 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20950 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20965 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20980 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#20848 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#20859 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#20875 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#20878 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#20848_use_dense#20958 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#20848_to_sparse#20972 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#20848_alt#20923, ##frontier#20848_to_sparse#20972, ##frontier#20848_use_dense#20958, #G_stored#20935, #G_stored#20950, #G_stored#20965, #G_stored#20980, #frontier#20848, #frontier_alt#20859, #unvisited_alt#20875, #unvisited_in_dense#20878, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_87ca1e6719ee4f53a93e82ea65638cb4

# block kernel 44
# arguments: ##frontier#20848_alt#20923 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#20848_use_dense#20958 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#20935 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20950 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20965 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20980 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#20859 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#20875 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#20878 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#20848 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##frontier#20848_alt#20923, ##frontier#20848_use_dense#20958, #G_stored#20935, #G_stored#20950, #G_stored#20965, #G_stored#20980, #frontier#20848, #frontier_alt#20859, #unvisited_alt#20875, #unvisited_in_dense#20878, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_64a4c91c32ca40d1b574eca15cd9d4ca

# block kernel 45
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#20848_alt#20923 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#20848_use_dense#20958 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#20935 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20950 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20965 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20980 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#20859 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#20875 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#20878 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#20848 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##frontier#20848_alt#20923, ##frontier#20848_use_dense#20958, #G_stored#20935, #G_stored#20950, #G_stored#20965, #G_stored#20980, #frontier#20848, #frontier_alt#20859, #unvisited_alt#20875, #unvisited_in_dense#20878, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_c221ead4a41241fbba5be5f28dd4c901(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v23)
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
# arguments: ##frontier#20848_use_dense#20958 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#20848_alt#20923 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#20935 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20950 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20965 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20980 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#20848 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#20859 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#20875 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#20878 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#20848_in_dense#20926 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#20848_alt#20923, ##frontier#20848_in_dense#20926, #G_stored#20935, #G_stored#20950, #G_stored#20965, #G_stored#20980, #frontier#20848, #frontier_alt#20859, #unvisited_alt#20875, #unvisited_in_dense#20878, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_d78e8b07d5f44ae1b1e5bccd4e0306dc

# block kernel 47
# arguments: #frontier_stored#20976 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##unvisited_alt#20875_size#20977 :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_stored#20978 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_size#20979 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#20980 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##unvisited_alt#20875_stored#20981 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#20848_alt#20923_size#20974 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#20848_alt#20923_size#20975 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#20848_alt#20923 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#20935 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20950 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20965 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#20848 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#20859 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#20875 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#20878 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#20848_est#20982 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#20848_use_dense#20973 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#20848_alt#20923, ##frontier#20848_use_dense#20973, #G_stored#20935, #G_stored#20950, #G_stored#20965, #G_stored#20980, #frontier#20848, #frontier_alt#20859, #unvisited_alt#20875, #unvisited_in_dense#20878, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_5b9c8caa9cf0462eb4a8c63acd8349d1(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27)
        v26[] := min(((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)) * max(min(v4[],v5[]),1)),(v6[] * v7[]))
        v27[] := (v26[] > (0.04 * (v6[] * v7[])))
        return v8,v27,v9,v10,v11,v4,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25
    end
end)

# block kernel 48
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#20875 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #G_stored#20935 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20950 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20965 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20980 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#20848 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#20859 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_dense#20878 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#20848_alt#20923 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ###frontier#20848_alt#20923_nnz_count#20927 :: FiberTensorFType(ElementLevelFType(fv=0)), ####frontier#20848_alt#20923_nnz_count#20927_local#24417 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##frontier#20848_alt#20923, #G_stored#20935, #G_stored#20950, #G_stored#20965, #G_stored#20980, #frontier#20848, #frontier_alt#20859, #unvisited_alt#20875, #unvisited_in_dense#20878, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ###frontier#20848_alt#20923_nnz_count#20927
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
    Finch.@finch_kernel function kernel_de6a7178a16b4c1c89d0b2a420480a1f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v24)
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
# arguments: ###frontier#20848_alt#20923_stored#20983 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#20848_alt#20923_stored#20984 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#20848_alt#20923_size#20985 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#20848_alt#20923_size#20986 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#20848_alt#20923 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#20935 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20950 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20965 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20980 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#20848 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#20859 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#20875 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#20878 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#20848_use_dense#20973 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#20848_to_sparse#20987 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#20848_alt#20923, ##frontier#20848_to_sparse#20987, ##frontier#20848_use_dense#20973, #G_stored#20935, #G_stored#20950, #G_stored#20965, #G_stored#20980, #frontier#20848, #frontier_alt#20859, #unvisited_alt#20875, #unvisited_in_dense#20878, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_87ca1e6719ee4f53a93e82ea65638cb4

# block kernel 50
# arguments: ##frontier#20848_alt#20923 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#20848_use_dense#20973 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#20935 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20950 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20965 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20980 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#20859 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#20875 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#20878 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#20848 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##frontier#20848_alt#20923, ##frontier#20848_use_dense#20973, #G_stored#20935, #G_stored#20950, #G_stored#20965, #G_stored#20980, #frontier#20848, #frontier_alt#20859, #unvisited_alt#20875, #unvisited_in_dense#20878, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_64a4c91c32ca40d1b574eca15cd9d4ca

# block kernel 51
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#20875 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#20848_alt#20923 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#20848_use_dense#20973 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#20935 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20950 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20965 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20980 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#20859 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_dense#20878 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#20848 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##frontier#20848_alt#20923, ##frontier#20848_use_dense#20973, #G_stored#20935, #G_stored#20950, #G_stored#20965, #G_stored#20980, #frontier#20848, #frontier_alt#20859, #unvisited_alt#20875, #unvisited_in_dense#20878, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_c42428a79fec490f8afdc590089710d8(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v23)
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
# arguments: ##frontier#20848_use_dense#20973 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#20848_alt#20923 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#20935 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20950 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20965 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20980 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#20848 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#20859 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#20875 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#20878 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#20848_in_dense#20926 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#20848_alt#20923, ##frontier#20848_in_dense#20926, #G_stored#20935, #G_stored#20950, #G_stored#20965, #G_stored#20980, #frontier#20848, #frontier_alt#20859, #unvisited_alt#20875, #unvisited_in_dense#20878, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_d78e8b07d5f44ae1b1e5bccd4e0306dc

# block kernel 53
# arguments: ##frontier#20848_stored#20867 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#20848_stored#20868 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#20859_size#20865 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier_alt#20859_size#20866 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#20848_alt#20923 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#20848_in_dense#20926 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#20935 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20950 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20965 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20980 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#20848 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#20859 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#20875 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#20878 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_est#20869 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_use_dense#20864 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#20848_alt#20923, ##frontier#20848_in_dense#20926, #G_stored#20935, #G_stored#20950, #G_stored#20965, #G_stored#20980, #frontier#20848, #frontier_alt#20859, #frontier_use_dense#20864, #unvisited_alt#20875, #unvisited_in_dense#20878, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_4dc385e15e8e4a37add151db34c4d33f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25)
        v24[] := min((max(v0[],1) * max(v1[],1)),(v2[] * v3[]))
        v25[] := (v24[] > (0.04 * (v2[] * v3[])))
        return v4,v5,v6,v7,v8,v9,v10,v11,v25,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23
    end
end)

# block kernel 54
# arguments: ##frontier#20848_alt#20923 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#20848_in_dense#20926 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#20935 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20950 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20965 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20980 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#20848 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#20875 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#20878 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#20859 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier_alt#20859_nnz_count#20863 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier_alt#20859_nnz_count#20863_local#24912 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##frontier#20848_alt#20923, ##frontier#20848_in_dense#20926, #G_stored#20935, #G_stored#20950, #G_stored#20965, #G_stored#20980, #frontier#20848, #frontier_alt#20859, #unvisited_alt#20875, #unvisited_in_dense#20878, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ##frontier_alt#20859_nnz_count#20863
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
    Finch.@finch_kernel function kernel_6ce810acd7444a33a7dfcf50ec01b81d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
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
# arguments: ##frontier_alt#20859_stored#20870 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#20859_stored#20871 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#20859_size#20872 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier_alt#20859_size#20873 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#20848_alt#20923 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#20848_in_dense#20926 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#20935 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20950 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20965 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20980 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#20848 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#20859 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#20875 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#20878 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_use_dense#20864 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_to_sparse#20874 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#20848_alt#20923, ##frontier#20848_in_dense#20926, #G_stored#20935, #G_stored#20950, #G_stored#20965, #G_stored#20980, #frontier#20848, #frontier_alt#20859, #frontier_to_sparse#20874, #frontier_use_dense#20864, #unvisited_alt#20875, #unvisited_in_dense#20878, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_f48addac576b43929bb19d1ca6cc73cb(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25)
        v24[] := ((v0[] * v1[]) > (0.04 * (v2[] * v3[])))
        v25 .= false
        v25[] <<Finch.initwrite(false)>>= !(v24[])
        return v4,v5,v6,v7,v8,v9,v10,v11,v25,v24,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23
    end
end)

# block kernel 56
# arguments: ##frontier#20848_alt#20923 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#20848_in_dense#20926 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#20935 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20950 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20965 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20980 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#20848 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#20859 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_use_dense#20864 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#20875 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#20878 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##frontier#20848_alt#20923, ##frontier#20848_in_dense#20926, #G_stored#20935, #G_stored#20950, #G_stored#20965, #G_stored#20980, #frontier#20848, #frontier_alt#20859, #frontier_use_dense#20864, #unvisited_alt#20875, #unvisited_in_dense#20878, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_be631679d7fe4c7ebab3ab34bcda9ca7(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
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
# arguments: ##frontier#20848_alt#20923 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#20848_in_dense#20926 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#20935 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20950 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20965 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20980 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#20848 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#20859 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_use_dense#20864 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#20875 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#20878 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##frontier#20848_alt#20923, ##frontier#20848_in_dense#20926, #G_stored#20935, #G_stored#20950, #G_stored#20965, #G_stored#20980, #frontier#20848, #frontier_alt#20859, #frontier_use_dense#20864, #unvisited_alt#20875, #unvisited_in_dense#20878, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_be631679d7fe4c7ebab3ab34bcda9ca7

# block kernel 58
# arguments: ##frontier#20848_stored#20867 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#20848_stored#20868 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#20859_size#20865 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier_alt#20859_size#20866 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#20848_alt#20923 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#20848_in_dense#20926 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#20935 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20950 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20965 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20980 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#20848 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#20859 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#20875 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#20878 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_est#20869 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_use_dense#20864 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#20848_alt#20923, ##frontier#20848_in_dense#20926, #G_stored#20935, #G_stored#20950, #G_stored#20965, #G_stored#20980, #frontier#20848, #frontier_alt#20859, #frontier_use_dense#20864, #unvisited_alt#20875, #unvisited_in_dense#20878, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_4dc385e15e8e4a37add151db34c4d33f

# block kernel 59
# arguments: #frontier#20848 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#20848_alt#20923 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#20848_in_dense#20926 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#20935 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20950 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20965 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20980 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_alt#20875 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#20878 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#20859 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier_alt#20859_nnz_count#20863 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier_alt#20859_nnz_count#20863_local#25276 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##frontier#20848_alt#20923, ##frontier#20848_in_dense#20926, #G_stored#20935, #G_stored#20950, #G_stored#20965, #G_stored#20980, #frontier#20848, #frontier_alt#20859, #unvisited_alt#20875, #unvisited_in_dense#20878, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ##frontier_alt#20859_nnz_count#20863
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
    Finch.@finch_kernel function kernel_bc8f656d07a048cba69fb8b77554de34(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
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
# arguments: ##frontier_alt#20859_stored#20870 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#20859_stored#20871 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#20859_size#20872 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier_alt#20859_size#20873 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#20848_alt#20923 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#20848_in_dense#20926 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#20935 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20950 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20965 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20980 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#20848 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#20859 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#20875 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#20878 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_use_dense#20864 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_to_sparse#20874 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#20848_alt#20923, ##frontier#20848_in_dense#20926, #G_stored#20935, #G_stored#20950, #G_stored#20965, #G_stored#20980, #frontier#20848, #frontier_alt#20859, #frontier_to_sparse#20874, #frontier_use_dense#20864, #unvisited_alt#20875, #unvisited_in_dense#20878, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_f48addac576b43929bb19d1ca6cc73cb

# block kernel 61
# arguments: #frontier_alt#20859 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#20848_alt#20923 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#20848_in_dense#20926 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#20935 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20950 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20965 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20980 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#20848 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_use_dense#20864 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#20875 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#20878 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##frontier#20848_alt#20923, ##frontier#20848_in_dense#20926, #G_stored#20935, #G_stored#20950, #G_stored#20965, #G_stored#20980, #frontier#20848, #frontier_alt#20859, #frontier_use_dense#20864, #unvisited_alt#20875, #unvisited_in_dense#20878, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_7553bff97180485eb8d578176ee0f181(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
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
# arguments: #frontier#20848 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#20848_alt#20923 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#20848_in_dense#20926 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#20935 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20950 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20965 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20980 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#20859 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_use_dense#20864 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#20875 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#20878 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##frontier#20848_alt#20923, ##frontier#20848_in_dense#20926, #G_stored#20935, #G_stored#20950, #G_stored#20965, #G_stored#20980, #frontier#20848, #frontier_alt#20859, #frontier_use_dense#20864, #unvisited_alt#20875, #unvisited_in_dense#20878, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_a6de1fad3ebf4a33b18f0b6d21d9959f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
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
# arguments: #frontier_use_dense#20864 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#20848_alt#20923 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#20848_in_dense#20926 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#20935 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20950 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20965 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20980 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#20848 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#20859 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#20875 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#20878 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_in_dense#20862 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#20848_alt#20923, ##frontier#20848_in_dense#20926, #G_stored#20935, #G_stored#20950, #G_stored#20965, #G_stored#20980, #frontier#20848, #frontier_alt#20859, #frontier_in_dense#20862, #frontier_use_dense#20864, #unvisited_alt#20875, #unvisited_in_dense#20878, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_f0c34eb9422141cba8a956d611b9fac2(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        v21 .= false
        v21[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v5,v6,v7,v8,v21,v0,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20
    end
end)

# block kernel 64
# arguments: #frontier_alt#20859 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#20848_alt#20923 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#20848_in_dense#20926 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#20935 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20950 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20965 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20980 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#20848 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_in_dense#20862 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#20875 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#20878 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), #nonempty_local#25565 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool)
# produces: ##frontier#20848_alt#20923, ##frontier#20848_in_dense#20926, #G_stored#20935, #G_stored#20950, #G_stored#20965, #G_stored#20980, #frontier#20848, #frontier_alt#20859, #frontier_in_dense#20862, #unvisited_alt#20875, #unvisited_in_dense#20878, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_f622ab1551ee45c2b1d5470d07b37a4a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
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
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#20848_alt#20923 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#20848_in_dense#20926 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#20935 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20950 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20965 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20980 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#20848 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#20859 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_in_dense#20862 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#20875 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#20878 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), #nonempty_local#25639 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool)
# produces: ##frontier#20848_alt#20923, ##frontier#20848_in_dense#20926, #G_stored#20935, #G_stored#20950, #G_stored#20965, #G_stored#20980, #frontier#20848, #frontier_alt#20859, #frontier_in_dense#20862, #unvisited_alt#20875, #unvisited_in_dense#20878, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_24b991c1e88a4fc197f7011536fefd6d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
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
# arguments: #unvisited_in_dense#20878 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#20848_in_dense#20926 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_alt#20922 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#20848_in_dense#20926, #unvisited_in_alt#20922, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_944b13be76a54b40ac760dfbfe11cae9(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v10 .= false
        v10[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v10,v2,v3,v4,v5,v6,v7,v8,v9
    end
end)

# block kernel 67
# arguments: bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #condition#20856 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #condition#20856, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_336e5efb0acc4629b49d203ae4421c1b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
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
# arguments: #W_alt#20988 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #condition#20856 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#20991 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #W_alt#20988, #W_in_dense#20991, #condition#20856, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_3a7a2d7b72034341bc0bff95490ad540(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v10[] := false
        return v0,v10,v1,v2,v3,v4,v5,v6,v7,v8,v9
    end
end)

# block kernel 69
# arguments: #W_alt#20988 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#20991 :: FiberTensorFType(ElementLevelFType(fv=False)), #condition#20856 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#21004 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_in_dense#21007 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #W_alt#20988, #W_in_dense#20991, #condition#20856, #upd_alt#21004, #upd_in_dense#21007, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_659617851b1f417ba136ad1d437b52a5(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12[] := false
        return v0,v1,v2,v3,v12,v4,v5,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 70
# arguments: d :: FiberTensorFType(ElementLevelFType(fv=0)), #H_slice#20842 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), #H_size#20843 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#20844 :: FiberTensorFType(ElementLevelFType(fv=0)), #W_alt#20988 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_alt#21004 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #init_arg#20857 :: FiberTensorFType(ElementLevelFType(fv=0)), ##init_arg#20857_local#25839 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: #H_size#20843, #H_size#20844, #H_slice#20842, #W_alt#20988, #upd_alt#21004, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_804bd661d8804680890cde826ce62f21(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v18,v19)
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
# arguments: ##H_slice#20842_stored#20996 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##H_slice#20842_stored#20997 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##W_alt#20988_size#20994 :: FiberTensorFType(ElementLevelFType(fv=0)), ##W_alt#20988_size#20995 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#20843 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#20844 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_slice#20842 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #W_alt#20988 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_alt#21004 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #W_est#20998 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #W_use_dense#20993 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #H_size#20843, #H_size#20844, #H_slice#20842, #W_alt#20988, #W_use_dense#20993, #upd_alt#21004, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_c870167015ea4dfabd93f7c10a6a9ca8(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v17[] := min((v0[] * v1[]),(v2[] * v3[]))
        v18[] := (v17[] > (0.04 * (v2[] * v3[])))
        return v4,v5,v6,v7,v18,v8,v9,v10,v11,v12,v13,v14,v15,v16
    end
end)

# block kernel 72
# arguments: #H_slice#20842 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #H_size#20843 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#20844 :: FiberTensorFType(ElementLevelFType(fv=0)), #upd_alt#21004 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #W_alt#20988 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##W_alt#20988_nnz_count#20992 :: FiberTensorFType(ElementLevelFType(fv=0)), ###W_alt#20988_nnz_count#20992_local#25948 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: #H_size#20843, #H_size#20844, #W_alt#20988, #upd_alt#21004, G, H, W, bc_update, d, nS0, paths, upd, ##W_alt#20988_nnz_count#20992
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
    Finch.@finch_kernel function kernel_f923e5e95abe42f38b58d717e08d43f4(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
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
# arguments: ##W_alt#20988_stored#20999 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##W_alt#20988_stored#21000 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##W_alt#20988_size#21001 :: FiberTensorFType(ElementLevelFType(fv=0)), ##W_alt#20988_size#21002 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#20843 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#20844 :: FiberTensorFType(ElementLevelFType(fv=0)), #W_alt#20988 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_alt#21004 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #W_use_dense#20993 :: FiberTensorFType(ElementLevelFType(fv=False)), #W_to_sparse#21003 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #H_size#20843, #H_size#20844, #W_alt#20988, #W_to_sparse#21003, #W_use_dense#20993, #upd_alt#21004, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_4b9b249a28e74513a4ad7970d48e19e7(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v16[] := ((v0[] * v1[]) > (0.04 * (v2[] * v3[])))
        v17 .= false
        v17[] <<Finch.initwrite(false)>>= !(v16[])
        return v4,v5,v6,v17,v16,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 74
# arguments: #W_alt#20988 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #H_size#20843 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#20844 :: FiberTensorFType(ElementLevelFType(fv=0)), #W_use_dense#20993 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#21004 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: #H_size#20843, #H_size#20844, #W_alt#20988, #W_use_dense#20993, #upd_alt#21004, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_bca354c1f6f64840bac8a19b2f29957e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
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
# arguments: #H_slice#20842 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #H_size#20843 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#20844 :: FiberTensorFType(ElementLevelFType(fv=0)), #W_alt#20988 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_use_dense#20993 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#21004 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: #H_size#20843, #H_size#20844, #W_alt#20988, #W_use_dense#20993, #upd_alt#21004, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_e7617348528e4fc5ad685d4d2cec1244(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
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
# arguments: #W_use_dense#20993 :: FiberTensorFType(ElementLevelFType(fv=False)), #H_size#20843 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#20844 :: FiberTensorFType(ElementLevelFType(fv=0)), #W_alt#20988 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_alt#21004 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#20991 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #H_size#20843, #H_size#20844, #W_alt#20988, #W_in_dense#20991, #W_use_dense#20993, #upd_alt#21004, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_3252893fe1244f8bb8f037db9e1c7f5d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v13,v0,v4,v5,v6,v7,v8,v9,v10,v11,v12
    end
end)

# block kernel 77
# arguments: d :: FiberTensorFType(ElementLevelFType(fv=0)), #H_slice#20845 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), #W_alt#20988 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#20991 :: FiberTensorFType(ElementLevelFType(fv=False)), #W_use_dense#20993 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#21004 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #init_arg#20858 :: FiberTensorFType(ElementLevelFType(fv=0)), ##init_arg#20858_local#26192 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: #H_slice#20845, #W_alt#20988, #W_in_dense#20991, #W_use_dense#20993, #upd_alt#21004, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_fd670fbf837e4aa08dc8ce14d15d634b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v18,v19)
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
# arguments: ##H_slice#20845_stored#21012 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##H_slice#20845_stored#21013 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##upd_alt#21004_size#21010 :: FiberTensorFType(ElementLevelFType(fv=0)), ##upd_alt#21004_size#21011 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_slice#20845 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #W_alt#20988 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#20991 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#21004 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_est#21014 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #upd_use_dense#21009 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #H_slice#20845, #W_alt#20988, #W_in_dense#20991, #upd_alt#21004, #upd_use_dense#21009, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_97de5cb960c44308a42b614ee47c826f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v16[] := min((v0[] * v1[]),(v2[] * v3[]))
        v17[] := (v16[] > (0.04 * (v2[] * v3[])))
        return v4,v5,v6,v7,v17,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 79
# arguments: #H_slice#20845 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #W_alt#20988 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#20991 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_alt#21004 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##upd_alt#21004_nnz_count#21008 :: FiberTensorFType(ElementLevelFType(fv=0)), ###upd_alt#21004_nnz_count#21008_local#26300 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: #W_alt#20988, #W_in_dense#20991, #upd_alt#21004, G, H, W, bc_update, d, nS0, paths, upd, ##upd_alt#21004_nnz_count#21008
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
    Finch.@finch_kernel function kernel_c453a9d3dc7947549f8c3535c804545c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v17)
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
# arguments: ##upd_alt#21004_stored#21015 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##upd_alt#21004_stored#21016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##upd_alt#21004_size#21017 :: FiberTensorFType(ElementLevelFType(fv=0)), ##upd_alt#21004_size#21018 :: FiberTensorFType(ElementLevelFType(fv=0)), #W_alt#20988 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#20991 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#21004 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_use_dense#21009 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_to_sparse#21019 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #W_alt#20988, #W_in_dense#20991, #upd_alt#21004, #upd_to_sparse#21019, #upd_use_dense#21009, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_ac3665e3d30f409590a4e827e035b672(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v15[] := ((v0[] * v1[]) > (0.04 * (v2[] * v3[])))
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= !(v15[])
        return v4,v5,v6,v16,v15,v7,v8,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 81
# arguments: #upd_alt#21004 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_alt#20988 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#20991 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_use_dense#21009 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: #W_alt#20988, #W_in_dense#20991, #upd_alt#21004, #upd_use_dense#21009, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_9c0230dac360459d959e137bd80e5204(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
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
# arguments: #H_slice#20845 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #W_alt#20988 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#20991 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#21004 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_use_dense#21009 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: #W_alt#20988, #W_in_dense#20991, #upd_alt#21004, #upd_use_dense#21009, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_85fc937e0d8d4dde9d652331f392445c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v16)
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
# arguments: #upd_use_dense#21009 :: FiberTensorFType(ElementLevelFType(fv=False)), #W_alt#20988 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#20991 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#21004 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_in_dense#21007 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #W_alt#20988, #W_in_dense#20991, #upd_alt#21004, #upd_in_dense#21007, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_18a1deacf8f546288415bf79e881b25e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v12,v4,v5,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 84
# arguments: ##H_slice#20845_stored#21023 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##H_slice#20845_stored#21024 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##upd_alt#21004_size#21021 :: FiberTensorFType(ElementLevelFType(fv=0)), ##upd_alt#21004_size#21022 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_slice#20845 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #W_alt#20988 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#20991 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#21004 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_est#21025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #upd_use_dense#21020 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #H_slice#20845, #W_alt#20988, #W_in_dense#20991, #upd_alt#21004, #upd_use_dense#21020, G, H, W, bc_update, d, nS0, paths, upd
# reuses kernel_97de5cb960c44308a42b614ee47c826f

# block kernel 85
# arguments: #H_slice#20845 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #W_alt#20988 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#20991 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_alt#21004 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##upd_alt#21004_nnz_count#21008 :: FiberTensorFType(ElementLevelFType(fv=0)), ###upd_alt#21004_nnz_count#21008_local#26593 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: #W_alt#20988, #W_in_dense#20991, #upd_alt#21004, G, H, W, bc_update, d, nS0, paths, upd, ##upd_alt#21004_nnz_count#21008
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
    Finch.@finch_kernel function kernel_57864d8cd467496e92a154140553e77c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v17)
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
# arguments: ##upd_alt#21004_stored#21026 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##upd_alt#21004_stored#21027 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##upd_alt#21004_size#21028 :: FiberTensorFType(ElementLevelFType(fv=0)), ##upd_alt#21004_size#21029 :: FiberTensorFType(ElementLevelFType(fv=0)), #W_alt#20988 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#20991 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#21004 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_use_dense#21020 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_to_sparse#21030 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #W_alt#20988, #W_in_dense#20991, #upd_alt#21004, #upd_to_sparse#21030, #upd_use_dense#21020, G, H, W, bc_update, d, nS0, paths, upd
# reuses kernel_ac3665e3d30f409590a4e827e035b672

# block kernel 87
# arguments: #upd_alt#21004 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_alt#20988 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#20991 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_use_dense#21020 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: #W_alt#20988, #W_in_dense#20991, #upd_alt#21004, #upd_use_dense#21020, G, H, W, bc_update, d, nS0, paths, upd
# reuses kernel_9c0230dac360459d959e137bd80e5204

# block kernel 88
# arguments: #H_slice#20845 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #W_alt#20988 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#20991 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#21004 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_use_dense#21020 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: #W_alt#20988, #W_in_dense#20991, #upd_alt#21004, #upd_use_dense#21020, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_483e4a0f8a0f426b8fe5b7353b752df6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v16)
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
# arguments: #upd_use_dense#21020 :: FiberTensorFType(ElementLevelFType(fv=False)), #W_alt#20988 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#20991 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#21004 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_in_dense#21007 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #W_alt#20988, #W_in_dense#20991, #upd_alt#21004, #upd_in_dense#21007, G, H, W, bc_update, d, nS0, paths, upd
# reuses kernel_18a1deacf8f546288415bf79e881b25e

# block kernel 90
# arguments: bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_alt#21004 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_alt#20988 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#20991 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_in_dense#21007 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: #W_alt#20988, #W_in_dense#20991, #upd_alt#21004, #upd_in_dense#21007, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_31bce765a6a74dc3adf9e7eea8326ce7(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        for v29 = 1:v12
            for v30 = 1:v13
                v0[v30,v29] += (v1[v30,v29] * v2[v30,v29])
            end
        end
        return v3,v4,v1,v5,v6,v7,v8,v0,v9,v10,v2,v11
    end
end)

# block kernel 91
# arguments: bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_alt#20988 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#20991 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#21004 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_in_dense#21007 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #W_alt#20988, #W_in_dense#20991, #upd_alt#21004, #upd_in_dense#21007, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_1b60f7e7d4c84d12baa6c74df0b5169a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        for v29 = 1:v12
            for v30 = 1:v13
                v0[v30,v29] += (v1[v30,v29] * v2[v30,v29])
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v0,v10,v11,v2,v1
    end
end)

# block kernel 92
# arguments: d :: FiberTensorFType(ElementLevelFType(fv=0)), #W_alt#20988 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#20991 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#21004 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_in_dense#21007 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #d#20853 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#20856 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #W_alt#20988, #W_in_dense#20991, #condition#20856, #upd_alt#21004, #upd_in_dense#21007, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_5ca080c698864da4b181b1152f1db696(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v12[] := (v0[] - 1)
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= (v12[] > 2)
        return v1,v2,v13,v3,v4,v5,v6,v7,v8,v12,v9,v10,v11
    end
end)

# block kernel 93
# arguments: bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), centrality :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #centrality#20851 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #nS0_local#26927 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: centrality
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v4 = Finch.Scalar{0, Int64}(0)
        v5 = 1
        v6 = 1
    Finch.@finch_kernel function kernel_6213a5463194424fbfab64a643607317(v0,v1,v2,v3,v4,v5,v6)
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
    local nS0, nG0, paths, H, unvisited, _unvisited_nnz_count_20879, bc_update, W, upd, frontier, d, nonempty, __unvisited_nnz_count_20879_local_21080, _init_arg_20849, _init_arg_20850, _frontier_20848, _init_arg_20860, _init_arg_20861, _frontier_alt_20859, __frontier_alt_20859_nnz_count_20863, _frontier_in_dense_20862, _init_arg_20876, _init_arg_20877, _unvisited_alt_20875, _unvisited_in_dense_20878, _init_arg_20924, _init_arg_20925, __frontier_20848_alt_20923, ___frontier_20848_alt_20923_nnz_count_20927, __frontier_20848_in_dense_20926, _G_stored_20935, _G_stored_20950, _G_stored_20965, _G_stored_20980, _init_arg_20855, __init_arg_20855_local_21382, _unvisited_size_20881, _unvisited_size_20882, _unvisited_stored_20883, _unvisited_stored_20884, _unvisited_est_20885, _unvisited_use_dense_20880, _unvisited_nnz_delta_21595, __unvisited_nnz_delta_21595_local_21665, _unvisited_stored_20886, _unvisited_stored_20887, _unvisited_size_20888, _unvisited_size_20889, _unvisited_to_sparse_20890, _unvisited_size_20891, _unvisited_size_20892, __unvisited_alt_20875_stored_20893, __unvisited_alt_20875_stored_20894, _unvisited_est_20895, __unvisited_nnz_count_20879_local_22009, _unvisited_stored_20896, _unvisited_stored_20897, _unvisited_size_20898, _unvisited_size_20899, _unvisited_to_sparse_20900, ___frontier_20848_alt_20923_size_20929, ___frontier_20848_alt_20923_size_20930, __frontier_alt_20859_size_20931, _unvisited_stored_20932, __frontier_alt_20859_size_20933, _G_size_20934, _unvisited_stored_20936, __frontier_20848_est_20937, __frontier_20848_use_dense_20928, ____frontier_20848_alt_20923_nnz_count_20927_local_22366, ___frontier_20848_alt_20923_stored_20938, ___frontier_20848_alt_20923_stored_20939, ___frontier_20848_alt_20923_size_20940, ___frontier_20848_alt_20923_size_20941, __frontier_20848_to_sparse_20942, ___frontier_20848_alt_20923_size_20944, ___frontier_20848_alt_20923_size_20945, __frontier_alt_20859_size_20946, __unvisited_alt_20875_size_20947, __frontier_alt_20859_size_20948, _G_size_20949, __unvisited_alt_20875_stored_20951, __frontier_20848_est_20952, __frontier_20848_use_dense_20943, ____frontier_20848_alt_20923_nnz_count_20927_local_22797, ___frontier_20848_alt_20923_stored_20953, ___frontier_20848_alt_20923_stored_20954, ___frontier_20848_alt_20923_size_20955, ___frontier_20848_alt_20923_size_20956, __frontier_20848_to_sparse_20957, __init_arg_20855_local_21454, _unvisited_size_20902, _unvisited_size_20903, _unvisited_stored_20904, _unvisited_stored_20905, _unvisited_est_20906, _unvisited_use_dense_20901, _unvisited_nnz_delta_23215, __unvisited_nnz_delta_23215_local_23285, _unvisited_stored_20907, _unvisited_stored_20908, _unvisited_size_20909, _unvisited_size_20910, _unvisited_to_sparse_20911, _unvisited_size_20912, _unvisited_size_20913, __unvisited_alt_20875_stored_20914, __unvisited_alt_20875_stored_20915, _unvisited_est_20916, __unvisited_nnz_count_20879_local_23629, _unvisited_stored_20917, _unvisited_stored_20918, _unvisited_size_20919, _unvisited_size_20920, _unvisited_to_sparse_20921, ___frontier_20848_alt_20923_size_20959, ___frontier_20848_alt_20923_size_20960, _frontier_stored_20961, _unvisited_stored_20962, _frontier_stored_20963, _G_size_20964, _unvisited_stored_20966, __frontier_20848_est_20967, __frontier_20848_use_dense_20958, ____frontier_20848_alt_20923_nnz_count_20927_local_23986, ___frontier_20848_alt_20923_stored_20968, ___frontier_20848_alt_20923_stored_20969, ___frontier_20848_alt_20923_size_20970, ___frontier_20848_alt_20923_size_20971, __frontier_20848_to_sparse_20972, ___frontier_20848_alt_20923_size_20974, ___frontier_20848_alt_20923_size_20975, _frontier_stored_20976, __unvisited_alt_20875_size_20977, _frontier_stored_20978, _G_size_20979, __unvisited_alt_20875_stored_20981, __frontier_20848_est_20982, __frontier_20848_use_dense_20973, ____frontier_20848_alt_20923_nnz_count_20927_local_24417, ___frontier_20848_alt_20923_stored_20983, ___frontier_20848_alt_20923_stored_20984, ___frontier_20848_alt_20923_size_20985, ___frontier_20848_alt_20923_size_20986, __frontier_20848_to_sparse_20987, __frontier_alt_20859_size_20865, __frontier_alt_20859_size_20866, __frontier_20848_stored_20867, __frontier_20848_stored_20868, _frontier_est_20869, _frontier_use_dense_20864, ___frontier_alt_20859_nnz_count_20863_local_24912, __frontier_alt_20859_stored_20870, __frontier_alt_20859_stored_20871, __frontier_alt_20859_size_20872, __frontier_alt_20859_size_20873, _frontier_to_sparse_20874, ___frontier_alt_20859_nnz_count_20863_local_25276, _nonempty_local_25565, _nonempty_local_25639, _unvisited_in_alt_20922, _condition_20856, _init_arg_20989, _init_arg_20990, _W_alt_20988, __W_alt_20988_nnz_count_20992, _W_in_dense_20991, _init_arg_21005, _init_arg_21006, _upd_alt_21004, __upd_alt_21004_nnz_count_21008, _upd_in_dense_21007, _H_size_20843, _H_size_20844, _H_slice_20842, _init_arg_20857, __init_arg_20857_local_25839, __W_alt_20988_size_20994, __W_alt_20988_size_20995, __H_slice_20842_stored_20996, __H_slice_20842_stored_20997, _W_est_20998, _W_use_dense_20993, ___W_alt_20988_nnz_count_20992_local_25948, __W_alt_20988_stored_20999, __W_alt_20988_stored_21000, __W_alt_20988_size_21001, __W_alt_20988_size_21002, _W_to_sparse_21003, _H_slice_20845, _init_arg_20858, __init_arg_20858_local_26192, __upd_alt_21004_size_21010, __upd_alt_21004_size_21011, __H_slice_20845_stored_21012, __H_slice_20845_stored_21013, _upd_est_21014, _upd_use_dense_21009, ___upd_alt_21004_nnz_count_21008_local_26300, __upd_alt_21004_stored_21015, __upd_alt_21004_stored_21016, __upd_alt_21004_size_21017, __upd_alt_21004_size_21018, _upd_to_sparse_21019, __upd_alt_21004_size_21021, __upd_alt_21004_size_21022, __H_slice_20845_stored_21023, __H_slice_20845_stored_21024, _upd_est_21025, _upd_use_dense_21020, ___upd_alt_21004_nnz_count_21008_local_26593, __upd_alt_21004_stored_21026, __upd_alt_21004_stored_21027, __upd_alt_21004_size_21028, __upd_alt_21004_size_21029, _upd_to_sparse_21030, _d_20853, centrality, _centrality_20851, _nS0_local_26927
    glam_args = (G, S, )
    nS0 = glam_size(S, 0)
    nG0 = glam_size(G, 0)
    paths = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(nS0[]) * Int(nG0[]))), Int(nG0[])), Int(nS0[])))
    H = Finch.Tensor(Finch.SparseHashLevel{Int64}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, fill(Bool(false), 0)), Int(nG0[]), Finch.PlusOneVector(zeros(Int64, 0 * Int(nS0[]) + 1)), Finch.PlusOneVector(Int64[])), Int(nS0[])), Int(nG0[]), 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(zeros(Int64, 2)), UInt8[], Int64[], Tuple{Int64,Int64,UInt8}[], Int64[], zeros(Int, 1)))
    unvisited = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(nS0[]) * Int(nG0[]))), Int(nG0[])), Int(nS0[])))
    _unvisited_nnz_count_20879 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
    _unvisited_nnz_count_20879 = glam_release!(_unvisited_nnz_count_20879, glam_args)
    bc_update = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(nS0[]) * Int(nG0[]))), Int(nG0[])), Int(nS0[])))
    W = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(nS0[]) * Int(nG0[]))), Int(nG0[]), Finch.PlusOneVector(zeros(Int64, Int(nS0[]) + 1)), zeros(Bool, Int(nS0[]) * Int(nG0[])), Finch.PlusOneVector(Int64[])), Int(nS0[])))
    upd = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(nS0[]) * Int(nG0[]))), Int(nG0[]), Finch.PlusOneVector(zeros(Int64, Int(nS0[]) + 1)), zeros(Bool, Int(nS0[]) * Int(nG0[])), Finch.PlusOneVector(Int64[])), Int(nS0[])))
    nG0 = glam_release!(nG0, glam_args)
    frontier = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(S, 0), finch_size(S, 1), ))
    d = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    nonempty = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    _unvisited_nnz_count_20879 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    __unvisited_nnz_count_20879_local_21080 = Finch.Scalar{0, Int64}(0)
    (G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, _unvisited_nnz_count_20879, ) = kernel_03ea1893c062401689232391d2f61aaf(S, paths, unvisited, G, H, W, bc_update, nS0, upd, frontier, d, nonempty, _unvisited_nnz_count_20879, __unvisited_nnz_count_20879_local_21080, finch_size(S, 0), finch_size(S, 1), finch_size(unvisited, 0), finch_size(unvisited, 1))
    __unvisited_nnz_count_20879_local_21080 = glam_release!(__unvisited_nnz_count_20879_local_21080, glam_args)
    _init_arg_20849 = glam_size(frontier, 0)
    _init_arg_20850 = glam_size(frontier, 1)
    _frontier_20848 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(_init_arg_20849[]) * Int(_init_arg_20850[]))), Int(_init_arg_20850[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_20849[]) + 1)), zeros(Bool, Int(_init_arg_20849[]) * Int(_init_arg_20850[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_20849[])))
    _init_arg_20849 = glam_release!(_init_arg_20849, glam_args)
    _init_arg_20850 = glam_release!(_init_arg_20850, glam_args)
    _init_arg_20860 = glam_size(frontier, 0)
    _init_arg_20861 = glam_size(frontier, 1)
    _frontier_alt_20859 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(_init_arg_20860[]) * Int(_init_arg_20861[]))), Int(_init_arg_20861[])), Int(_init_arg_20860[])))
    _init_arg_20860 = glam_release!(_init_arg_20860, glam_args)
    _init_arg_20861 = glam_release!(_init_arg_20861, glam_args)
    __frontier_alt_20859_nnz_count_20863 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
    __frontier_alt_20859_nnz_count_20863 = glam_release!(__frontier_alt_20859_nnz_count_20863, glam_args)
    _frontier_in_dense_20862 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (_frontier_20848, _frontier_alt_20859, _frontier_in_dense_20862, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, ) = kernel_5fcd1cbf2ad546d6bd7f0e4b7405ee28(_frontier_20848, _frontier_alt_20859, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, _frontier_in_dense_20862)
    _init_arg_20876 = glam_size(unvisited, 0)
    _init_arg_20877 = glam_size(unvisited, 1)
    _unvisited_alt_20875 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_20876[]) * Int(_init_arg_20877[]))), Int(_init_arg_20877[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_20876[]) + 1)), zeros(Bool, Int(_init_arg_20876[]) * Int(_init_arg_20877[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_20876[])))
    _init_arg_20876 = glam_release!(_init_arg_20876, glam_args)
    _init_arg_20877 = glam_release!(_init_arg_20877, glam_args)
    _unvisited_in_dense_20878 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (_frontier_20848, _frontier_alt_20859, _frontier_in_dense_20862, _unvisited_alt_20875, _unvisited_in_dense_20878, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, ) = kernel_0d1f6d2af15f4275896458feed0b1189(_frontier_20848, _frontier_alt_20859, _frontier_in_dense_20862, _unvisited_alt_20875, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, _unvisited_in_dense_20878)
    _init_arg_20924 = glam_size(_frontier_20848, 0)
    _init_arg_20925 = glam_size(_frontier_20848, 1)
    __frontier_20848_alt_20923 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(_init_arg_20924[]) * Int(_init_arg_20925[]))), Int(_init_arg_20925[])), Int(_init_arg_20924[])))
    _init_arg_20924 = glam_release!(_init_arg_20924, glam_args)
    _init_arg_20925 = glam_release!(_init_arg_20925, glam_args)
    ___frontier_20848_alt_20923_nnz_count_20927 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
    __frontier_20848_in_dense_20926 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (__frontier_20848_alt_20923, __frontier_20848_in_dense_20926, _frontier_20848, _frontier_alt_20859, _frontier_in_dense_20862, _unvisited_alt_20875, _unvisited_in_dense_20878, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, ) = kernel_3a4a7801f54647eca42fdbb6f2cafdfa(__frontier_20848_alt_20923, _frontier_20848, _frontier_alt_20859, _frontier_in_dense_20862, _unvisited_alt_20875, _unvisited_in_dense_20878, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, __frontier_20848_in_dense_20926)
    _G_stored_20935 = glam_dimension_size(G, 1)
    _G_stored_20950 = glam_dimension_size(G, 1)
    _G_stored_20965 = glam_dimension_size(G, 1)
    _G_stored_20980 = glam_dimension_size(G, 1)
    while nonempty[]
        nonempty = glam_release!(nonempty, glam_args)
        (__frontier_20848_alt_20923, _G_stored_20935, _G_stored_20950, _G_stored_20965, _G_stored_20980, _frontier_20848, _frontier_alt_20859, _frontier_in_dense_20862, _unvisited_alt_20875, _unvisited_in_dense_20878, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_3f2d6f910eb44325be11918ac93e17e3(d, __frontier_20848_alt_20923, _G_stored_20935, _G_stored_20950, _G_stored_20965, _G_stored_20980, _frontier_20848, _frontier_alt_20859, _frontier_in_dense_20862, _unvisited_alt_20875, _unvisited_in_dense_20878, G, H, W, bc_update, frontier, nS0, paths, unvisited, upd)
        __frontier_20848_in_dense_20926 = glam_release!(__frontier_20848_in_dense_20926, glam_args)
        if _frontier_in_dense_20862[]
            _frontier_in_dense_20862 = glam_release!(_frontier_in_dense_20862, glam_args)
            _init_arg_20855 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            __init_arg_20855_local_21382 = Finch.Scalar{0, Int64}(0)
            (__frontier_20848_alt_20923, _G_stored_20935, _G_stored_20950, _G_stored_20965, _G_stored_20980, _frontier_20848, _frontier_alt_20859, _unvisited_alt_20875, _unvisited_in_dense_20878, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_6d0b77769ac742d78647d8b025bb58d7(paths, _frontier_alt_20859, d, H, __frontier_20848_alt_20923, _G_stored_20935, _G_stored_20950, _G_stored_20965, _G_stored_20980, _frontier_20848, _unvisited_alt_20875, _unvisited_in_dense_20878, G, W, bc_update, frontier, nS0, unvisited, upd, _init_arg_20855, __init_arg_20855_local_21382, finch_size(paths, 0), finch_size(paths, 1))
            __init_arg_20855_local_21382 = glam_release!(__init_arg_20855_local_21382, glam_args)
            _init_arg_20855 = glam_release!(_init_arg_20855, glam_args)
            if _unvisited_in_dense_20878[]
                _unvisited_in_dense_20878 = glam_release!(_unvisited_in_dense_20878, glam_args)
                _unvisited_size_20881 = glam_size(unvisited, 0)
                _unvisited_size_20882 = glam_size(unvisited, 1)
                _unvisited_stored_20883 = glam_nnz(unvisited, _unvisited_nnz_count_20879, 0)
                _unvisited_stored_20884 = glam_nnz(unvisited, _unvisited_nnz_count_20879, 1)
                _unvisited_est_20885 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _unvisited_use_dense_20880 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_20848_alt_20923, _G_stored_20935, _G_stored_20950, _G_stored_20965, _G_stored_20980, _frontier_20848, _frontier_alt_20859, _unvisited_alt_20875, _unvisited_use_dense_20880, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_75c5e892c0f545e585e71692d00351e5(_unvisited_stored_20883, _unvisited_stored_20884, _unvisited_size_20881, _unvisited_size_20882, __frontier_20848_alt_20923, _G_stored_20935, _G_stored_20950, _G_stored_20965, _G_stored_20980, _frontier_20848, _frontier_alt_20859, _unvisited_alt_20875, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_est_20885, _unvisited_use_dense_20880)
                _unvisited_est_20885 = glam_release!(_unvisited_est_20885, glam_args)
                _unvisited_size_20881 = glam_release!(_unvisited_size_20881, glam_args)
                _unvisited_size_20882 = glam_release!(_unvisited_size_20882, glam_args)
                _unvisited_stored_20883 = glam_release!(_unvisited_stored_20883, glam_args)
                _unvisited_stored_20884 = glam_release!(_unvisited_stored_20884, glam_args)
                if _unvisited_use_dense_20880[]
                    _unvisited_nnz_delta_21595 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    __unvisited_nnz_delta_21595_local_21665 = Finch.Scalar{0, Int64}(0)
                    (__frontier_20848_alt_20923, _G_stored_20935, _G_stored_20950, _G_stored_20965, _G_stored_20980, _frontier_20848, _frontier_alt_20859, _unvisited_alt_20875, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_nnz_count_20879, ) = kernel_3ea715c57f7346e781b3c8d12f0f10a3(unvisited, _frontier_alt_20859, __frontier_20848_alt_20923, _G_stored_20935, _G_stored_20950, _G_stored_20965, _G_stored_20980, _frontier_20848, _unvisited_alt_20875, G, H, W, bc_update, d, frontier, nS0, paths, upd, _unvisited_nnz_count_20879, _unvisited_nnz_delta_21595, __unvisited_nnz_delta_21595_local_21665, finch_size(unvisited, 0), finch_size(unvisited, 1))
                    __unvisited_nnz_delta_21595_local_21665 = glam_release!(__unvisited_nnz_delta_21595_local_21665, glam_args)
                    _unvisited_nnz_delta_21595 = glam_release!(_unvisited_nnz_delta_21595, glam_args)
                    _unvisited_use_dense_20880 = glam_release!(_unvisited_use_dense_20880, glam_args)
                    _unvisited_stored_20886 = glam_nnz(unvisited, _unvisited_nnz_count_20879, 0)
                    _unvisited_stored_20887 = glam_nnz(unvisited, _unvisited_nnz_count_20879, 1)
                    _unvisited_size_20888 = glam_size(unvisited, 0)
                    _unvisited_size_20889 = glam_size(unvisited, 1)
                    _unvisited_use_dense_20880 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _unvisited_to_sparse_20890 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__frontier_20848_alt_20923, _G_stored_20935, _G_stored_20950, _G_stored_20965, _G_stored_20980, _frontier_20848, _frontier_alt_20859, _unvisited_alt_20875, _unvisited_to_sparse_20890, _unvisited_use_dense_20880, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_6213a180d8af4ac0bbc2780e48e622db(_unvisited_stored_20886, _unvisited_stored_20887, _unvisited_size_20888, _unvisited_size_20889, __frontier_20848_alt_20923, _G_stored_20935, _G_stored_20950, _G_stored_20965, _G_stored_20980, _frontier_20848, _frontier_alt_20859, _unvisited_alt_20875, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_use_dense_20880, _unvisited_to_sparse_20890)
                    _unvisited_size_20888 = glam_release!(_unvisited_size_20888, glam_args)
                    _unvisited_size_20889 = glam_release!(_unvisited_size_20889, glam_args)
                    _unvisited_stored_20886 = glam_release!(_unvisited_stored_20886, glam_args)
                    _unvisited_stored_20887 = glam_release!(_unvisited_stored_20887, glam_args)
                    if _unvisited_to_sparse_20890[]
                        _unvisited_to_sparse_20890 = glam_release!(_unvisited_to_sparse_20890, glam_args)
                        _unvisited_alt_20875 = glam_release!(_unvisited_alt_20875, glam_args)
                        _unvisited_alt_20875 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(unvisited, 0), finch_size(unvisited, 1), ))
                        (__frontier_20848_alt_20923, _G_stored_20935, _G_stored_20950, _G_stored_20965, _G_stored_20980, _frontier_20848, _frontier_alt_20859, _unvisited_alt_20875, _unvisited_use_dense_20880, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_aba9839149e14575bcbbf0d1353cf4f1(unvisited, __frontier_20848_alt_20923, _G_stored_20935, _G_stored_20950, _G_stored_20965, _G_stored_20980, _frontier_20848, _frontier_alt_20859, _unvisited_use_dense_20880, G, H, W, bc_update, d, frontier, nS0, paths, upd, _unvisited_alt_20875, finch_size(unvisited, 0), finch_size(unvisited, 1))
                    else
                        _unvisited_to_sparse_20890 = glam_release!(_unvisited_to_sparse_20890, glam_args)
                    end
                else
                    _unvisited_alt_20875 = glam_release!(_unvisited_alt_20875, glam_args)
                    _unvisited_alt_20875 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(unvisited, 0), finch_size(unvisited, 1), ))
                    (__frontier_20848_alt_20923, _G_stored_20935, _G_stored_20950, _G_stored_20965, _G_stored_20980, _frontier_20848, _frontier_alt_20859, _unvisited_alt_20875, _unvisited_use_dense_20880, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_e7c0bfbaaf14417da32767fb2a979991(unvisited, _frontier_alt_20859, __frontier_20848_alt_20923, _G_stored_20935, _G_stored_20950, _G_stored_20965, _G_stored_20980, _frontier_20848, _unvisited_use_dense_20880, G, H, W, bc_update, d, frontier, nS0, paths, upd, _unvisited_alt_20875, finch_size(unvisited, 0), finch_size(unvisited, 1))
                end
            else
                _unvisited_in_dense_20878 = glam_release!(_unvisited_in_dense_20878, glam_args)
                _unvisited_size_20891 = glam_size(unvisited, 0)
                _unvisited_size_20892 = glam_size(unvisited, 1)
                __unvisited_alt_20875_stored_20893 = glam_dimension_size(_unvisited_alt_20875, 0)
                __unvisited_alt_20875_stored_20894 = glam_dimension_size(_unvisited_alt_20875, 1)
                _unvisited_est_20895 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _unvisited_use_dense_20880 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_20848_alt_20923, _G_stored_20935, _G_stored_20950, _G_stored_20965, _G_stored_20980, _frontier_20848, _frontier_alt_20859, _unvisited_alt_20875, _unvisited_use_dense_20880, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_75c5e892c0f545e585e71692d00351e5(__unvisited_alt_20875_stored_20893, __unvisited_alt_20875_stored_20894, _unvisited_size_20891, _unvisited_size_20892, __frontier_20848_alt_20923, _G_stored_20935, _G_stored_20950, _G_stored_20965, _G_stored_20980, _frontier_20848, _frontier_alt_20859, _unvisited_alt_20875, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_est_20895, _unvisited_use_dense_20880)
                __unvisited_alt_20875_stored_20893 = glam_release!(__unvisited_alt_20875_stored_20893, glam_args)
                __unvisited_alt_20875_stored_20894 = glam_release!(__unvisited_alt_20875_stored_20894, glam_args)
                _unvisited_est_20895 = glam_release!(_unvisited_est_20895, glam_args)
                _unvisited_size_20891 = glam_release!(_unvisited_size_20891, glam_args)
                _unvisited_size_20892 = glam_release!(_unvisited_size_20892, glam_args)
                if _unvisited_use_dense_20880[]
                    _unvisited_nnz_count_20879 = glam_release!(_unvisited_nnz_count_20879, glam_args)
                    unvisited = glam_release!(unvisited, glam_args)
                    unvisited = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_unvisited_alt_20875, 0), finch_size(_unvisited_alt_20875, 1), ))
                    _unvisited_nnz_count_20879 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    __unvisited_nnz_count_20879_local_22009 = Finch.Scalar{0, Int64}(0)
                    (__frontier_20848_alt_20923, _G_stored_20935, _G_stored_20950, _G_stored_20965, _G_stored_20980, _frontier_20848, _frontier_alt_20859, _unvisited_alt_20875, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_nnz_count_20879, ) = kernel_a83547bc00264d3d976e7f71dbd67cee(_unvisited_alt_20875, _frontier_alt_20859, __frontier_20848_alt_20923, _G_stored_20935, _G_stored_20950, _G_stored_20965, _G_stored_20980, _frontier_20848, G, H, W, bc_update, d, frontier, nS0, paths, upd, unvisited, _unvisited_nnz_count_20879, __unvisited_nnz_count_20879_local_22009, finch_size(_unvisited_alt_20875, 0), finch_size(_unvisited_alt_20875, 1))
                    __unvisited_nnz_count_20879_local_22009 = glam_release!(__unvisited_nnz_count_20879_local_22009, glam_args)
                    _unvisited_use_dense_20880 = glam_release!(_unvisited_use_dense_20880, glam_args)
                    _unvisited_stored_20896 = glam_nnz(unvisited, _unvisited_nnz_count_20879, 0)
                    _unvisited_stored_20897 = glam_nnz(unvisited, _unvisited_nnz_count_20879, 1)
                    _unvisited_size_20898 = glam_size(unvisited, 0)
                    _unvisited_size_20899 = glam_size(unvisited, 1)
                    _unvisited_use_dense_20880 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _unvisited_to_sparse_20900 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__frontier_20848_alt_20923, _G_stored_20935, _G_stored_20950, _G_stored_20965, _G_stored_20980, _frontier_20848, _frontier_alt_20859, _unvisited_alt_20875, _unvisited_to_sparse_20900, _unvisited_use_dense_20880, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_6213a180d8af4ac0bbc2780e48e622db(_unvisited_stored_20896, _unvisited_stored_20897, _unvisited_size_20898, _unvisited_size_20899, __frontier_20848_alt_20923, _G_stored_20935, _G_stored_20950, _G_stored_20965, _G_stored_20980, _frontier_20848, _frontier_alt_20859, _unvisited_alt_20875, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_use_dense_20880, _unvisited_to_sparse_20900)
                    _unvisited_size_20898 = glam_release!(_unvisited_size_20898, glam_args)
                    _unvisited_size_20899 = glam_release!(_unvisited_size_20899, glam_args)
                    _unvisited_stored_20896 = glam_release!(_unvisited_stored_20896, glam_args)
                    _unvisited_stored_20897 = glam_release!(_unvisited_stored_20897, glam_args)
                    if _unvisited_to_sparse_20900[]
                        _unvisited_to_sparse_20900 = glam_release!(_unvisited_to_sparse_20900, glam_args)
                        _unvisited_alt_20875 = glam_release!(_unvisited_alt_20875, glam_args)
                        _unvisited_alt_20875 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(unvisited, 0), finch_size(unvisited, 1), ))
                        (__frontier_20848_alt_20923, _G_stored_20935, _G_stored_20950, _G_stored_20965, _G_stored_20980, _frontier_20848, _frontier_alt_20859, _unvisited_alt_20875, _unvisited_use_dense_20880, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_aba9839149e14575bcbbf0d1353cf4f1(unvisited, __frontier_20848_alt_20923, _G_stored_20935, _G_stored_20950, _G_stored_20965, _G_stored_20980, _frontier_20848, _frontier_alt_20859, _unvisited_use_dense_20880, G, H, W, bc_update, d, frontier, nS0, paths, upd, _unvisited_alt_20875, finch_size(unvisited, 0), finch_size(unvisited, 1))
                    else
                        _unvisited_to_sparse_20900 = glam_release!(_unvisited_to_sparse_20900, glam_args)
                    end
                else
                    (__frontier_20848_alt_20923, _G_stored_20935, _G_stored_20950, _G_stored_20965, _G_stored_20980, _frontier_20848, _frontier_alt_20859, _unvisited_alt_20875, _unvisited_use_dense_20880, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_7930ec0843824f74b69b3e13a4a2ed6f(_unvisited_alt_20875, _frontier_alt_20859, __frontier_20848_alt_20923, _G_stored_20935, _G_stored_20950, _G_stored_20965, _G_stored_20980, _frontier_20848, _unvisited_use_dense_20880, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, finch_size(_unvisited_alt_20875, 0), finch_size(_unvisited_alt_20875, 1))
                end
            end
            _unvisited_in_dense_20878 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__frontier_20848_alt_20923, _G_stored_20935, _G_stored_20950, _G_stored_20965, _G_stored_20980, _frontier_20848, _frontier_alt_20859, _unvisited_alt_20875, _unvisited_in_dense_20878, _unvisited_use_dense_20880, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_21d8c44e4ebc4d4fbf8b3010e61661c3(_unvisited_use_dense_20880, __frontier_20848_alt_20923, _G_stored_20935, _G_stored_20950, _G_stored_20965, _G_stored_20980, _frontier_20848, _frontier_alt_20859, _unvisited_alt_20875, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_in_dense_20878)
            if _unvisited_use_dense_20880[]
                _unvisited_use_dense_20880 = glam_release!(_unvisited_use_dense_20880, glam_args)
                ___frontier_20848_alt_20923_size_20929 = glam_size(__frontier_20848_alt_20923, 0)
                ___frontier_20848_alt_20923_size_20930 = glam_size(__frontier_20848_alt_20923, 1)
                __frontier_alt_20859_size_20931 = glam_size(_frontier_alt_20859, 0)
                _unvisited_stored_20932 = glam_nnz(unvisited, _unvisited_nnz_count_20879, 0)
                __frontier_alt_20859_size_20933 = glam_size(_frontier_alt_20859, 1)
                _G_size_20934 = glam_size(G, 0)
                _unvisited_stored_20936 = glam_nnz(unvisited, _unvisited_nnz_count_20879, 1)
                __frontier_20848_est_20937 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                __frontier_20848_use_dense_20928 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_20848_alt_20923, __frontier_20848_use_dense_20928, _G_stored_20935, _G_stored_20950, _G_stored_20965, _G_stored_20980, _frontier_20848, _frontier_alt_20859, _unvisited_alt_20875, _unvisited_in_dense_20878, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_ff729d5cbe9e4b7a9fa3061d3eb41c38(__frontier_alt_20859_size_20931, _unvisited_stored_20932, __frontier_alt_20859_size_20933, _G_size_20934, _G_stored_20935, _unvisited_stored_20936, ___frontier_20848_alt_20923_size_20929, ___frontier_20848_alt_20923_size_20930, __frontier_20848_alt_20923, _G_stored_20950, _G_stored_20965, _G_stored_20980, _frontier_20848, _frontier_alt_20859, _unvisited_alt_20875, _unvisited_in_dense_20878, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_20848_est_20937, __frontier_20848_use_dense_20928)
                ___frontier_20848_alt_20923_size_20929 = glam_release!(___frontier_20848_alt_20923_size_20929, glam_args)
                ___frontier_20848_alt_20923_size_20930 = glam_release!(___frontier_20848_alt_20923_size_20930, glam_args)
                __frontier_20848_est_20937 = glam_release!(__frontier_20848_est_20937, glam_args)
                __frontier_alt_20859_size_20931 = glam_release!(__frontier_alt_20859_size_20931, glam_args)
                __frontier_alt_20859_size_20933 = glam_release!(__frontier_alt_20859_size_20933, glam_args)
                _G_size_20934 = glam_release!(_G_size_20934, glam_args)
                _unvisited_stored_20932 = glam_release!(_unvisited_stored_20932, glam_args)
                _unvisited_stored_20936 = glam_release!(_unvisited_stored_20936, glam_args)
                if __frontier_20848_use_dense_20928[]
                    ___frontier_20848_alt_20923_nnz_count_20927 = glam_release!(___frontier_20848_alt_20923_nnz_count_20927, glam_args)
                    __frontier_20848_alt_20923 = glam_release!(__frontier_20848_alt_20923, glam_args)
                    __frontier_20848_alt_20923 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_frontier_alt_20859, 0), finch_size(G, 1), ))
                    ___frontier_20848_alt_20923_nnz_count_20927 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    ____frontier_20848_alt_20923_nnz_count_20927_local_22366 = Finch.Scalar{0, Int64}(0)
                    (__frontier_20848_alt_20923, _G_stored_20935, _G_stored_20950, _G_stored_20965, _G_stored_20980, _frontier_20848, _frontier_alt_20859, _unvisited_alt_20875, _unvisited_in_dense_20878, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ___frontier_20848_alt_20923_nnz_count_20927, ) = kernel_b00c914e10004c788d15449246be14bd(_frontier_alt_20859, G, unvisited, _G_stored_20935, _G_stored_20950, _G_stored_20965, _G_stored_20980, _frontier_20848, _unvisited_alt_20875, _unvisited_in_dense_20878, H, W, bc_update, d, frontier, nS0, paths, upd, __frontier_20848_alt_20923, ___frontier_20848_alt_20923_nnz_count_20927, ____frontier_20848_alt_20923_nnz_count_20927_local_22366, finch_size(_frontier_alt_20859, 0), finch_size(_frontier_alt_20859, 1), finch_size(G, 1))
                    ____frontier_20848_alt_20923_nnz_count_20927_local_22366 = glam_release!(____frontier_20848_alt_20923_nnz_count_20927_local_22366, glam_args)
                    __frontier_20848_use_dense_20928 = glam_release!(__frontier_20848_use_dense_20928, glam_args)
                    ___frontier_20848_alt_20923_stored_20938 = glam_nnz(__frontier_20848_alt_20923, ___frontier_20848_alt_20923_nnz_count_20927, 0)
                    ___frontier_20848_alt_20923_stored_20939 = glam_nnz(__frontier_20848_alt_20923, ___frontier_20848_alt_20923_nnz_count_20927, 1)
                    ___frontier_20848_alt_20923_size_20940 = glam_size(__frontier_20848_alt_20923, 0)
                    ___frontier_20848_alt_20923_size_20941 = glam_size(__frontier_20848_alt_20923, 1)
                    __frontier_20848_use_dense_20928 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __frontier_20848_to_sparse_20942 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__frontier_20848_alt_20923, __frontier_20848_to_sparse_20942, __frontier_20848_use_dense_20928, _G_stored_20935, _G_stored_20950, _G_stored_20965, _G_stored_20980, _frontier_20848, _frontier_alt_20859, _unvisited_alt_20875, _unvisited_in_dense_20878, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_87ca1e6719ee4f53a93e82ea65638cb4(___frontier_20848_alt_20923_stored_20938, ___frontier_20848_alt_20923_stored_20939, ___frontier_20848_alt_20923_size_20940, ___frontier_20848_alt_20923_size_20941, __frontier_20848_alt_20923, _G_stored_20935, _G_stored_20950, _G_stored_20965, _G_stored_20980, _frontier_20848, _frontier_alt_20859, _unvisited_alt_20875, _unvisited_in_dense_20878, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_20848_use_dense_20928, __frontier_20848_to_sparse_20942)
                    ___frontier_20848_alt_20923_size_20940 = glam_release!(___frontier_20848_alt_20923_size_20940, glam_args)
                    ___frontier_20848_alt_20923_size_20941 = glam_release!(___frontier_20848_alt_20923_size_20941, glam_args)
                    ___frontier_20848_alt_20923_stored_20938 = glam_release!(___frontier_20848_alt_20923_stored_20938, glam_args)
                    ___frontier_20848_alt_20923_stored_20939 = glam_release!(___frontier_20848_alt_20923_stored_20939, glam_args)
                    if __frontier_20848_to_sparse_20942[]
                        __frontier_20848_to_sparse_20942 = glam_release!(__frontier_20848_to_sparse_20942, glam_args)
                        _frontier_20848 = glam_release!(_frontier_20848, glam_args)
                        _frontier_20848 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_20848_alt_20923, 0), finch_size(__frontier_20848_alt_20923, 1), ))
                        (__frontier_20848_alt_20923, __frontier_20848_use_dense_20928, _G_stored_20935, _G_stored_20950, _G_stored_20965, _G_stored_20980, _frontier_20848, _frontier_alt_20859, _unvisited_alt_20875, _unvisited_in_dense_20878, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_64a4c91c32ca40d1b574eca15cd9d4ca(__frontier_20848_alt_20923, __frontier_20848_use_dense_20928, _G_stored_20935, _G_stored_20950, _G_stored_20965, _G_stored_20980, _frontier_alt_20859, _unvisited_alt_20875, _unvisited_in_dense_20878, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_20848, finch_size(__frontier_20848_alt_20923, 0), finch_size(__frontier_20848_alt_20923, 1))
                    else
                        __frontier_20848_to_sparse_20942 = glam_release!(__frontier_20848_to_sparse_20942, glam_args)
                    end
                else
                    _frontier_20848 = glam_release!(_frontier_20848, glam_args)
                    _frontier_20848 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_frontier_alt_20859, 0), finch_size(G, 1), ))
                    (__frontier_20848_alt_20923, __frontier_20848_use_dense_20928, _G_stored_20935, _G_stored_20950, _G_stored_20965, _G_stored_20980, _frontier_20848, _frontier_alt_20859, _unvisited_alt_20875, _unvisited_in_dense_20878, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_bc95ea8858644436a52b9fdf8e6a8543(_frontier_alt_20859, G, unvisited, __frontier_20848_alt_20923, __frontier_20848_use_dense_20928, _G_stored_20935, _G_stored_20950, _G_stored_20965, _G_stored_20980, _unvisited_alt_20875, _unvisited_in_dense_20878, H, W, bc_update, d, frontier, nS0, paths, upd, _frontier_20848, finch_size(_frontier_alt_20859, 0), finch_size(_frontier_alt_20859, 1), finch_size(G, 1))
                end
                __frontier_20848_in_dense_20926 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_20848_alt_20923, __frontier_20848_in_dense_20926, _G_stored_20935, _G_stored_20950, _G_stored_20965, _G_stored_20980, _frontier_20848, _frontier_alt_20859, _unvisited_alt_20875, _unvisited_in_dense_20878, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_d78e8b07d5f44ae1b1e5bccd4e0306dc(__frontier_20848_use_dense_20928, __frontier_20848_alt_20923, _G_stored_20935, _G_stored_20950, _G_stored_20965, _G_stored_20980, _frontier_20848, _frontier_alt_20859, _unvisited_alt_20875, _unvisited_in_dense_20878, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_20848_in_dense_20926)
                __frontier_20848_use_dense_20928 = glam_release!(__frontier_20848_use_dense_20928, glam_args)
            else
                _unvisited_use_dense_20880 = glam_release!(_unvisited_use_dense_20880, glam_args)
                ___frontier_20848_alt_20923_size_20944 = glam_size(__frontier_20848_alt_20923, 0)
                ___frontier_20848_alt_20923_size_20945 = glam_size(__frontier_20848_alt_20923, 1)
                __frontier_alt_20859_size_20946 = glam_size(_frontier_alt_20859, 0)
                __unvisited_alt_20875_size_20947 = glam_size(_unvisited_alt_20875, 0)
                __frontier_alt_20859_size_20948 = glam_size(_frontier_alt_20859, 1)
                _G_size_20949 = glam_size(G, 0)
                __unvisited_alt_20875_stored_20951 = glam_dimension_size(_unvisited_alt_20875, 1)
                __frontier_20848_est_20952 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                __frontier_20848_use_dense_20943 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_20848_alt_20923, __frontier_20848_use_dense_20943, _G_stored_20935, _G_stored_20950, _G_stored_20965, _G_stored_20980, _frontier_20848, _frontier_alt_20859, _unvisited_alt_20875, _unvisited_in_dense_20878, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_dfe94cf594f94a03a9394ae6afd6889e(__frontier_alt_20859_size_20946, __unvisited_alt_20875_size_20947, __frontier_alt_20859_size_20948, _G_size_20949, _G_stored_20950, __unvisited_alt_20875_stored_20951, ___frontier_20848_alt_20923_size_20944, ___frontier_20848_alt_20923_size_20945, __frontier_20848_alt_20923, _G_stored_20935, _G_stored_20965, _G_stored_20980, _frontier_20848, _frontier_alt_20859, _unvisited_alt_20875, _unvisited_in_dense_20878, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_20848_est_20952, __frontier_20848_use_dense_20943)
                ___frontier_20848_alt_20923_size_20944 = glam_release!(___frontier_20848_alt_20923_size_20944, glam_args)
                ___frontier_20848_alt_20923_size_20945 = glam_release!(___frontier_20848_alt_20923_size_20945, glam_args)
                __frontier_20848_est_20952 = glam_release!(__frontier_20848_est_20952, glam_args)
                __frontier_alt_20859_size_20946 = glam_release!(__frontier_alt_20859_size_20946, glam_args)
                __frontier_alt_20859_size_20948 = glam_release!(__frontier_alt_20859_size_20948, glam_args)
                __unvisited_alt_20875_size_20947 = glam_release!(__unvisited_alt_20875_size_20947, glam_args)
                __unvisited_alt_20875_stored_20951 = glam_release!(__unvisited_alt_20875_stored_20951, glam_args)
                _G_size_20949 = glam_release!(_G_size_20949, glam_args)
                if __frontier_20848_use_dense_20943[]
                    ___frontier_20848_alt_20923_nnz_count_20927 = glam_release!(___frontier_20848_alt_20923_nnz_count_20927, glam_args)
                    __frontier_20848_alt_20923 = glam_release!(__frontier_20848_alt_20923, glam_args)
                    __frontier_20848_alt_20923 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_frontier_alt_20859, 0), finch_size(G, 1), ))
                    ___frontier_20848_alt_20923_nnz_count_20927 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    ____frontier_20848_alt_20923_nnz_count_20927_local_22797 = Finch.Scalar{0, Int64}(0)
                    (__frontier_20848_alt_20923, _G_stored_20935, _G_stored_20950, _G_stored_20965, _G_stored_20980, _frontier_20848, _frontier_alt_20859, _unvisited_alt_20875, _unvisited_in_dense_20878, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ___frontier_20848_alt_20923_nnz_count_20927, ) = kernel_adc8148555ad466aaeb7e518585b3492(_frontier_alt_20859, G, _unvisited_alt_20875, _G_stored_20935, _G_stored_20950, _G_stored_20965, _G_stored_20980, _frontier_20848, _unvisited_in_dense_20878, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_20848_alt_20923, ___frontier_20848_alt_20923_nnz_count_20927, ____frontier_20848_alt_20923_nnz_count_20927_local_22797, finch_size(_frontier_alt_20859, 0), finch_size(_frontier_alt_20859, 1), finch_size(G, 1))
                    ____frontier_20848_alt_20923_nnz_count_20927_local_22797 = glam_release!(____frontier_20848_alt_20923_nnz_count_20927_local_22797, glam_args)
                    __frontier_20848_use_dense_20943 = glam_release!(__frontier_20848_use_dense_20943, glam_args)
                    ___frontier_20848_alt_20923_stored_20953 = glam_nnz(__frontier_20848_alt_20923, ___frontier_20848_alt_20923_nnz_count_20927, 0)
                    ___frontier_20848_alt_20923_stored_20954 = glam_nnz(__frontier_20848_alt_20923, ___frontier_20848_alt_20923_nnz_count_20927, 1)
                    ___frontier_20848_alt_20923_size_20955 = glam_size(__frontier_20848_alt_20923, 0)
                    ___frontier_20848_alt_20923_size_20956 = glam_size(__frontier_20848_alt_20923, 1)
                    __frontier_20848_use_dense_20943 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __frontier_20848_to_sparse_20957 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__frontier_20848_alt_20923, __frontier_20848_to_sparse_20957, __frontier_20848_use_dense_20943, _G_stored_20935, _G_stored_20950, _G_stored_20965, _G_stored_20980, _frontier_20848, _frontier_alt_20859, _unvisited_alt_20875, _unvisited_in_dense_20878, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_87ca1e6719ee4f53a93e82ea65638cb4(___frontier_20848_alt_20923_stored_20953, ___frontier_20848_alt_20923_stored_20954, ___frontier_20848_alt_20923_size_20955, ___frontier_20848_alt_20923_size_20956, __frontier_20848_alt_20923, _G_stored_20935, _G_stored_20950, _G_stored_20965, _G_stored_20980, _frontier_20848, _frontier_alt_20859, _unvisited_alt_20875, _unvisited_in_dense_20878, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_20848_use_dense_20943, __frontier_20848_to_sparse_20957)
                    ___frontier_20848_alt_20923_size_20955 = glam_release!(___frontier_20848_alt_20923_size_20955, glam_args)
                    ___frontier_20848_alt_20923_size_20956 = glam_release!(___frontier_20848_alt_20923_size_20956, glam_args)
                    ___frontier_20848_alt_20923_stored_20953 = glam_release!(___frontier_20848_alt_20923_stored_20953, glam_args)
                    ___frontier_20848_alt_20923_stored_20954 = glam_release!(___frontier_20848_alt_20923_stored_20954, glam_args)
                    if __frontier_20848_to_sparse_20957[]
                        __frontier_20848_to_sparse_20957 = glam_release!(__frontier_20848_to_sparse_20957, glam_args)
                        _frontier_20848 = glam_release!(_frontier_20848, glam_args)
                        _frontier_20848 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_20848_alt_20923, 0), finch_size(__frontier_20848_alt_20923, 1), ))
                        (__frontier_20848_alt_20923, __frontier_20848_use_dense_20943, _G_stored_20935, _G_stored_20950, _G_stored_20965, _G_stored_20980, _frontier_20848, _frontier_alt_20859, _unvisited_alt_20875, _unvisited_in_dense_20878, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_64a4c91c32ca40d1b574eca15cd9d4ca(__frontier_20848_alt_20923, __frontier_20848_use_dense_20943, _G_stored_20935, _G_stored_20950, _G_stored_20965, _G_stored_20980, _frontier_alt_20859, _unvisited_alt_20875, _unvisited_in_dense_20878, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_20848, finch_size(__frontier_20848_alt_20923, 0), finch_size(__frontier_20848_alt_20923, 1))
                    else
                        __frontier_20848_to_sparse_20957 = glam_release!(__frontier_20848_to_sparse_20957, glam_args)
                    end
                else
                    _frontier_20848 = glam_release!(_frontier_20848, glam_args)
                    _frontier_20848 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_frontier_alt_20859, 0), finch_size(G, 1), ))
                    (__frontier_20848_alt_20923, __frontier_20848_use_dense_20943, _G_stored_20935, _G_stored_20950, _G_stored_20965, _G_stored_20980, _frontier_20848, _frontier_alt_20859, _unvisited_alt_20875, _unvisited_in_dense_20878, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_6f0f29743346498b911623811466fb87(_frontier_alt_20859, G, _unvisited_alt_20875, __frontier_20848_alt_20923, __frontier_20848_use_dense_20943, _G_stored_20935, _G_stored_20950, _G_stored_20965, _G_stored_20980, _unvisited_in_dense_20878, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_20848, finch_size(_frontier_alt_20859, 0), finch_size(_frontier_alt_20859, 1), finch_size(G, 1))
                end
                __frontier_20848_in_dense_20926 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_20848_alt_20923, __frontier_20848_in_dense_20926, _G_stored_20935, _G_stored_20950, _G_stored_20965, _G_stored_20980, _frontier_20848, _frontier_alt_20859, _unvisited_alt_20875, _unvisited_in_dense_20878, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_d78e8b07d5f44ae1b1e5bccd4e0306dc(__frontier_20848_use_dense_20943, __frontier_20848_alt_20923, _G_stored_20935, _G_stored_20950, _G_stored_20965, _G_stored_20980, _frontier_20848, _frontier_alt_20859, _unvisited_alt_20875, _unvisited_in_dense_20878, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_20848_in_dense_20926)
                __frontier_20848_use_dense_20943 = glam_release!(__frontier_20848_use_dense_20943, glam_args)
            end
        else
            _frontier_in_dense_20862 = glam_release!(_frontier_in_dense_20862, glam_args)
            _init_arg_20855 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            __init_arg_20855_local_21454 = Finch.Scalar{0, Int64}(0)
            (__frontier_20848_alt_20923, _G_stored_20935, _G_stored_20950, _G_stored_20965, _G_stored_20980, _frontier_20848, _frontier_alt_20859, _unvisited_alt_20875, _unvisited_in_dense_20878, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_bb7a9732316f4fe08d13dc0dc4c6984c(paths, frontier, d, H, __frontier_20848_alt_20923, _G_stored_20935, _G_stored_20950, _G_stored_20965, _G_stored_20980, _frontier_20848, _frontier_alt_20859, _unvisited_alt_20875, _unvisited_in_dense_20878, G, W, bc_update, nS0, unvisited, upd, _init_arg_20855, __init_arg_20855_local_21454, finch_size(paths, 0), finch_size(paths, 1))
            __init_arg_20855_local_21454 = glam_release!(__init_arg_20855_local_21454, glam_args)
            _init_arg_20855 = glam_release!(_init_arg_20855, glam_args)
            if _unvisited_in_dense_20878[]
                _unvisited_in_dense_20878 = glam_release!(_unvisited_in_dense_20878, glam_args)
                _unvisited_size_20902 = glam_size(unvisited, 0)
                _unvisited_size_20903 = glam_size(unvisited, 1)
                _unvisited_stored_20904 = glam_nnz(unvisited, _unvisited_nnz_count_20879, 0)
                _unvisited_stored_20905 = glam_nnz(unvisited, _unvisited_nnz_count_20879, 1)
                _unvisited_est_20906 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _unvisited_use_dense_20901 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_20848_alt_20923, _G_stored_20935, _G_stored_20950, _G_stored_20965, _G_stored_20980, _frontier_20848, _frontier_alt_20859, _unvisited_alt_20875, _unvisited_use_dense_20901, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_75c5e892c0f545e585e71692d00351e5(_unvisited_stored_20904, _unvisited_stored_20905, _unvisited_size_20902, _unvisited_size_20903, __frontier_20848_alt_20923, _G_stored_20935, _G_stored_20950, _G_stored_20965, _G_stored_20980, _frontier_20848, _frontier_alt_20859, _unvisited_alt_20875, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_est_20906, _unvisited_use_dense_20901)
                _unvisited_est_20906 = glam_release!(_unvisited_est_20906, glam_args)
                _unvisited_size_20902 = glam_release!(_unvisited_size_20902, glam_args)
                _unvisited_size_20903 = glam_release!(_unvisited_size_20903, glam_args)
                _unvisited_stored_20904 = glam_release!(_unvisited_stored_20904, glam_args)
                _unvisited_stored_20905 = glam_release!(_unvisited_stored_20905, glam_args)
                if _unvisited_use_dense_20901[]
                    _unvisited_nnz_delta_23215 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    __unvisited_nnz_delta_23215_local_23285 = Finch.Scalar{0, Int64}(0)
                    (__frontier_20848_alt_20923, _G_stored_20935, _G_stored_20950, _G_stored_20965, _G_stored_20980, _frontier_20848, _frontier_alt_20859, _unvisited_alt_20875, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_nnz_count_20879, ) = kernel_2f3e82f886d9441f99448b9e22a94baf(unvisited, frontier, __frontier_20848_alt_20923, _G_stored_20935, _G_stored_20950, _G_stored_20965, _G_stored_20980, _frontier_20848, _frontier_alt_20859, _unvisited_alt_20875, G, H, W, bc_update, d, nS0, paths, upd, _unvisited_nnz_count_20879, _unvisited_nnz_delta_23215, __unvisited_nnz_delta_23215_local_23285, finch_size(unvisited, 0), finch_size(unvisited, 1))
                    __unvisited_nnz_delta_23215_local_23285 = glam_release!(__unvisited_nnz_delta_23215_local_23285, glam_args)
                    _unvisited_nnz_delta_23215 = glam_release!(_unvisited_nnz_delta_23215, glam_args)
                    _unvisited_use_dense_20901 = glam_release!(_unvisited_use_dense_20901, glam_args)
                    _unvisited_stored_20907 = glam_nnz(unvisited, _unvisited_nnz_count_20879, 0)
                    _unvisited_stored_20908 = glam_nnz(unvisited, _unvisited_nnz_count_20879, 1)
                    _unvisited_size_20909 = glam_size(unvisited, 0)
                    _unvisited_size_20910 = glam_size(unvisited, 1)
                    _unvisited_use_dense_20901 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _unvisited_to_sparse_20911 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__frontier_20848_alt_20923, _G_stored_20935, _G_stored_20950, _G_stored_20965, _G_stored_20980, _frontier_20848, _frontier_alt_20859, _unvisited_alt_20875, _unvisited_to_sparse_20911, _unvisited_use_dense_20901, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_6213a180d8af4ac0bbc2780e48e622db(_unvisited_stored_20907, _unvisited_stored_20908, _unvisited_size_20909, _unvisited_size_20910, __frontier_20848_alt_20923, _G_stored_20935, _G_stored_20950, _G_stored_20965, _G_stored_20980, _frontier_20848, _frontier_alt_20859, _unvisited_alt_20875, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_use_dense_20901, _unvisited_to_sparse_20911)
                    _unvisited_size_20909 = glam_release!(_unvisited_size_20909, glam_args)
                    _unvisited_size_20910 = glam_release!(_unvisited_size_20910, glam_args)
                    _unvisited_stored_20907 = glam_release!(_unvisited_stored_20907, glam_args)
                    _unvisited_stored_20908 = glam_release!(_unvisited_stored_20908, glam_args)
                    if _unvisited_to_sparse_20911[]
                        _unvisited_to_sparse_20911 = glam_release!(_unvisited_to_sparse_20911, glam_args)
                        _unvisited_alt_20875 = glam_release!(_unvisited_alt_20875, glam_args)
                        _unvisited_alt_20875 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(unvisited, 0), finch_size(unvisited, 1), ))
                        (__frontier_20848_alt_20923, _G_stored_20935, _G_stored_20950, _G_stored_20965, _G_stored_20980, _frontier_20848, _frontier_alt_20859, _unvisited_alt_20875, _unvisited_use_dense_20901, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_aba9839149e14575bcbbf0d1353cf4f1(unvisited, __frontier_20848_alt_20923, _G_stored_20935, _G_stored_20950, _G_stored_20965, _G_stored_20980, _frontier_20848, _frontier_alt_20859, _unvisited_use_dense_20901, G, H, W, bc_update, d, frontier, nS0, paths, upd, _unvisited_alt_20875, finch_size(unvisited, 0), finch_size(unvisited, 1))
                    else
                        _unvisited_to_sparse_20911 = glam_release!(_unvisited_to_sparse_20911, glam_args)
                    end
                else
                    _unvisited_alt_20875 = glam_release!(_unvisited_alt_20875, glam_args)
                    _unvisited_alt_20875 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(unvisited, 0), finch_size(unvisited, 1), ))
                    (__frontier_20848_alt_20923, _G_stored_20935, _G_stored_20950, _G_stored_20965, _G_stored_20980, _frontier_20848, _frontier_alt_20859, _unvisited_alt_20875, _unvisited_use_dense_20901, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_171e907ad84c47c38dfc54ce0e1da3ef(unvisited, frontier, __frontier_20848_alt_20923, _G_stored_20935, _G_stored_20950, _G_stored_20965, _G_stored_20980, _frontier_20848, _frontier_alt_20859, _unvisited_use_dense_20901, G, H, W, bc_update, d, nS0, paths, upd, _unvisited_alt_20875, finch_size(unvisited, 0), finch_size(unvisited, 1))
                end
            else
                _unvisited_in_dense_20878 = glam_release!(_unvisited_in_dense_20878, glam_args)
                _unvisited_size_20912 = glam_size(unvisited, 0)
                _unvisited_size_20913 = glam_size(unvisited, 1)
                __unvisited_alt_20875_stored_20914 = glam_dimension_size(_unvisited_alt_20875, 0)
                __unvisited_alt_20875_stored_20915 = glam_dimension_size(_unvisited_alt_20875, 1)
                _unvisited_est_20916 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _unvisited_use_dense_20901 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_20848_alt_20923, _G_stored_20935, _G_stored_20950, _G_stored_20965, _G_stored_20980, _frontier_20848, _frontier_alt_20859, _unvisited_alt_20875, _unvisited_use_dense_20901, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_75c5e892c0f545e585e71692d00351e5(__unvisited_alt_20875_stored_20914, __unvisited_alt_20875_stored_20915, _unvisited_size_20912, _unvisited_size_20913, __frontier_20848_alt_20923, _G_stored_20935, _G_stored_20950, _G_stored_20965, _G_stored_20980, _frontier_20848, _frontier_alt_20859, _unvisited_alt_20875, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_est_20916, _unvisited_use_dense_20901)
                __unvisited_alt_20875_stored_20914 = glam_release!(__unvisited_alt_20875_stored_20914, glam_args)
                __unvisited_alt_20875_stored_20915 = glam_release!(__unvisited_alt_20875_stored_20915, glam_args)
                _unvisited_est_20916 = glam_release!(_unvisited_est_20916, glam_args)
                _unvisited_size_20912 = glam_release!(_unvisited_size_20912, glam_args)
                _unvisited_size_20913 = glam_release!(_unvisited_size_20913, glam_args)
                if _unvisited_use_dense_20901[]
                    _unvisited_nnz_count_20879 = glam_release!(_unvisited_nnz_count_20879, glam_args)
                    unvisited = glam_release!(unvisited, glam_args)
                    unvisited = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_unvisited_alt_20875, 0), finch_size(_unvisited_alt_20875, 1), ))
                    _unvisited_nnz_count_20879 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    __unvisited_nnz_count_20879_local_23629 = Finch.Scalar{0, Int64}(0)
                    (__frontier_20848_alt_20923, _G_stored_20935, _G_stored_20950, _G_stored_20965, _G_stored_20980, _frontier_20848, _frontier_alt_20859, _unvisited_alt_20875, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_nnz_count_20879, ) = kernel_23479fa7d36743d9acf725fc5a791271(_unvisited_alt_20875, frontier, __frontier_20848_alt_20923, _G_stored_20935, _G_stored_20950, _G_stored_20965, _G_stored_20980, _frontier_20848, _frontier_alt_20859, G, H, W, bc_update, d, nS0, paths, upd, unvisited, _unvisited_nnz_count_20879, __unvisited_nnz_count_20879_local_23629, finch_size(_unvisited_alt_20875, 0), finch_size(_unvisited_alt_20875, 1))
                    __unvisited_nnz_count_20879_local_23629 = glam_release!(__unvisited_nnz_count_20879_local_23629, glam_args)
                    _unvisited_use_dense_20901 = glam_release!(_unvisited_use_dense_20901, glam_args)
                    _unvisited_stored_20917 = glam_nnz(unvisited, _unvisited_nnz_count_20879, 0)
                    _unvisited_stored_20918 = glam_nnz(unvisited, _unvisited_nnz_count_20879, 1)
                    _unvisited_size_20919 = glam_size(unvisited, 0)
                    _unvisited_size_20920 = glam_size(unvisited, 1)
                    _unvisited_use_dense_20901 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _unvisited_to_sparse_20921 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__frontier_20848_alt_20923, _G_stored_20935, _G_stored_20950, _G_stored_20965, _G_stored_20980, _frontier_20848, _frontier_alt_20859, _unvisited_alt_20875, _unvisited_to_sparse_20921, _unvisited_use_dense_20901, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_6213a180d8af4ac0bbc2780e48e622db(_unvisited_stored_20917, _unvisited_stored_20918, _unvisited_size_20919, _unvisited_size_20920, __frontier_20848_alt_20923, _G_stored_20935, _G_stored_20950, _G_stored_20965, _G_stored_20980, _frontier_20848, _frontier_alt_20859, _unvisited_alt_20875, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_use_dense_20901, _unvisited_to_sparse_20921)
                    _unvisited_size_20919 = glam_release!(_unvisited_size_20919, glam_args)
                    _unvisited_size_20920 = glam_release!(_unvisited_size_20920, glam_args)
                    _unvisited_stored_20917 = glam_release!(_unvisited_stored_20917, glam_args)
                    _unvisited_stored_20918 = glam_release!(_unvisited_stored_20918, glam_args)
                    if _unvisited_to_sparse_20921[]
                        _unvisited_to_sparse_20921 = glam_release!(_unvisited_to_sparse_20921, glam_args)
                        _unvisited_alt_20875 = glam_release!(_unvisited_alt_20875, glam_args)
                        _unvisited_alt_20875 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(unvisited, 0), finch_size(unvisited, 1), ))
                        (__frontier_20848_alt_20923, _G_stored_20935, _G_stored_20950, _G_stored_20965, _G_stored_20980, _frontier_20848, _frontier_alt_20859, _unvisited_alt_20875, _unvisited_use_dense_20901, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_aba9839149e14575bcbbf0d1353cf4f1(unvisited, __frontier_20848_alt_20923, _G_stored_20935, _G_stored_20950, _G_stored_20965, _G_stored_20980, _frontier_20848, _frontier_alt_20859, _unvisited_use_dense_20901, G, H, W, bc_update, d, frontier, nS0, paths, upd, _unvisited_alt_20875, finch_size(unvisited, 0), finch_size(unvisited, 1))
                    else
                        _unvisited_to_sparse_20921 = glam_release!(_unvisited_to_sparse_20921, glam_args)
                    end
                else
                    (__frontier_20848_alt_20923, _G_stored_20935, _G_stored_20950, _G_stored_20965, _G_stored_20980, _frontier_20848, _frontier_alt_20859, _unvisited_alt_20875, _unvisited_use_dense_20901, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_797c199b3b6549468921f20be7f24909(_unvisited_alt_20875, frontier, __frontier_20848_alt_20923, _G_stored_20935, _G_stored_20950, _G_stored_20965, _G_stored_20980, _frontier_20848, _frontier_alt_20859, _unvisited_use_dense_20901, G, H, W, bc_update, d, nS0, paths, unvisited, upd, finch_size(_unvisited_alt_20875, 0), finch_size(_unvisited_alt_20875, 1))
                end
            end
            _unvisited_in_dense_20878 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__frontier_20848_alt_20923, _G_stored_20935, _G_stored_20950, _G_stored_20965, _G_stored_20980, _frontier_20848, _frontier_alt_20859, _unvisited_alt_20875, _unvisited_in_dense_20878, _unvisited_use_dense_20901, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_21d8c44e4ebc4d4fbf8b3010e61661c3(_unvisited_use_dense_20901, __frontier_20848_alt_20923, _G_stored_20935, _G_stored_20950, _G_stored_20965, _G_stored_20980, _frontier_20848, _frontier_alt_20859, _unvisited_alt_20875, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_in_dense_20878)
            if _unvisited_use_dense_20901[]
                _unvisited_use_dense_20901 = glam_release!(_unvisited_use_dense_20901, glam_args)
                ___frontier_20848_alt_20923_size_20959 = glam_size(__frontier_20848_alt_20923, 0)
                ___frontier_20848_alt_20923_size_20960 = glam_size(__frontier_20848_alt_20923, 1)
                _frontier_stored_20961 = glam_dimension_size(frontier, 0)
                _unvisited_stored_20962 = glam_nnz(unvisited, _unvisited_nnz_count_20879, 0)
                _frontier_stored_20963 = glam_dimension_size(frontier, 1)
                _G_size_20964 = glam_size(G, 0)
                _unvisited_stored_20966 = glam_nnz(unvisited, _unvisited_nnz_count_20879, 1)
                __frontier_20848_est_20967 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                __frontier_20848_use_dense_20958 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_20848_alt_20923, __frontier_20848_use_dense_20958, _G_stored_20935, _G_stored_20950, _G_stored_20965, _G_stored_20980, _frontier_20848, _frontier_alt_20859, _unvisited_alt_20875, _unvisited_in_dense_20878, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_7e69a371d1484d95bd411d522732534f(_frontier_stored_20961, _unvisited_stored_20962, _frontier_stored_20963, _G_size_20964, _G_stored_20965, _unvisited_stored_20966, ___frontier_20848_alt_20923_size_20959, ___frontier_20848_alt_20923_size_20960, __frontier_20848_alt_20923, _G_stored_20935, _G_stored_20950, _G_stored_20980, _frontier_20848, _frontier_alt_20859, _unvisited_alt_20875, _unvisited_in_dense_20878, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_20848_est_20967, __frontier_20848_use_dense_20958)
                ___frontier_20848_alt_20923_size_20959 = glam_release!(___frontier_20848_alt_20923_size_20959, glam_args)
                ___frontier_20848_alt_20923_size_20960 = glam_release!(___frontier_20848_alt_20923_size_20960, glam_args)
                __frontier_20848_est_20967 = glam_release!(__frontier_20848_est_20967, glam_args)
                _G_size_20964 = glam_release!(_G_size_20964, glam_args)
                _frontier_stored_20961 = glam_release!(_frontier_stored_20961, glam_args)
                _frontier_stored_20963 = glam_release!(_frontier_stored_20963, glam_args)
                _unvisited_stored_20962 = glam_release!(_unvisited_stored_20962, glam_args)
                _unvisited_stored_20966 = glam_release!(_unvisited_stored_20966, glam_args)
                if __frontier_20848_use_dense_20958[]
                    ___frontier_20848_alt_20923_nnz_count_20927 = glam_release!(___frontier_20848_alt_20923_nnz_count_20927, glam_args)
                    __frontier_20848_alt_20923 = glam_release!(__frontier_20848_alt_20923, glam_args)
                    __frontier_20848_alt_20923 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(frontier, 0), finch_size(G, 1), ))
                    ___frontier_20848_alt_20923_nnz_count_20927 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    ____frontier_20848_alt_20923_nnz_count_20927_local_23986 = Finch.Scalar{0, Int64}(0)
                    (__frontier_20848_alt_20923, _G_stored_20935, _G_stored_20950, _G_stored_20965, _G_stored_20980, _frontier_20848, _frontier_alt_20859, _unvisited_alt_20875, _unvisited_in_dense_20878, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ___frontier_20848_alt_20923_nnz_count_20927, ) = kernel_ddc302c927c4412885707bf3da41a7d4(frontier, G, unvisited, _G_stored_20935, _G_stored_20950, _G_stored_20965, _G_stored_20980, _frontier_20848, _frontier_alt_20859, _unvisited_alt_20875, _unvisited_in_dense_20878, H, W, bc_update, d, nS0, paths, upd, __frontier_20848_alt_20923, ___frontier_20848_alt_20923_nnz_count_20927, ____frontier_20848_alt_20923_nnz_count_20927_local_23986, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(G, 1))
                    ____frontier_20848_alt_20923_nnz_count_20927_local_23986 = glam_release!(____frontier_20848_alt_20923_nnz_count_20927_local_23986, glam_args)
                    __frontier_20848_use_dense_20958 = glam_release!(__frontier_20848_use_dense_20958, glam_args)
                    ___frontier_20848_alt_20923_stored_20968 = glam_nnz(__frontier_20848_alt_20923, ___frontier_20848_alt_20923_nnz_count_20927, 0)
                    ___frontier_20848_alt_20923_stored_20969 = glam_nnz(__frontier_20848_alt_20923, ___frontier_20848_alt_20923_nnz_count_20927, 1)
                    ___frontier_20848_alt_20923_size_20970 = glam_size(__frontier_20848_alt_20923, 0)
                    ___frontier_20848_alt_20923_size_20971 = glam_size(__frontier_20848_alt_20923, 1)
                    __frontier_20848_use_dense_20958 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __frontier_20848_to_sparse_20972 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__frontier_20848_alt_20923, __frontier_20848_to_sparse_20972, __frontier_20848_use_dense_20958, _G_stored_20935, _G_stored_20950, _G_stored_20965, _G_stored_20980, _frontier_20848, _frontier_alt_20859, _unvisited_alt_20875, _unvisited_in_dense_20878, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_87ca1e6719ee4f53a93e82ea65638cb4(___frontier_20848_alt_20923_stored_20968, ___frontier_20848_alt_20923_stored_20969, ___frontier_20848_alt_20923_size_20970, ___frontier_20848_alt_20923_size_20971, __frontier_20848_alt_20923, _G_stored_20935, _G_stored_20950, _G_stored_20965, _G_stored_20980, _frontier_20848, _frontier_alt_20859, _unvisited_alt_20875, _unvisited_in_dense_20878, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_20848_use_dense_20958, __frontier_20848_to_sparse_20972)
                    ___frontier_20848_alt_20923_size_20970 = glam_release!(___frontier_20848_alt_20923_size_20970, glam_args)
                    ___frontier_20848_alt_20923_size_20971 = glam_release!(___frontier_20848_alt_20923_size_20971, glam_args)
                    ___frontier_20848_alt_20923_stored_20968 = glam_release!(___frontier_20848_alt_20923_stored_20968, glam_args)
                    ___frontier_20848_alt_20923_stored_20969 = glam_release!(___frontier_20848_alt_20923_stored_20969, glam_args)
                    if __frontier_20848_to_sparse_20972[]
                        __frontier_20848_to_sparse_20972 = glam_release!(__frontier_20848_to_sparse_20972, glam_args)
                        _frontier_20848 = glam_release!(_frontier_20848, glam_args)
                        _frontier_20848 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_20848_alt_20923, 0), finch_size(__frontier_20848_alt_20923, 1), ))
                        (__frontier_20848_alt_20923, __frontier_20848_use_dense_20958, _G_stored_20935, _G_stored_20950, _G_stored_20965, _G_stored_20980, _frontier_20848, _frontier_alt_20859, _unvisited_alt_20875, _unvisited_in_dense_20878, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_64a4c91c32ca40d1b574eca15cd9d4ca(__frontier_20848_alt_20923, __frontier_20848_use_dense_20958, _G_stored_20935, _G_stored_20950, _G_stored_20965, _G_stored_20980, _frontier_alt_20859, _unvisited_alt_20875, _unvisited_in_dense_20878, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_20848, finch_size(__frontier_20848_alt_20923, 0), finch_size(__frontier_20848_alt_20923, 1))
                    else
                        __frontier_20848_to_sparse_20972 = glam_release!(__frontier_20848_to_sparse_20972, glam_args)
                    end
                else
                    _frontier_20848 = glam_release!(_frontier_20848, glam_args)
                    _frontier_20848 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(frontier, 0), finch_size(G, 1), ))
                    (__frontier_20848_alt_20923, __frontier_20848_use_dense_20958, _G_stored_20935, _G_stored_20950, _G_stored_20965, _G_stored_20980, _frontier_20848, _frontier_alt_20859, _unvisited_alt_20875, _unvisited_in_dense_20878, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_c221ead4a41241fbba5be5f28dd4c901(frontier, G, unvisited, __frontier_20848_alt_20923, __frontier_20848_use_dense_20958, _G_stored_20935, _G_stored_20950, _G_stored_20965, _G_stored_20980, _frontier_alt_20859, _unvisited_alt_20875, _unvisited_in_dense_20878, H, W, bc_update, d, nS0, paths, upd, _frontier_20848, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(G, 1))
                end
                __frontier_20848_in_dense_20926 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_20848_alt_20923, __frontier_20848_in_dense_20926, _G_stored_20935, _G_stored_20950, _G_stored_20965, _G_stored_20980, _frontier_20848, _frontier_alt_20859, _unvisited_alt_20875, _unvisited_in_dense_20878, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_d78e8b07d5f44ae1b1e5bccd4e0306dc(__frontier_20848_use_dense_20958, __frontier_20848_alt_20923, _G_stored_20935, _G_stored_20950, _G_stored_20965, _G_stored_20980, _frontier_20848, _frontier_alt_20859, _unvisited_alt_20875, _unvisited_in_dense_20878, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_20848_in_dense_20926)
                __frontier_20848_use_dense_20958 = glam_release!(__frontier_20848_use_dense_20958, glam_args)
            else
                _unvisited_use_dense_20901 = glam_release!(_unvisited_use_dense_20901, glam_args)
                ___frontier_20848_alt_20923_size_20974 = glam_size(__frontier_20848_alt_20923, 0)
                ___frontier_20848_alt_20923_size_20975 = glam_size(__frontier_20848_alt_20923, 1)
                _frontier_stored_20976 = glam_dimension_size(frontier, 0)
                __unvisited_alt_20875_size_20977 = glam_size(_unvisited_alt_20875, 0)
                _frontier_stored_20978 = glam_dimension_size(frontier, 1)
                _G_size_20979 = glam_size(G, 0)
                __unvisited_alt_20875_stored_20981 = glam_dimension_size(_unvisited_alt_20875, 1)
                __frontier_20848_est_20982 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                __frontier_20848_use_dense_20973 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_20848_alt_20923, __frontier_20848_use_dense_20973, _G_stored_20935, _G_stored_20950, _G_stored_20965, _G_stored_20980, _frontier_20848, _frontier_alt_20859, _unvisited_alt_20875, _unvisited_in_dense_20878, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_5b9c8caa9cf0462eb4a8c63acd8349d1(_frontier_stored_20976, __unvisited_alt_20875_size_20977, _frontier_stored_20978, _G_size_20979, _G_stored_20980, __unvisited_alt_20875_stored_20981, ___frontier_20848_alt_20923_size_20974, ___frontier_20848_alt_20923_size_20975, __frontier_20848_alt_20923, _G_stored_20935, _G_stored_20950, _G_stored_20965, _frontier_20848, _frontier_alt_20859, _unvisited_alt_20875, _unvisited_in_dense_20878, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_20848_est_20982, __frontier_20848_use_dense_20973)
                ___frontier_20848_alt_20923_size_20974 = glam_release!(___frontier_20848_alt_20923_size_20974, glam_args)
                ___frontier_20848_alt_20923_size_20975 = glam_release!(___frontier_20848_alt_20923_size_20975, glam_args)
                __frontier_20848_est_20982 = glam_release!(__frontier_20848_est_20982, glam_args)
                __unvisited_alt_20875_size_20977 = glam_release!(__unvisited_alt_20875_size_20977, glam_args)
                __unvisited_alt_20875_stored_20981 = glam_release!(__unvisited_alt_20875_stored_20981, glam_args)
                _G_size_20979 = glam_release!(_G_size_20979, glam_args)
                _frontier_stored_20976 = glam_release!(_frontier_stored_20976, glam_args)
                _frontier_stored_20978 = glam_release!(_frontier_stored_20978, glam_args)
                if __frontier_20848_use_dense_20973[]
                    ___frontier_20848_alt_20923_nnz_count_20927 = glam_release!(___frontier_20848_alt_20923_nnz_count_20927, glam_args)
                    __frontier_20848_alt_20923 = glam_release!(__frontier_20848_alt_20923, glam_args)
                    __frontier_20848_alt_20923 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(frontier, 0), finch_size(G, 1), ))
                    ___frontier_20848_alt_20923_nnz_count_20927 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    ____frontier_20848_alt_20923_nnz_count_20927_local_24417 = Finch.Scalar{0, Int64}(0)
                    (__frontier_20848_alt_20923, _G_stored_20935, _G_stored_20950, _G_stored_20965, _G_stored_20980, _frontier_20848, _frontier_alt_20859, _unvisited_alt_20875, _unvisited_in_dense_20878, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ___frontier_20848_alt_20923_nnz_count_20927, ) = kernel_de6a7178a16b4c1c89d0b2a420480a1f(frontier, G, _unvisited_alt_20875, _G_stored_20935, _G_stored_20950, _G_stored_20965, _G_stored_20980, _frontier_20848, _frontier_alt_20859, _unvisited_in_dense_20878, H, W, bc_update, d, nS0, paths, unvisited, upd, __frontier_20848_alt_20923, ___frontier_20848_alt_20923_nnz_count_20927, ____frontier_20848_alt_20923_nnz_count_20927_local_24417, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(G, 1))
                    ____frontier_20848_alt_20923_nnz_count_20927_local_24417 = glam_release!(____frontier_20848_alt_20923_nnz_count_20927_local_24417, glam_args)
                    __frontier_20848_use_dense_20973 = glam_release!(__frontier_20848_use_dense_20973, glam_args)
                    ___frontier_20848_alt_20923_stored_20983 = glam_nnz(__frontier_20848_alt_20923, ___frontier_20848_alt_20923_nnz_count_20927, 0)
                    ___frontier_20848_alt_20923_stored_20984 = glam_nnz(__frontier_20848_alt_20923, ___frontier_20848_alt_20923_nnz_count_20927, 1)
                    ___frontier_20848_alt_20923_size_20985 = glam_size(__frontier_20848_alt_20923, 0)
                    ___frontier_20848_alt_20923_size_20986 = glam_size(__frontier_20848_alt_20923, 1)
                    __frontier_20848_use_dense_20973 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __frontier_20848_to_sparse_20987 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__frontier_20848_alt_20923, __frontier_20848_to_sparse_20987, __frontier_20848_use_dense_20973, _G_stored_20935, _G_stored_20950, _G_stored_20965, _G_stored_20980, _frontier_20848, _frontier_alt_20859, _unvisited_alt_20875, _unvisited_in_dense_20878, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_87ca1e6719ee4f53a93e82ea65638cb4(___frontier_20848_alt_20923_stored_20983, ___frontier_20848_alt_20923_stored_20984, ___frontier_20848_alt_20923_size_20985, ___frontier_20848_alt_20923_size_20986, __frontier_20848_alt_20923, _G_stored_20935, _G_stored_20950, _G_stored_20965, _G_stored_20980, _frontier_20848, _frontier_alt_20859, _unvisited_alt_20875, _unvisited_in_dense_20878, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_20848_use_dense_20973, __frontier_20848_to_sparse_20987)
                    ___frontier_20848_alt_20923_size_20985 = glam_release!(___frontier_20848_alt_20923_size_20985, glam_args)
                    ___frontier_20848_alt_20923_size_20986 = glam_release!(___frontier_20848_alt_20923_size_20986, glam_args)
                    ___frontier_20848_alt_20923_stored_20983 = glam_release!(___frontier_20848_alt_20923_stored_20983, glam_args)
                    ___frontier_20848_alt_20923_stored_20984 = glam_release!(___frontier_20848_alt_20923_stored_20984, glam_args)
                    if __frontier_20848_to_sparse_20987[]
                        __frontier_20848_to_sparse_20987 = glam_release!(__frontier_20848_to_sparse_20987, glam_args)
                        _frontier_20848 = glam_release!(_frontier_20848, glam_args)
                        _frontier_20848 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_20848_alt_20923, 0), finch_size(__frontier_20848_alt_20923, 1), ))
                        (__frontier_20848_alt_20923, __frontier_20848_use_dense_20973, _G_stored_20935, _G_stored_20950, _G_stored_20965, _G_stored_20980, _frontier_20848, _frontier_alt_20859, _unvisited_alt_20875, _unvisited_in_dense_20878, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_64a4c91c32ca40d1b574eca15cd9d4ca(__frontier_20848_alt_20923, __frontier_20848_use_dense_20973, _G_stored_20935, _G_stored_20950, _G_stored_20965, _G_stored_20980, _frontier_alt_20859, _unvisited_alt_20875, _unvisited_in_dense_20878, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_20848, finch_size(__frontier_20848_alt_20923, 0), finch_size(__frontier_20848_alt_20923, 1))
                    else
                        __frontier_20848_to_sparse_20987 = glam_release!(__frontier_20848_to_sparse_20987, glam_args)
                    end
                else
                    _frontier_20848 = glam_release!(_frontier_20848, glam_args)
                    _frontier_20848 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(frontier, 0), finch_size(G, 1), ))
                    (__frontier_20848_alt_20923, __frontier_20848_use_dense_20973, _G_stored_20935, _G_stored_20950, _G_stored_20965, _G_stored_20980, _frontier_20848, _frontier_alt_20859, _unvisited_alt_20875, _unvisited_in_dense_20878, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_c42428a79fec490f8afdc590089710d8(frontier, G, _unvisited_alt_20875, __frontier_20848_alt_20923, __frontier_20848_use_dense_20973, _G_stored_20935, _G_stored_20950, _G_stored_20965, _G_stored_20980, _frontier_alt_20859, _unvisited_in_dense_20878, H, W, bc_update, d, nS0, paths, unvisited, upd, _frontier_20848, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(G, 1))
                end
                __frontier_20848_in_dense_20926 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_20848_alt_20923, __frontier_20848_in_dense_20926, _G_stored_20935, _G_stored_20950, _G_stored_20965, _G_stored_20980, _frontier_20848, _frontier_alt_20859, _unvisited_alt_20875, _unvisited_in_dense_20878, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_d78e8b07d5f44ae1b1e5bccd4e0306dc(__frontier_20848_use_dense_20973, __frontier_20848_alt_20923, _G_stored_20935, _G_stored_20950, _G_stored_20965, _G_stored_20980, _frontier_20848, _frontier_alt_20859, _unvisited_alt_20875, _unvisited_in_dense_20878, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_20848_in_dense_20926)
                __frontier_20848_use_dense_20973 = glam_release!(__frontier_20848_use_dense_20973, glam_args)
            end
        end
        __frontier_alt_20859_size_20865 = glam_size(_frontier_alt_20859, 0)
        __frontier_alt_20859_size_20866 = glam_size(_frontier_alt_20859, 1)
        if __frontier_20848_in_dense_20926[]
            __frontier_20848_stored_20867 = glam_nnz(__frontier_20848_alt_20923, ___frontier_20848_alt_20923_nnz_count_20927, 0)
            __frontier_20848_stored_20868 = glam_nnz(__frontier_20848_alt_20923, ___frontier_20848_alt_20923_nnz_count_20927, 1)
            _frontier_est_20869 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _frontier_use_dense_20864 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__frontier_20848_alt_20923, __frontier_20848_in_dense_20926, _G_stored_20935, _G_stored_20950, _G_stored_20965, _G_stored_20980, _frontier_20848, _frontier_alt_20859, _frontier_use_dense_20864, _unvisited_alt_20875, _unvisited_in_dense_20878, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_4dc385e15e8e4a37add151db34c4d33f(__frontier_20848_stored_20867, __frontier_20848_stored_20868, __frontier_alt_20859_size_20865, __frontier_alt_20859_size_20866, __frontier_20848_alt_20923, __frontier_20848_in_dense_20926, _G_stored_20935, _G_stored_20950, _G_stored_20965, _G_stored_20980, _frontier_20848, _frontier_alt_20859, _unvisited_alt_20875, _unvisited_in_dense_20878, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_est_20869, _frontier_use_dense_20864)
            __frontier_20848_stored_20867 = glam_release!(__frontier_20848_stored_20867, glam_args)
            __frontier_20848_stored_20868 = glam_release!(__frontier_20848_stored_20868, glam_args)
            __frontier_alt_20859_size_20865 = glam_release!(__frontier_alt_20859_size_20865, glam_args)
            __frontier_alt_20859_size_20866 = glam_release!(__frontier_alt_20859_size_20866, glam_args)
            _frontier_est_20869 = glam_release!(_frontier_est_20869, glam_args)
            if _frontier_use_dense_20864[]
                _frontier_alt_20859 = glam_release!(_frontier_alt_20859, glam_args)
                _frontier_alt_20859 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__frontier_20848_alt_20923, 0), finch_size(__frontier_20848_alt_20923, 1), ))
                __frontier_alt_20859_nnz_count_20863 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                ___frontier_alt_20859_nnz_count_20863_local_24912 = Finch.Scalar{0, Int64}(0)
                (__frontier_20848_alt_20923, __frontier_20848_in_dense_20926, _G_stored_20935, _G_stored_20950, _G_stored_20965, _G_stored_20980, _frontier_20848, _frontier_alt_20859, _unvisited_alt_20875, _unvisited_in_dense_20878, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_alt_20859_nnz_count_20863, ) = kernel_6ce810acd7444a33a7dfcf50ec01b81d(__frontier_20848_alt_20923, __frontier_20848_in_dense_20926, _G_stored_20935, _G_stored_20950, _G_stored_20965, _G_stored_20980, _frontier_20848, _unvisited_alt_20875, _unvisited_in_dense_20878, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_alt_20859, __frontier_alt_20859_nnz_count_20863, ___frontier_alt_20859_nnz_count_20863_local_24912, finch_size(__frontier_20848_alt_20923, 0), finch_size(__frontier_20848_alt_20923, 1))
                ___frontier_alt_20859_nnz_count_20863_local_24912 = glam_release!(___frontier_alt_20859_nnz_count_20863_local_24912, glam_args)
                _frontier_use_dense_20864 = glam_release!(_frontier_use_dense_20864, glam_args)
                __frontier_alt_20859_stored_20870 = glam_nnz(_frontier_alt_20859, __frontier_alt_20859_nnz_count_20863, 0)
                __frontier_alt_20859_stored_20871 = glam_nnz(_frontier_alt_20859, __frontier_alt_20859_nnz_count_20863, 1)
                __frontier_alt_20859_nnz_count_20863 = glam_release!(__frontier_alt_20859_nnz_count_20863, glam_args)
                __frontier_alt_20859_size_20872 = glam_size(_frontier_alt_20859, 0)
                __frontier_alt_20859_size_20873 = glam_size(_frontier_alt_20859, 1)
                _frontier_use_dense_20864 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _frontier_to_sparse_20874 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_20848_alt_20923, __frontier_20848_in_dense_20926, _G_stored_20935, _G_stored_20950, _G_stored_20965, _G_stored_20980, _frontier_20848, _frontier_alt_20859, _frontier_to_sparse_20874, _frontier_use_dense_20864, _unvisited_alt_20875, _unvisited_in_dense_20878, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_f48addac576b43929bb19d1ca6cc73cb(__frontier_alt_20859_stored_20870, __frontier_alt_20859_stored_20871, __frontier_alt_20859_size_20872, __frontier_alt_20859_size_20873, __frontier_20848_alt_20923, __frontier_20848_in_dense_20926, _G_stored_20935, _G_stored_20950, _G_stored_20965, _G_stored_20980, _frontier_20848, _frontier_alt_20859, _unvisited_alt_20875, _unvisited_in_dense_20878, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_use_dense_20864, _frontier_to_sparse_20874)
                __frontier_alt_20859_size_20872 = glam_release!(__frontier_alt_20859_size_20872, glam_args)
                __frontier_alt_20859_size_20873 = glam_release!(__frontier_alt_20859_size_20873, glam_args)
                __frontier_alt_20859_stored_20870 = glam_release!(__frontier_alt_20859_stored_20870, glam_args)
                __frontier_alt_20859_stored_20871 = glam_release!(__frontier_alt_20859_stored_20871, glam_args)
                if _frontier_to_sparse_20874[]
                    _frontier_to_sparse_20874 = glam_release!(_frontier_to_sparse_20874, glam_args)
                    frontier = glam_release!(frontier, glam_args)
                    frontier = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_20848_alt_20923, 0), finch_size(__frontier_20848_alt_20923, 1), ))
                    (__frontier_20848_alt_20923, __frontier_20848_in_dense_20926, _G_stored_20935, _G_stored_20950, _G_stored_20965, _G_stored_20980, _frontier_20848, _frontier_alt_20859, _frontier_use_dense_20864, _unvisited_alt_20875, _unvisited_in_dense_20878, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_be631679d7fe4c7ebab3ab34bcda9ca7(__frontier_20848_alt_20923, __frontier_20848_in_dense_20926, _G_stored_20935, _G_stored_20950, _G_stored_20965, _G_stored_20980, _frontier_20848, _frontier_alt_20859, _frontier_use_dense_20864, _unvisited_alt_20875, _unvisited_in_dense_20878, G, H, W, bc_update, d, nS0, paths, unvisited, upd, frontier, finch_size(__frontier_20848_alt_20923, 0), finch_size(__frontier_20848_alt_20923, 1))
                else
                    _frontier_to_sparse_20874 = glam_release!(_frontier_to_sparse_20874, glam_args)
                end
            else
                frontier = glam_release!(frontier, glam_args)
                frontier = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_20848_alt_20923, 0), finch_size(__frontier_20848_alt_20923, 1), ))
                (__frontier_20848_alt_20923, __frontier_20848_in_dense_20926, _G_stored_20935, _G_stored_20950, _G_stored_20965, _G_stored_20980, _frontier_20848, _frontier_alt_20859, _frontier_use_dense_20864, _unvisited_alt_20875, _unvisited_in_dense_20878, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_be631679d7fe4c7ebab3ab34bcda9ca7(__frontier_20848_alt_20923, __frontier_20848_in_dense_20926, _G_stored_20935, _G_stored_20950, _G_stored_20965, _G_stored_20980, _frontier_20848, _frontier_alt_20859, _frontier_use_dense_20864, _unvisited_alt_20875, _unvisited_in_dense_20878, G, H, W, bc_update, d, nS0, paths, unvisited, upd, frontier, finch_size(__frontier_20848_alt_20923, 0), finch_size(__frontier_20848_alt_20923, 1))
            end
        else
            __frontier_20848_stored_20867 = glam_dimension_size(_frontier_20848, 0)
            __frontier_20848_stored_20868 = glam_dimension_size(_frontier_20848, 1)
            _frontier_est_20869 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _frontier_use_dense_20864 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__frontier_20848_alt_20923, __frontier_20848_in_dense_20926, _G_stored_20935, _G_stored_20950, _G_stored_20965, _G_stored_20980, _frontier_20848, _frontier_alt_20859, _frontier_use_dense_20864, _unvisited_alt_20875, _unvisited_in_dense_20878, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_4dc385e15e8e4a37add151db34c4d33f(__frontier_20848_stored_20867, __frontier_20848_stored_20868, __frontier_alt_20859_size_20865, __frontier_alt_20859_size_20866, __frontier_20848_alt_20923, __frontier_20848_in_dense_20926, _G_stored_20935, _G_stored_20950, _G_stored_20965, _G_stored_20980, _frontier_20848, _frontier_alt_20859, _unvisited_alt_20875, _unvisited_in_dense_20878, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_est_20869, _frontier_use_dense_20864)
            __frontier_20848_stored_20867 = glam_release!(__frontier_20848_stored_20867, glam_args)
            __frontier_20848_stored_20868 = glam_release!(__frontier_20848_stored_20868, glam_args)
            __frontier_alt_20859_size_20865 = glam_release!(__frontier_alt_20859_size_20865, glam_args)
            __frontier_alt_20859_size_20866 = glam_release!(__frontier_alt_20859_size_20866, glam_args)
            _frontier_est_20869 = glam_release!(_frontier_est_20869, glam_args)
            if _frontier_use_dense_20864[]
                _frontier_alt_20859 = glam_release!(_frontier_alt_20859, glam_args)
                _frontier_alt_20859 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_frontier_20848, 0), finch_size(_frontier_20848, 1), ))
                __frontier_alt_20859_nnz_count_20863 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                ___frontier_alt_20859_nnz_count_20863_local_25276 = Finch.Scalar{0, Int64}(0)
                (__frontier_20848_alt_20923, __frontier_20848_in_dense_20926, _G_stored_20935, _G_stored_20950, _G_stored_20965, _G_stored_20980, _frontier_20848, _frontier_alt_20859, _unvisited_alt_20875, _unvisited_in_dense_20878, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_alt_20859_nnz_count_20863, ) = kernel_bc8f656d07a048cba69fb8b77554de34(_frontier_20848, __frontier_20848_alt_20923, __frontier_20848_in_dense_20926, _G_stored_20935, _G_stored_20950, _G_stored_20965, _G_stored_20980, _unvisited_alt_20875, _unvisited_in_dense_20878, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_alt_20859, __frontier_alt_20859_nnz_count_20863, ___frontier_alt_20859_nnz_count_20863_local_25276, finch_size(_frontier_20848, 0), finch_size(_frontier_20848, 1))
                ___frontier_alt_20859_nnz_count_20863_local_25276 = glam_release!(___frontier_alt_20859_nnz_count_20863_local_25276, glam_args)
                _frontier_use_dense_20864 = glam_release!(_frontier_use_dense_20864, glam_args)
                __frontier_alt_20859_stored_20870 = glam_nnz(_frontier_alt_20859, __frontier_alt_20859_nnz_count_20863, 0)
                __frontier_alt_20859_stored_20871 = glam_nnz(_frontier_alt_20859, __frontier_alt_20859_nnz_count_20863, 1)
                __frontier_alt_20859_nnz_count_20863 = glam_release!(__frontier_alt_20859_nnz_count_20863, glam_args)
                __frontier_alt_20859_size_20872 = glam_size(_frontier_alt_20859, 0)
                __frontier_alt_20859_size_20873 = glam_size(_frontier_alt_20859, 1)
                _frontier_use_dense_20864 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _frontier_to_sparse_20874 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_20848_alt_20923, __frontier_20848_in_dense_20926, _G_stored_20935, _G_stored_20950, _G_stored_20965, _G_stored_20980, _frontier_20848, _frontier_alt_20859, _frontier_to_sparse_20874, _frontier_use_dense_20864, _unvisited_alt_20875, _unvisited_in_dense_20878, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_f48addac576b43929bb19d1ca6cc73cb(__frontier_alt_20859_stored_20870, __frontier_alt_20859_stored_20871, __frontier_alt_20859_size_20872, __frontier_alt_20859_size_20873, __frontier_20848_alt_20923, __frontier_20848_in_dense_20926, _G_stored_20935, _G_stored_20950, _G_stored_20965, _G_stored_20980, _frontier_20848, _frontier_alt_20859, _unvisited_alt_20875, _unvisited_in_dense_20878, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_use_dense_20864, _frontier_to_sparse_20874)
                __frontier_alt_20859_size_20872 = glam_release!(__frontier_alt_20859_size_20872, glam_args)
                __frontier_alt_20859_size_20873 = glam_release!(__frontier_alt_20859_size_20873, glam_args)
                __frontier_alt_20859_stored_20870 = glam_release!(__frontier_alt_20859_stored_20870, glam_args)
                __frontier_alt_20859_stored_20871 = glam_release!(__frontier_alt_20859_stored_20871, glam_args)
                if _frontier_to_sparse_20874[]
                    _frontier_to_sparse_20874 = glam_release!(_frontier_to_sparse_20874, glam_args)
                    frontier = glam_release!(frontier, glam_args)
                    frontier = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_frontier_alt_20859, 0), finch_size(_frontier_alt_20859, 1), ))
                    (__frontier_20848_alt_20923, __frontier_20848_in_dense_20926, _G_stored_20935, _G_stored_20950, _G_stored_20965, _G_stored_20980, _frontier_20848, _frontier_alt_20859, _frontier_use_dense_20864, _unvisited_alt_20875, _unvisited_in_dense_20878, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_7553bff97180485eb8d578176ee0f181(_frontier_alt_20859, __frontier_20848_alt_20923, __frontier_20848_in_dense_20926, _G_stored_20935, _G_stored_20950, _G_stored_20965, _G_stored_20980, _frontier_20848, _frontier_use_dense_20864, _unvisited_alt_20875, _unvisited_in_dense_20878, G, H, W, bc_update, d, nS0, paths, unvisited, upd, frontier, finch_size(_frontier_alt_20859, 0), finch_size(_frontier_alt_20859, 1))
                else
                    _frontier_to_sparse_20874 = glam_release!(_frontier_to_sparse_20874, glam_args)
                end
            else
                frontier = glam_release!(frontier, glam_args)
                frontier = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_frontier_20848, 0), finch_size(_frontier_20848, 1), ))
                (__frontier_20848_alt_20923, __frontier_20848_in_dense_20926, _G_stored_20935, _G_stored_20950, _G_stored_20965, _G_stored_20980, _frontier_20848, _frontier_alt_20859, _frontier_use_dense_20864, _unvisited_alt_20875, _unvisited_in_dense_20878, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_a6de1fad3ebf4a33b18f0b6d21d9959f(_frontier_20848, __frontier_20848_alt_20923, __frontier_20848_in_dense_20926, _G_stored_20935, _G_stored_20950, _G_stored_20965, _G_stored_20980, _frontier_alt_20859, _frontier_use_dense_20864, _unvisited_alt_20875, _unvisited_in_dense_20878, G, H, W, bc_update, d, nS0, paths, unvisited, upd, frontier, finch_size(_frontier_20848, 0), finch_size(_frontier_20848, 1))
            end
        end
        _frontier_in_dense_20862 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (__frontier_20848_alt_20923, __frontier_20848_in_dense_20926, _G_stored_20935, _G_stored_20950, _G_stored_20965, _G_stored_20980, _frontier_20848, _frontier_alt_20859, _frontier_in_dense_20862, _frontier_use_dense_20864, _unvisited_alt_20875, _unvisited_in_dense_20878, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_f0c34eb9422141cba8a956d611b9fac2(_frontier_use_dense_20864, __frontier_20848_alt_20923, __frontier_20848_in_dense_20926, _G_stored_20935, _G_stored_20950, _G_stored_20965, _G_stored_20980, _frontier_20848, _frontier_alt_20859, _unvisited_alt_20875, _unvisited_in_dense_20878, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_in_dense_20862)
        if _frontier_use_dense_20864[]
            _frontier_use_dense_20864 = glam_release!(_frontier_use_dense_20864, glam_args)
            nonempty = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            _nonempty_local_25565 = Finch.Scalar{false, Bool}(false)
            (__frontier_20848_alt_20923, __frontier_20848_in_dense_20926, _G_stored_20935, _G_stored_20950, _G_stored_20965, _G_stored_20980, _frontier_20848, _frontier_alt_20859, _frontier_in_dense_20862, _unvisited_alt_20875, _unvisited_in_dense_20878, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, ) = kernel_f622ab1551ee45c2b1d5470d07b37a4a(_frontier_alt_20859, __frontier_20848_alt_20923, __frontier_20848_in_dense_20926, _G_stored_20935, _G_stored_20950, _G_stored_20965, _G_stored_20980, _frontier_20848, _frontier_in_dense_20862, _unvisited_alt_20875, _unvisited_in_dense_20878, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, nonempty, _nonempty_local_25565, finch_size(_frontier_alt_20859, 0), finch_size(_frontier_alt_20859, 1))
            _nonempty_local_25565 = glam_release!(_nonempty_local_25565, glam_args)
        else
            _frontier_use_dense_20864 = glam_release!(_frontier_use_dense_20864, glam_args)
            nonempty = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            _nonempty_local_25639 = Finch.Scalar{false, Bool}(false)
            (__frontier_20848_alt_20923, __frontier_20848_in_dense_20926, _G_stored_20935, _G_stored_20950, _G_stored_20965, _G_stored_20980, _frontier_20848, _frontier_alt_20859, _frontier_in_dense_20862, _unvisited_alt_20875, _unvisited_in_dense_20878, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, ) = kernel_24b991c1e88a4fc197f7011536fefd6d(frontier, __frontier_20848_alt_20923, __frontier_20848_in_dense_20926, _G_stored_20935, _G_stored_20950, _G_stored_20965, _G_stored_20980, _frontier_20848, _frontier_alt_20859, _frontier_in_dense_20862, _unvisited_alt_20875, _unvisited_in_dense_20878, G, H, W, bc_update, d, nS0, paths, unvisited, upd, nonempty, _nonempty_local_25639, finch_size(frontier, 0), finch_size(frontier, 1))
            _nonempty_local_25639 = glam_release!(_nonempty_local_25639, glam_args)
        end
    end
    nonempty = glam_release!(nonempty, glam_args)
    ___frontier_20848_alt_20923_nnz_count_20927 = glam_release!(___frontier_20848_alt_20923_nnz_count_20927, glam_args)
    __frontier_20848_alt_20923 = glam_release!(__frontier_20848_alt_20923, glam_args)
    _G_stored_20935 = glam_release!(_G_stored_20935, glam_args)
    _G_stored_20950 = glam_release!(_G_stored_20950, glam_args)
    _G_stored_20965 = glam_release!(_G_stored_20965, glam_args)
    _G_stored_20980 = glam_release!(_G_stored_20980, glam_args)
    _frontier_20848 = glam_release!(_frontier_20848, glam_args)
    _frontier_alt_20859 = glam_release!(_frontier_alt_20859, glam_args)
    _unvisited_alt_20875 = glam_release!(_unvisited_alt_20875, glam_args)
    _unvisited_nnz_count_20879 = glam_release!(_unvisited_nnz_count_20879, glam_args)
    frontier = glam_release!(frontier, glam_args)
    unvisited = glam_release!(unvisited, glam_args)
    if _frontier_in_dense_20862[]
        _frontier_in_dense_20862 = glam_release!(_frontier_in_dense_20862, glam_args)
    else
        _frontier_in_dense_20862 = glam_release!(_frontier_in_dense_20862, glam_args)
    end
    _unvisited_in_alt_20922 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (__frontier_20848_in_dense_20926, _unvisited_in_alt_20922, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_944b13be76a54b40ac760dfbfe11cae9(_unvisited_in_dense_20878, __frontier_20848_in_dense_20926, G, H, W, bc_update, d, nS0, paths, upd, _unvisited_in_alt_20922)
    _unvisited_in_dense_20878 = glam_release!(_unvisited_in_dense_20878, glam_args)
    if _unvisited_in_alt_20922[]
        _unvisited_in_alt_20922 = glam_release!(_unvisited_in_alt_20922, glam_args)
    else
        _unvisited_in_alt_20922 = glam_release!(_unvisited_in_alt_20922, glam_args)
    end
    if __frontier_20848_in_dense_20926[]
        __frontier_20848_in_dense_20926 = glam_release!(__frontier_20848_in_dense_20926, glam_args)
    else
        __frontier_20848_in_dense_20926 = glam_release!(__frontier_20848_in_dense_20926, glam_args)
    end
    _condition_20856 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (_condition_20856, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_336e5efb0acc4629b49d203ae4421c1b(bc_update, d, G, H, W, nS0, paths, upd, _condition_20856, finch_size(bc_update, 0), finch_size(bc_update, 1))
    _init_arg_20989 = glam_size(W, 0)
    _init_arg_20990 = glam_size(W, 1)
    _W_alt_20988 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(_init_arg_20989[]) * Int(_init_arg_20990[]))), Int(_init_arg_20990[])), Int(_init_arg_20989[])))
    _init_arg_20989 = glam_release!(_init_arg_20989, glam_args)
    _init_arg_20990 = glam_release!(_init_arg_20990, glam_args)
    __W_alt_20988_nnz_count_20992 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
    __W_alt_20988_nnz_count_20992 = glam_release!(__W_alt_20988_nnz_count_20992, glam_args)
    _W_in_dense_20991 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (_W_alt_20988, _W_in_dense_20991, _condition_20856, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_3a7a2d7b72034341bc0bff95490ad540(_W_alt_20988, _condition_20856, G, H, W, bc_update, d, nS0, paths, upd, _W_in_dense_20991)
    _init_arg_21005 = glam_size(upd, 0)
    _init_arg_21006 = glam_size(upd, 1)
    _upd_alt_21004 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(_init_arg_21005[]) * Int(_init_arg_21006[]))), Int(_init_arg_21006[])), Int(_init_arg_21005[])))
    _init_arg_21005 = glam_release!(_init_arg_21005, glam_args)
    _init_arg_21006 = glam_release!(_init_arg_21006, glam_args)
    __upd_alt_21004_nnz_count_21008 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
    __upd_alt_21004_nnz_count_21008 = glam_release!(__upd_alt_21004_nnz_count_21008, glam_args)
    _upd_in_dense_21007 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (_W_alt_20988, _W_in_dense_20991, _condition_20856, _upd_alt_21004, _upd_in_dense_21007, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_659617851b1f417ba136ad1d437b52a5(_W_alt_20988, _W_in_dense_20991, _condition_20856, _upd_alt_21004, G, H, W, bc_update, d, nS0, paths, upd, _upd_in_dense_21007)
    while _condition_20856[]
        _condition_20856 = glam_release!(_condition_20856, glam_args)
        _H_size_20843 = glam_size(H, 1)
        _W_in_dense_20991 = glam_release!(_W_in_dense_20991, glam_args)
        _upd_in_dense_21007 = glam_release!(_upd_in_dense_21007, glam_args)
        _H_size_20844 = glam_size(H, 2)
        _H_slice_20842 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, fill(Bool(false), 0)), Int(_H_size_20844[]), Finch.PlusOneVector(zeros(Int64, Int(_H_size_20843[]) + 1)), Finch.PlusOneVector(Int64[])), Int(_H_size_20843[])))
        _init_arg_20857 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        __init_arg_20857_local_25839 = Finch.Scalar{0, Int64}(0)
        (_H_size_20843, _H_size_20844, _H_slice_20842, _W_alt_20988, _upd_alt_21004, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_804bd661d8804680890cde826ce62f21(d, _H_slice_20842, H, _H_size_20843, _H_size_20844, _W_alt_20988, _upd_alt_21004, G, W, bc_update, nS0, paths, upd, _init_arg_20857, __init_arg_20857_local_25839, finch_size(H, 1), finch_size(H, 2))
        __init_arg_20857_local_25839 = glam_release!(__init_arg_20857_local_25839, glam_args)
        _init_arg_20857 = glam_release!(_init_arg_20857, glam_args)
        __W_alt_20988_size_20994 = glam_size(_W_alt_20988, 0)
        __W_alt_20988_size_20995 = glam_size(_W_alt_20988, 1)
        __H_slice_20842_stored_20996 = glam_dimension_size(_H_slice_20842, 0)
        __H_slice_20842_stored_20997 = glam_dimension_size(_H_slice_20842, 1)
        _W_est_20998 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        _W_use_dense_20993 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (_H_size_20843, _H_size_20844, _H_slice_20842, _W_alt_20988, _W_use_dense_20993, _upd_alt_21004, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_c870167015ea4dfabd93f7c10a6a9ca8(__H_slice_20842_stored_20996, __H_slice_20842_stored_20997, __W_alt_20988_size_20994, __W_alt_20988_size_20995, _H_size_20843, _H_size_20844, _H_slice_20842, _W_alt_20988, _upd_alt_21004, G, H, W, bc_update, d, nS0, paths, upd, _W_est_20998, _W_use_dense_20993)
        __H_slice_20842_stored_20996 = glam_release!(__H_slice_20842_stored_20996, glam_args)
        __H_slice_20842_stored_20997 = glam_release!(__H_slice_20842_stored_20997, glam_args)
        __W_alt_20988_size_20994 = glam_release!(__W_alt_20988_size_20994, glam_args)
        __W_alt_20988_size_20995 = glam_release!(__W_alt_20988_size_20995, glam_args)
        _W_est_20998 = glam_release!(_W_est_20998, glam_args)
        if _W_use_dense_20993[]
            _W_alt_20988 = glam_release!(_W_alt_20988, glam_args)
            _W_alt_20988 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_H_slice_20842, 0), finch_size(_H_slice_20842, 1), ))
            __W_alt_20988_nnz_count_20992 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            ___W_alt_20988_nnz_count_20992_local_25948 = Finch.Scalar{0, Int64}(0)
            (_H_size_20843, _H_size_20844, _W_alt_20988, _upd_alt_21004, G, H, W, bc_update, d, nS0, paths, upd, __W_alt_20988_nnz_count_20992, ) = kernel_f923e5e95abe42f38b58d717e08d43f4(_H_slice_20842, bc_update, paths, _H_size_20843, _H_size_20844, _upd_alt_21004, G, H, W, d, nS0, upd, _W_alt_20988, __W_alt_20988_nnz_count_20992, ___W_alt_20988_nnz_count_20992_local_25948, finch_size(_H_slice_20842, 0), finch_size(_H_slice_20842, 1))
            ___W_alt_20988_nnz_count_20992_local_25948 = glam_release!(___W_alt_20988_nnz_count_20992_local_25948, glam_args)
            _H_slice_20842 = glam_release!(_H_slice_20842, glam_args)
            _W_use_dense_20993 = glam_release!(_W_use_dense_20993, glam_args)
            __W_alt_20988_stored_20999 = glam_nnz(_W_alt_20988, __W_alt_20988_nnz_count_20992, 0)
            __W_alt_20988_stored_21000 = glam_nnz(_W_alt_20988, __W_alt_20988_nnz_count_20992, 1)
            __W_alt_20988_nnz_count_20992 = glam_release!(__W_alt_20988_nnz_count_20992, glam_args)
            __W_alt_20988_size_21001 = glam_size(_W_alt_20988, 0)
            __W_alt_20988_size_21002 = glam_size(_W_alt_20988, 1)
            _W_use_dense_20993 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            _W_to_sparse_21003 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_H_size_20843, _H_size_20844, _W_alt_20988, _W_to_sparse_21003, _W_use_dense_20993, _upd_alt_21004, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_4b9b249a28e74513a4ad7970d48e19e7(__W_alt_20988_stored_20999, __W_alt_20988_stored_21000, __W_alt_20988_size_21001, __W_alt_20988_size_21002, _H_size_20843, _H_size_20844, _W_alt_20988, _upd_alt_21004, G, H, W, bc_update, d, nS0, paths, upd, _W_use_dense_20993, _W_to_sparse_21003)
            __W_alt_20988_size_21001 = glam_release!(__W_alt_20988_size_21001, glam_args)
            __W_alt_20988_size_21002 = glam_release!(__W_alt_20988_size_21002, glam_args)
            __W_alt_20988_stored_20999 = glam_release!(__W_alt_20988_stored_20999, glam_args)
            __W_alt_20988_stored_21000 = glam_release!(__W_alt_20988_stored_21000, glam_args)
            if _W_to_sparse_21003[]
                _W_to_sparse_21003 = glam_release!(_W_to_sparse_21003, glam_args)
                W = glam_release!(W, glam_args)
                W = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_W_alt_20988, 0), finch_size(_W_alt_20988, 1), ))
                (_H_size_20843, _H_size_20844, _W_alt_20988, _W_use_dense_20993, _upd_alt_21004, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_bca354c1f6f64840bac8a19b2f29957e(_W_alt_20988, _H_size_20843, _H_size_20844, _W_use_dense_20993, _upd_alt_21004, G, H, bc_update, d, nS0, paths, upd, W, finch_size(_W_alt_20988, 0), finch_size(_W_alt_20988, 1))
            else
                _W_to_sparse_21003 = glam_release!(_W_to_sparse_21003, glam_args)
            end
        else
            W = glam_release!(W, glam_args)
            W = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_H_slice_20842, 0), finch_size(_H_slice_20842, 1), ))
            (_H_size_20843, _H_size_20844, _W_alt_20988, _W_use_dense_20993, _upd_alt_21004, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_e7617348528e4fc5ad685d4d2cec1244(_H_slice_20842, bc_update, paths, _H_size_20843, _H_size_20844, _W_alt_20988, _W_use_dense_20993, _upd_alt_21004, G, H, d, nS0, upd, W, finch_size(_H_slice_20842, 0), finch_size(_H_slice_20842, 1))
            _H_slice_20842 = glam_release!(_H_slice_20842, glam_args)
        end
        _W_in_dense_20991 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (_H_size_20843, _H_size_20844, _W_alt_20988, _W_in_dense_20991, _W_use_dense_20993, _upd_alt_21004, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_3252893fe1244f8bb8f037db9e1c7f5d(_W_use_dense_20993, _H_size_20843, _H_size_20844, _W_alt_20988, _upd_alt_21004, G, H, W, bc_update, d, nS0, paths, upd, _W_in_dense_20991)
        _H_slice_20845 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, fill(Bool(false), 0)), Int(_H_size_20844[]), Finch.PlusOneVector(zeros(Int64, Int(_H_size_20843[]) + 1)), Finch.PlusOneVector(Int64[])), Int(_H_size_20843[])))
        _H_size_20843 = glam_release!(_H_size_20843, glam_args)
        _H_size_20844 = glam_release!(_H_size_20844, glam_args)
        _init_arg_20858 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        __init_arg_20858_local_26192 = Finch.Scalar{0, Int64}(0)
        (_H_slice_20845, _W_alt_20988, _W_in_dense_20991, _W_use_dense_20993, _upd_alt_21004, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_fd670fbf837e4aa08dc8ce14d15d634b(d, _H_slice_20845, H, _W_alt_20988, _W_in_dense_20991, _W_use_dense_20993, _upd_alt_21004, G, W, bc_update, nS0, paths, upd, _init_arg_20858, __init_arg_20858_local_26192, finch_size(H, 1), finch_size(H, 2))
        __init_arg_20858_local_26192 = glam_release!(__init_arg_20858_local_26192, glam_args)
        _init_arg_20858 = glam_release!(_init_arg_20858, glam_args)
        if _W_use_dense_20993[]
            _W_use_dense_20993 = glam_release!(_W_use_dense_20993, glam_args)
            __upd_alt_21004_size_21010 = glam_size(_upd_alt_21004, 0)
            __upd_alt_21004_size_21011 = glam_size(_upd_alt_21004, 1)
            __H_slice_20845_stored_21012 = glam_dimension_size(_H_slice_20845, 0)
            __H_slice_20845_stored_21013 = glam_dimension_size(_H_slice_20845, 1)
            _upd_est_21014 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _upd_use_dense_21009 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_H_slice_20845, _W_alt_20988, _W_in_dense_20991, _upd_alt_21004, _upd_use_dense_21009, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_97de5cb960c44308a42b614ee47c826f(__H_slice_20845_stored_21012, __H_slice_20845_stored_21013, __upd_alt_21004_size_21010, __upd_alt_21004_size_21011, _H_slice_20845, _W_alt_20988, _W_in_dense_20991, _upd_alt_21004, G, H, W, bc_update, d, nS0, paths, upd, _upd_est_21014, _upd_use_dense_21009)
            __H_slice_20845_stored_21012 = glam_release!(__H_slice_20845_stored_21012, glam_args)
            __H_slice_20845_stored_21013 = glam_release!(__H_slice_20845_stored_21013, glam_args)
            __upd_alt_21004_size_21010 = glam_release!(__upd_alt_21004_size_21010, glam_args)
            __upd_alt_21004_size_21011 = glam_release!(__upd_alt_21004_size_21011, glam_args)
            _upd_est_21014 = glam_release!(_upd_est_21014, glam_args)
            if _upd_use_dense_21009[]
                _upd_alt_21004 = glam_release!(_upd_alt_21004, glam_args)
                _upd_alt_21004 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_H_slice_20845, 0), finch_size(_H_slice_20845, 1), ))
                __upd_alt_21004_nnz_count_21008 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                ___upd_alt_21004_nnz_count_21008_local_26300 = Finch.Scalar{0, Int64}(0)
                (_W_alt_20988, _W_in_dense_20991, _upd_alt_21004, G, H, W, bc_update, d, nS0, paths, upd, __upd_alt_21004_nnz_count_21008, ) = kernel_c453a9d3dc7947549f8c3535c804545c(_H_slice_20845, G, _W_alt_20988, _W_in_dense_20991, H, W, bc_update, d, nS0, paths, upd, _upd_alt_21004, __upd_alt_21004_nnz_count_21008, ___upd_alt_21004_nnz_count_21008_local_26300, finch_size(_H_slice_20845, 0), finch_size(_H_slice_20845, 1), finch_size(G, 1))
                ___upd_alt_21004_nnz_count_21008_local_26300 = glam_release!(___upd_alt_21004_nnz_count_21008_local_26300, glam_args)
                _H_slice_20845 = glam_release!(_H_slice_20845, glam_args)
                _upd_use_dense_21009 = glam_release!(_upd_use_dense_21009, glam_args)
                __upd_alt_21004_stored_21015 = glam_nnz(_upd_alt_21004, __upd_alt_21004_nnz_count_21008, 0)
                __upd_alt_21004_stored_21016 = glam_nnz(_upd_alt_21004, __upd_alt_21004_nnz_count_21008, 1)
                __upd_alt_21004_nnz_count_21008 = glam_release!(__upd_alt_21004_nnz_count_21008, glam_args)
                __upd_alt_21004_size_21017 = glam_size(_upd_alt_21004, 0)
                __upd_alt_21004_size_21018 = glam_size(_upd_alt_21004, 1)
                _upd_use_dense_21009 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _upd_to_sparse_21019 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_W_alt_20988, _W_in_dense_20991, _upd_alt_21004, _upd_to_sparse_21019, _upd_use_dense_21009, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_ac3665e3d30f409590a4e827e035b672(__upd_alt_21004_stored_21015, __upd_alt_21004_stored_21016, __upd_alt_21004_size_21017, __upd_alt_21004_size_21018, _W_alt_20988, _W_in_dense_20991, _upd_alt_21004, G, H, W, bc_update, d, nS0, paths, upd, _upd_use_dense_21009, _upd_to_sparse_21019)
                __upd_alt_21004_size_21017 = glam_release!(__upd_alt_21004_size_21017, glam_args)
                __upd_alt_21004_size_21018 = glam_release!(__upd_alt_21004_size_21018, glam_args)
                __upd_alt_21004_stored_21015 = glam_release!(__upd_alt_21004_stored_21015, glam_args)
                __upd_alt_21004_stored_21016 = glam_release!(__upd_alt_21004_stored_21016, glam_args)
                if _upd_to_sparse_21019[]
                    _upd_to_sparse_21019 = glam_release!(_upd_to_sparse_21019, glam_args)
                    upd = glam_release!(upd, glam_args)
                    upd = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_upd_alt_21004, 0), finch_size(_upd_alt_21004, 1), ))
                    (_W_alt_20988, _W_in_dense_20991, _upd_alt_21004, _upd_use_dense_21009, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_9c0230dac360459d959e137bd80e5204(_upd_alt_21004, _W_alt_20988, _W_in_dense_20991, _upd_use_dense_21009, G, H, W, bc_update, d, nS0, paths, upd, finch_size(_upd_alt_21004, 0), finch_size(_upd_alt_21004, 1))
                else
                    _upd_to_sparse_21019 = glam_release!(_upd_to_sparse_21019, glam_args)
                end
            else
                upd = glam_release!(upd, glam_args)
                upd = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_H_slice_20845, 0), finch_size(_H_slice_20845, 1), ))
                (_W_alt_20988, _W_in_dense_20991, _upd_alt_21004, _upd_use_dense_21009, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_85fc937e0d8d4dde9d652331f392445c(_H_slice_20845, G, _W_alt_20988, _W_in_dense_20991, _upd_alt_21004, _upd_use_dense_21009, H, W, bc_update, d, nS0, paths, upd, finch_size(_H_slice_20845, 0), finch_size(_H_slice_20845, 1), finch_size(G, 1))
                _H_slice_20845 = glam_release!(_H_slice_20845, glam_args)
            end
            _upd_in_dense_21007 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_W_alt_20988, _W_in_dense_20991, _upd_alt_21004, _upd_in_dense_21007, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_18a1deacf8f546288415bf79e881b25e(_upd_use_dense_21009, _W_alt_20988, _W_in_dense_20991, _upd_alt_21004, G, H, W, bc_update, d, nS0, paths, upd, _upd_in_dense_21007)
            _upd_use_dense_21009 = glam_release!(_upd_use_dense_21009, glam_args)
        else
            _W_use_dense_20993 = glam_release!(_W_use_dense_20993, glam_args)
            __upd_alt_21004_size_21021 = glam_size(_upd_alt_21004, 0)
            __upd_alt_21004_size_21022 = glam_size(_upd_alt_21004, 1)
            __H_slice_20845_stored_21023 = glam_dimension_size(_H_slice_20845, 0)
            __H_slice_20845_stored_21024 = glam_dimension_size(_H_slice_20845, 1)
            _upd_est_21025 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _upd_use_dense_21020 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_H_slice_20845, _W_alt_20988, _W_in_dense_20991, _upd_alt_21004, _upd_use_dense_21020, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_97de5cb960c44308a42b614ee47c826f(__H_slice_20845_stored_21023, __H_slice_20845_stored_21024, __upd_alt_21004_size_21021, __upd_alt_21004_size_21022, _H_slice_20845, _W_alt_20988, _W_in_dense_20991, _upd_alt_21004, G, H, W, bc_update, d, nS0, paths, upd, _upd_est_21025, _upd_use_dense_21020)
            __H_slice_20845_stored_21023 = glam_release!(__H_slice_20845_stored_21023, glam_args)
            __H_slice_20845_stored_21024 = glam_release!(__H_slice_20845_stored_21024, glam_args)
            __upd_alt_21004_size_21021 = glam_release!(__upd_alt_21004_size_21021, glam_args)
            __upd_alt_21004_size_21022 = glam_release!(__upd_alt_21004_size_21022, glam_args)
            _upd_est_21025 = glam_release!(_upd_est_21025, glam_args)
            if _upd_use_dense_21020[]
                _upd_alt_21004 = glam_release!(_upd_alt_21004, glam_args)
                _upd_alt_21004 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_H_slice_20845, 0), finch_size(_H_slice_20845, 1), ))
                __upd_alt_21004_nnz_count_21008 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                ___upd_alt_21004_nnz_count_21008_local_26593 = Finch.Scalar{0, Int64}(0)
                (_W_alt_20988, _W_in_dense_20991, _upd_alt_21004, G, H, W, bc_update, d, nS0, paths, upd, __upd_alt_21004_nnz_count_21008, ) = kernel_57864d8cd467496e92a154140553e77c(_H_slice_20845, G, W, _W_alt_20988, _W_in_dense_20991, H, bc_update, d, nS0, paths, upd, _upd_alt_21004, __upd_alt_21004_nnz_count_21008, ___upd_alt_21004_nnz_count_21008_local_26593, finch_size(_H_slice_20845, 0), finch_size(_H_slice_20845, 1), finch_size(G, 1))
                ___upd_alt_21004_nnz_count_21008_local_26593 = glam_release!(___upd_alt_21004_nnz_count_21008_local_26593, glam_args)
                _H_slice_20845 = glam_release!(_H_slice_20845, glam_args)
                _upd_use_dense_21020 = glam_release!(_upd_use_dense_21020, glam_args)
                __upd_alt_21004_stored_21026 = glam_nnz(_upd_alt_21004, __upd_alt_21004_nnz_count_21008, 0)
                __upd_alt_21004_stored_21027 = glam_nnz(_upd_alt_21004, __upd_alt_21004_nnz_count_21008, 1)
                __upd_alt_21004_nnz_count_21008 = glam_release!(__upd_alt_21004_nnz_count_21008, glam_args)
                __upd_alt_21004_size_21028 = glam_size(_upd_alt_21004, 0)
                __upd_alt_21004_size_21029 = glam_size(_upd_alt_21004, 1)
                _upd_use_dense_21020 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _upd_to_sparse_21030 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_W_alt_20988, _W_in_dense_20991, _upd_alt_21004, _upd_to_sparse_21030, _upd_use_dense_21020, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_ac3665e3d30f409590a4e827e035b672(__upd_alt_21004_stored_21026, __upd_alt_21004_stored_21027, __upd_alt_21004_size_21028, __upd_alt_21004_size_21029, _W_alt_20988, _W_in_dense_20991, _upd_alt_21004, G, H, W, bc_update, d, nS0, paths, upd, _upd_use_dense_21020, _upd_to_sparse_21030)
                __upd_alt_21004_size_21028 = glam_release!(__upd_alt_21004_size_21028, glam_args)
                __upd_alt_21004_size_21029 = glam_release!(__upd_alt_21004_size_21029, glam_args)
                __upd_alt_21004_stored_21026 = glam_release!(__upd_alt_21004_stored_21026, glam_args)
                __upd_alt_21004_stored_21027 = glam_release!(__upd_alt_21004_stored_21027, glam_args)
                if _upd_to_sparse_21030[]
                    _upd_to_sparse_21030 = glam_release!(_upd_to_sparse_21030, glam_args)
                    upd = glam_release!(upd, glam_args)
                    upd = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_upd_alt_21004, 0), finch_size(_upd_alt_21004, 1), ))
                    (_W_alt_20988, _W_in_dense_20991, _upd_alt_21004, _upd_use_dense_21020, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_9c0230dac360459d959e137bd80e5204(_upd_alt_21004, _W_alt_20988, _W_in_dense_20991, _upd_use_dense_21020, G, H, W, bc_update, d, nS0, paths, upd, finch_size(_upd_alt_21004, 0), finch_size(_upd_alt_21004, 1))
                else
                    _upd_to_sparse_21030 = glam_release!(_upd_to_sparse_21030, glam_args)
                end
            else
                upd = glam_release!(upd, glam_args)
                upd = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_H_slice_20845, 0), finch_size(_H_slice_20845, 1), ))
                (_W_alt_20988, _W_in_dense_20991, _upd_alt_21004, _upd_use_dense_21020, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_483e4a0f8a0f426b8fe5b7353b752df6(_H_slice_20845, G, W, _W_alt_20988, _W_in_dense_20991, _upd_alt_21004, _upd_use_dense_21020, H, bc_update, d, nS0, paths, upd, finch_size(_H_slice_20845, 0), finch_size(_H_slice_20845, 1), finch_size(G, 1))
                _H_slice_20845 = glam_release!(_H_slice_20845, glam_args)
            end
            _upd_in_dense_21007 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_W_alt_20988, _W_in_dense_20991, _upd_alt_21004, _upd_in_dense_21007, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_18a1deacf8f546288415bf79e881b25e(_upd_use_dense_21020, _W_alt_20988, _W_in_dense_20991, _upd_alt_21004, G, H, W, bc_update, d, nS0, paths, upd, _upd_in_dense_21007)
            _upd_use_dense_21020 = glam_release!(_upd_use_dense_21020, glam_args)
        end
        if _upd_in_dense_21007[]
            (_W_alt_20988, _W_in_dense_20991, _upd_alt_21004, _upd_in_dense_21007, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_31bce765a6a74dc3adf9e7eea8326ce7(bc_update, _upd_alt_21004, paths, _W_alt_20988, _W_in_dense_20991, _upd_in_dense_21007, G, H, W, d, nS0, upd, finch_size(bc_update, 0), finch_size(bc_update, 1))
        else
            (_W_alt_20988, _W_in_dense_20991, _upd_alt_21004, _upd_in_dense_21007, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_1b60f7e7d4c84d12baa6c74df0b5169a(bc_update, upd, paths, _W_alt_20988, _W_in_dense_20991, _upd_alt_21004, _upd_in_dense_21007, G, H, W, d, nS0, finch_size(bc_update, 0), finch_size(bc_update, 1))
        end
        _d_20853 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        _condition_20856 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        glam_release!(d, glam_args)
        (_W_alt_20988, _W_in_dense_20991, _condition_20856, _upd_alt_21004, _upd_in_dense_21007, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_5ca080c698864da4b181b1152f1db696(d, _W_alt_20988, _W_in_dense_20991, _upd_alt_21004, _upd_in_dense_21007, G, H, W, bc_update, nS0, paths, upd, _d_20853, _condition_20856)
    end
    _condition_20856 = glam_release!(_condition_20856, glam_args)
    _W_alt_20988 = glam_release!(_W_alt_20988, glam_args)
    _upd_alt_21004 = glam_release!(_upd_alt_21004, glam_args)
    H = glam_release!(H, glam_args)
    W = glam_release!(W, glam_args)
    d = glam_release!(d, glam_args)
    paths = glam_release!(paths, glam_args)
    upd = glam_release!(upd, glam_args)
    if _W_in_dense_20991[]
        _W_in_dense_20991 = glam_release!(_W_in_dense_20991, glam_args)
    else
        _W_in_dense_20991 = glam_release!(_W_in_dense_20991, glam_args)
    end
    if _upd_in_dense_21007[]
        _upd_in_dense_21007 = glam_release!(_upd_in_dense_21007, glam_args)
    else
        _upd_in_dense_21007 = glam_release!(_upd_in_dense_21007, glam_args)
    end
    centrality = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(bc_update, 1), ))
    _centrality_20851 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(bc_update, 1), ))
    _nS0_local_26927 = Finch.Scalar{0, Int64}(0)
    glam_release!(centrality, glam_args)
    (centrality, ) = kernel_6213a5463194424fbfab64a643607317(bc_update, nS0, centrality, _centrality_20851, _nS0_local_26927, finch_size(bc_update, 0), finch_size(bc_update, 1))
    _nS0_local_26927 = glam_release!(_nS0_local_26927, glam_args)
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
