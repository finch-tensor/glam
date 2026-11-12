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
# arguments: S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_nnz_count#21111 :: FiberTensorFType(ElementLevelFType(fv=0)), ##unvisited_nnz_count#21111_local#21312 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, #unvisited_nnz_count#21111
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
    Finch.@finch_kernel function kernel_095eceeeabe04684a4e1b937c104cfa5(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v18,v19)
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
# arguments: #frontier#21080 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#21091 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_in_dense#21094 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #frontier#21080, #frontier_alt#21091, #frontier_in_dense#21094, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_f5b8e6e2ef82409183d479580bd9440b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v13[] := false
        return v0,v1,v13,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12
    end
end)

# block kernel 2
# arguments: #frontier#21080 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#21091 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_in_dense#21094 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#21107 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_dense#21110 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #frontier#21080, #frontier_alt#21091, #frontier_in_dense#21094, #unvisited_alt#21107, #unvisited_in_dense#21110, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_fa8d249937cc46b798f841d1322190be(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v15[] := true
        return v0,v1,v2,v3,v15,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 3
# arguments: ##frontier#21080_alt#21155 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier#21080 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#21091 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_in_dense#21094 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#21107 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#21110 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#21080_in_dense#21158 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#21080_alt#21155, ##frontier#21080_in_dense#21158, #frontier#21080, #frontier_alt#21091, #frontier_in_dense#21094, #unvisited_alt#21107, #unvisited_in_dense#21110, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_d42d436bd4614c97a8655d33776e2164(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v17[] := false
        return v0,v17,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16
    end
end)

# block kernel 4
# arguments: d :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#21080_alt#21155 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#21167 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21182 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21197 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21212 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#21080 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#21091 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_in_dense#21094 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#21107 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#21110 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##frontier#21080_alt#21155, #G_stored#21167, #G_stored#21182, #G_stored#21197, #G_stored#21212, #frontier#21080, #frontier_alt#21091, #frontier_in_dense#21094, #unvisited_alt#21107, #unvisited_in_dense#21110, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_5939a4910a424692a76900e9dcc863ec(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v0[] += 1
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v0,v15,v16,v17,v18,v19
    end
end)

# block kernel 5
# arguments: paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#21091 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), ##frontier#21080_alt#21155 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#21167 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21182 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21197 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21212 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#21080 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#21107 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#21110 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #init_arg#21087 :: FiberTensorFType(ElementLevelFType(fv=0)), ##init_arg#21087_local#21614 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##frontier#21080_alt#21155, #G_stored#21167, #G_stored#21182, #G_stored#21197, #G_stored#21212, #frontier#21080, #frontier_alt#21091, #unvisited_alt#21107, #unvisited_in_dense#21110, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_fe86fe18cbbc4b96aff6368b753c67c9(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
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
# arguments: #unvisited_stored#21115 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#21116 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#21113 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#21114 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#21080_alt#21155 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#21167 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21182 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21197 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21212 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#21080 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#21091 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#21107 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_est#21117 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_use_dense#21112 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#21080_alt#21155, #G_stored#21167, #G_stored#21182, #G_stored#21197, #G_stored#21212, #frontier#21080, #frontier_alt#21091, #unvisited_alt#21107, #unvisited_use_dense#21112, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_15ec9ebb8fa449a8bafdf03a52602a36(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
        v22[] := min((v0[] * v1[]),(v2[] * v3[]))
        v23[] := (v22[] > (0.04 * (v2[] * v3[])))
        return v4,v5,v6,v7,v8,v9,v10,v11,v23,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21
    end
end)

# block kernel 7
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#21091 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#21080_alt#21155 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#21167 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21182 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21197 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21212 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#21080 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#21107 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_nnz_count#21111 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_nnz_delta#21827 :: FiberTensorFType(ElementLevelFType(fv=0)), ##unvisited_nnz_delta#21827_local#21897 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##frontier#21080_alt#21155, #G_stored#21167, #G_stored#21182, #G_stored#21197, #G_stored#21212, #frontier#21080, #frontier_alt#21091, #unvisited_alt#21107, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, #unvisited_nnz_count#21111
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
    Finch.@finch_kernel function kernel_f3645ca63dc742b98372effb3d54ab76(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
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
# arguments: #unvisited_stored#21118 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#21119 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#21120 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#21121 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#21080_alt#21155 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#21167 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21182 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21197 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21212 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#21080 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#21091 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#21107 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#21112 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_to_sparse#21122 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#21080_alt#21155, #G_stored#21167, #G_stored#21182, #G_stored#21197, #G_stored#21212, #frontier#21080, #frontier_alt#21091, #unvisited_alt#21107, #unvisited_to_sparse#21122, #unvisited_use_dense#21112, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_a7fce48cb89e469a96c401d74fab7c9d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
        v22[] := ((v0[] * v1[]) > (0.04 * (v2[] * v3[])))
        v23 .= false
        v23[] <<Finch.initwrite(false)>>= !(v22[])
        return v4,v5,v6,v7,v8,v9,v10,v11,v23,v22,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21
    end
end)

# block kernel 9
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#21080_alt#21155 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#21167 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21182 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21197 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21212 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#21080 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#21091 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#21112 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#21107 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#21080_alt#21155, #G_stored#21167, #G_stored#21182, #G_stored#21197, #G_stored#21212, #frontier#21080, #frontier_alt#21091, #unvisited_alt#21107, #unvisited_use_dense#21112, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_b110b5a4f4df460c84f850f1ad234611(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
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
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#21091 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#21080_alt#21155 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#21167 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21182 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21197 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21212 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#21080 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#21112 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#21107 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#21080_alt#21155, #G_stored#21167, #G_stored#21182, #G_stored#21197, #G_stored#21212, #frontier#21080, #frontier_alt#21091, #unvisited_alt#21107, #unvisited_use_dense#21112, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_f46fea357f2e4c1281e05fa7a34b7784(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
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
# arguments: ##unvisited_alt#21107_stored#21125 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##unvisited_alt#21107_stored#21126 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#21123 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#21124 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#21080_alt#21155 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#21167 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21182 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21197 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21212 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#21080 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#21091 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#21107 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_est#21127 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_use_dense#21112 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#21080_alt#21155, #G_stored#21167, #G_stored#21182, #G_stored#21197, #G_stored#21212, #frontier#21080, #frontier_alt#21091, #unvisited_alt#21107, #unvisited_use_dense#21112, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_15ec9ebb8fa449a8bafdf03a52602a36

# block kernel 12
# arguments: #unvisited_alt#21107 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#21091 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#21080_alt#21155 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#21167 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21182 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21197 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21212 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#21080 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #unvisited_nnz_count#21111 :: FiberTensorFType(ElementLevelFType(fv=0)), ##unvisited_nnz_count#21111_local#22241 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##frontier#21080_alt#21155, #G_stored#21167, #G_stored#21182, #G_stored#21197, #G_stored#21212, #frontier#21080, #frontier_alt#21091, #unvisited_alt#21107, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, #unvisited_nnz_count#21111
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
    Finch.@finch_kernel function kernel_c62768d6781d4579bcfadf19c3895a34(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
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
# arguments: #unvisited_stored#21128 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#21129 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#21130 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#21131 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#21080_alt#21155 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#21167 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21182 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21197 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21212 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#21080 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#21091 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#21107 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#21112 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_to_sparse#21132 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#21080_alt#21155, #G_stored#21167, #G_stored#21182, #G_stored#21197, #G_stored#21212, #frontier#21080, #frontier_alt#21091, #unvisited_alt#21107, #unvisited_to_sparse#21132, #unvisited_use_dense#21112, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_a7fce48cb89e469a96c401d74fab7c9d

# block kernel 14
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#21080_alt#21155 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#21167 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21182 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21197 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21212 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#21080 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#21091 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#21112 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#21107 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#21080_alt#21155, #G_stored#21167, #G_stored#21182, #G_stored#21197, #G_stored#21212, #frontier#21080, #frontier_alt#21091, #unvisited_alt#21107, #unvisited_use_dense#21112, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_b110b5a4f4df460c84f850f1ad234611

# block kernel 15
# arguments: #unvisited_alt#21107 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#21091 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#21080_alt#21155 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#21167 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21182 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21197 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21212 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#21080 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#21112 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##frontier#21080_alt#21155, #G_stored#21167, #G_stored#21182, #G_stored#21197, #G_stored#21212, #frontier#21080, #frontier_alt#21091, #unvisited_alt#21107, #unvisited_use_dense#21112, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_c6cbb40ac0d44e0cb96c3590c557c7cf(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        for v44 = 1:v19
            for v45 = 1:v20
                v0[v45,v44] &= isequal(v1[v45,v44],0.0)
            end
        end
        return v2,v3,v4,v5,v6,v7,v1,v0,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18
    end
end)

# block kernel 16
# arguments: #unvisited_use_dense#21112 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#21080_alt#21155 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#21167 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21182 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21197 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21212 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#21080 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#21091 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#21107 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_dense#21110 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#21080_alt#21155, #G_stored#21167, #G_stored#21182, #G_stored#21197, #G_stored#21212, #frontier#21080, #frontier_alt#21091, #unvisited_alt#21107, #unvisited_in_dense#21110, #unvisited_use_dense#21112, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_b2ade3af16c445bfa0e86cb2307a6693(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v19 .= false
        v19[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v5,v6,v7,v8,v19,v0,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18
    end
end)

# block kernel 17
# arguments: ##frontier_alt#21091_size#21163 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_stored#21164 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#21091_size#21165 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_size#21166 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#21167 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#21168 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#21080_alt#21155_size#21161 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#21080_alt#21155_size#21162 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#21080_alt#21155 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#21182 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21197 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21212 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#21080 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#21091 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#21107 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#21110 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#21080_est#21169 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#21080_use_dense#21160 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#21080_alt#21155, ##frontier#21080_use_dense#21160, #G_stored#21167, #G_stored#21182, #G_stored#21197, #G_stored#21212, #frontier#21080, #frontier_alt#21091, #unvisited_alt#21107, #unvisited_in_dense#21110, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_ddaa7abd9fc046d0af20d0129c22a5ba(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27)
        v26[] := min(((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)) * max(min(v4[],v5[]),1)),(v6[] * v7[]))
        v27[] := (v26[] > (0.04 * (v6[] * v7[])))
        return v8,v27,v4,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25
    end
end)

# block kernel 18
# arguments: #frontier_alt#21091 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_stored#21167 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21182 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21197 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21212 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#21080 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#21107 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#21110 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#21080_alt#21155 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ###frontier#21080_alt#21155_nnz_count#21159 :: FiberTensorFType(ElementLevelFType(fv=0)), ####frontier#21080_alt#21155_nnz_count#21159_local#22598 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##frontier#21080_alt#21155, #G_stored#21167, #G_stored#21182, #G_stored#21197, #G_stored#21212, #frontier#21080, #frontier_alt#21091, #unvisited_alt#21107, #unvisited_in_dense#21110, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ###frontier#21080_alt#21155_nnz_count#21159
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
    Finch.@finch_kernel function kernel_b7ec0621f4ab4b6d8d5776e46f77d55c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v24)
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
# arguments: ###frontier#21080_alt#21155_stored#21170 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#21080_alt#21155_stored#21171 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#21080_alt#21155_size#21172 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#21080_alt#21155_size#21173 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#21080_alt#21155 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#21167 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21182 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21197 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21212 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#21080 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#21091 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#21107 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#21110 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#21080_use_dense#21160 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#21080_to_sparse#21174 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#21080_alt#21155, ##frontier#21080_to_sparse#21174, ##frontier#21080_use_dense#21160, #G_stored#21167, #G_stored#21182, #G_stored#21197, #G_stored#21212, #frontier#21080, #frontier_alt#21091, #unvisited_alt#21107, #unvisited_in_dense#21110, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_206f8e555cc24f5896315a06cecef6f0(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
        v23[] := ((v0[] * v1[]) > (0.04 * (v2[] * v3[])))
        v24 .= false
        v24[] <<Finch.initwrite(false)>>= !(v23[])
        return v4,v24,v23,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22
    end
end)

# block kernel 20
# arguments: ##frontier#21080_alt#21155 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#21080_use_dense#21160 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#21167 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21182 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21197 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21212 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#21091 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#21107 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#21110 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#21080 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##frontier#21080_alt#21155, ##frontier#21080_use_dense#21160, #G_stored#21167, #G_stored#21182, #G_stored#21197, #G_stored#21212, #frontier#21080, #frontier_alt#21091, #unvisited_alt#21107, #unvisited_in_dense#21110, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_228f7e4e6ce9402eb7108131b8595892(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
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
# arguments: #frontier_alt#21091 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#21080_alt#21155 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#21080_use_dense#21160 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#21167 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21182 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21197 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21212 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_alt#21107 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#21110 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#21080 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##frontier#21080_alt#21155, ##frontier#21080_use_dense#21160, #G_stored#21167, #G_stored#21182, #G_stored#21197, #G_stored#21212, #frontier#21080, #frontier_alt#21091, #unvisited_alt#21107, #unvisited_in_dense#21110, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_6948d027edc54ef6802ed5357c8471e4(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v23)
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
# arguments: ##frontier#21080_use_dense#21160 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#21080_alt#21155 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#21167 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21182 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21197 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21212 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#21080 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#21091 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#21107 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#21110 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#21080_in_dense#21158 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#21080_alt#21155, ##frontier#21080_in_dense#21158, #G_stored#21167, #G_stored#21182, #G_stored#21197, #G_stored#21212, #frontier#21080, #frontier_alt#21091, #unvisited_alt#21107, #unvisited_in_dense#21110, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_19713dd3b6774fbdbb23068d7b9de432(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v20 .= false
        v20[] <<Finch.initwrite(false)>>= v0[]
        return v1,v20,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19
    end
end)

# block kernel 23
# arguments: ##frontier_alt#21091_size#21178 :: FiberTensorFType(ElementLevelFType(fv=0)), ##unvisited_alt#21107_size#21179 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier_alt#21091_size#21180 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_size#21181 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#21182 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##unvisited_alt#21107_stored#21183 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#21080_alt#21155_size#21176 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#21080_alt#21155_size#21177 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#21080_alt#21155 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#21167 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21197 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21212 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#21080 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#21091 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#21107 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#21110 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#21080_est#21184 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#21080_use_dense#21175 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#21080_alt#21155, ##frontier#21080_use_dense#21175, #G_stored#21167, #G_stored#21182, #G_stored#21197, #G_stored#21212, #frontier#21080, #frontier_alt#21091, #unvisited_alt#21107, #unvisited_in_dense#21110, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_390010f4a7274c1c8ea97e26f2989c51(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27)
        v26[] := min(((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)) * max(min(v4[],v5[]),1)),(v6[] * v7[]))
        v27[] := (v26[] > (0.04 * (v6[] * v7[])))
        return v8,v27,v9,v4,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25
    end
end)

# block kernel 24
# arguments: #frontier_alt#21091 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#21107 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #G_stored#21167 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21182 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21197 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21212 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#21080 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_dense#21110 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#21080_alt#21155 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ###frontier#21080_alt#21155_nnz_count#21159 :: FiberTensorFType(ElementLevelFType(fv=0)), ####frontier#21080_alt#21155_nnz_count#21159_local#23029 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##frontier#21080_alt#21155, #G_stored#21167, #G_stored#21182, #G_stored#21197, #G_stored#21212, #frontier#21080, #frontier_alt#21091, #unvisited_alt#21107, #unvisited_in_dense#21110, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ###frontier#21080_alt#21155_nnz_count#21159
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
    Finch.@finch_kernel function kernel_bf5773c0c89b4decb7f4248a3d9674f7(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v24)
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
# arguments: ###frontier#21080_alt#21155_stored#21185 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#21080_alt#21155_stored#21186 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#21080_alt#21155_size#21187 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#21080_alt#21155_size#21188 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#21080_alt#21155 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#21167 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21182 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21197 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21212 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#21080 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#21091 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#21107 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#21110 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#21080_use_dense#21175 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#21080_to_sparse#21189 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#21080_alt#21155, ##frontier#21080_to_sparse#21189, ##frontier#21080_use_dense#21175, #G_stored#21167, #G_stored#21182, #G_stored#21197, #G_stored#21212, #frontier#21080, #frontier_alt#21091, #unvisited_alt#21107, #unvisited_in_dense#21110, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_206f8e555cc24f5896315a06cecef6f0

# block kernel 26
# arguments: ##frontier#21080_alt#21155 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#21080_use_dense#21175 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#21167 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21182 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21197 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21212 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#21091 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#21107 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#21110 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#21080 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##frontier#21080_alt#21155, ##frontier#21080_use_dense#21175, #G_stored#21167, #G_stored#21182, #G_stored#21197, #G_stored#21212, #frontier#21080, #frontier_alt#21091, #unvisited_alt#21107, #unvisited_in_dense#21110, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_228f7e4e6ce9402eb7108131b8595892

# block kernel 27
# arguments: #frontier_alt#21091 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#21107 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#21080_alt#21155 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#21080_use_dense#21175 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#21167 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21182 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21197 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21212 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_in_dense#21110 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#21080 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##frontier#21080_alt#21155, ##frontier#21080_use_dense#21175, #G_stored#21167, #G_stored#21182, #G_stored#21197, #G_stored#21212, #frontier#21080, #frontier_alt#21091, #unvisited_alt#21107, #unvisited_in_dense#21110, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_48708c8652ec47a8a9b58cd56557f8a2(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v23)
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
# arguments: ##frontier#21080_use_dense#21175 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#21080_alt#21155 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#21167 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21182 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21197 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21212 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#21080 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#21091 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#21107 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#21110 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#21080_in_dense#21158 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#21080_alt#21155, ##frontier#21080_in_dense#21158, #G_stored#21167, #G_stored#21182, #G_stored#21197, #G_stored#21212, #frontier#21080, #frontier_alt#21091, #unvisited_alt#21107, #unvisited_in_dense#21110, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_19713dd3b6774fbdbb23068d7b9de432

# block kernel 29
# arguments: paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), ##frontier#21080_alt#21155 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#21167 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21182 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21197 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21212 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#21080 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#21091 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#21107 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#21110 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #init_arg#21087 :: FiberTensorFType(ElementLevelFType(fv=0)), ##init_arg#21087_local#21686 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##frontier#21080_alt#21155, #G_stored#21167, #G_stored#21182, #G_stored#21197, #G_stored#21212, #frontier#21080, #frontier_alt#21091, #unvisited_alt#21107, #unvisited_in_dense#21110, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_962a6dd404a94d9595ccaa70e0b693a2(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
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
# arguments: #unvisited_stored#21136 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#21137 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#21134 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#21135 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#21080_alt#21155 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#21167 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21182 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21197 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21212 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#21080 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#21091 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#21107 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_est#21138 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_use_dense#21133 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#21080_alt#21155, #G_stored#21167, #G_stored#21182, #G_stored#21197, #G_stored#21212, #frontier#21080, #frontier_alt#21091, #unvisited_alt#21107, #unvisited_use_dense#21133, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_15ec9ebb8fa449a8bafdf03a52602a36

# block kernel 31
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#21080_alt#21155 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#21167 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21182 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21197 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21212 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#21080 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#21091 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#21107 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_nnz_count#21111 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_nnz_delta#23447 :: FiberTensorFType(ElementLevelFType(fv=0)), ##unvisited_nnz_delta#23447_local#23517 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##frontier#21080_alt#21155, #G_stored#21167, #G_stored#21182, #G_stored#21197, #G_stored#21212, #frontier#21080, #frontier_alt#21091, #unvisited_alt#21107, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, #unvisited_nnz_count#21111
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
    Finch.@finch_kernel function kernel_c557084362e344469019e2834be64550(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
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
# arguments: #unvisited_stored#21139 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#21140 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#21141 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#21142 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#21080_alt#21155 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#21167 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21182 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21197 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21212 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#21080 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#21091 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#21107 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#21133 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_to_sparse#21143 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#21080_alt#21155, #G_stored#21167, #G_stored#21182, #G_stored#21197, #G_stored#21212, #frontier#21080, #frontier_alt#21091, #unvisited_alt#21107, #unvisited_to_sparse#21143, #unvisited_use_dense#21133, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_a7fce48cb89e469a96c401d74fab7c9d

# block kernel 33
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#21080_alt#21155 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#21167 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21182 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21197 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21212 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#21080 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#21091 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#21133 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#21107 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#21080_alt#21155, #G_stored#21167, #G_stored#21182, #G_stored#21197, #G_stored#21212, #frontier#21080, #frontier_alt#21091, #unvisited_alt#21107, #unvisited_use_dense#21133, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_b110b5a4f4df460c84f850f1ad234611

# block kernel 34
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#21080_alt#21155 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#21167 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21182 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21197 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21212 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#21080 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#21091 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#21133 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#21107 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#21080_alt#21155, #G_stored#21167, #G_stored#21182, #G_stored#21197, #G_stored#21212, #frontier#21080, #frontier_alt#21091, #unvisited_alt#21107, #unvisited_use_dense#21133, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_3b981b45de0145cca661cdcf7b062dd1(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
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
# arguments: ##unvisited_alt#21107_stored#21146 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##unvisited_alt#21107_stored#21147 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#21144 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#21145 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#21080_alt#21155 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#21167 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21182 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21197 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21212 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#21080 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#21091 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#21107 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_est#21148 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_use_dense#21133 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#21080_alt#21155, #G_stored#21167, #G_stored#21182, #G_stored#21197, #G_stored#21212, #frontier#21080, #frontier_alt#21091, #unvisited_alt#21107, #unvisited_use_dense#21133, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_15ec9ebb8fa449a8bafdf03a52602a36

# block kernel 36
# arguments: #unvisited_alt#21107 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#21080_alt#21155 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#21167 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21182 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21197 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21212 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#21080 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#21091 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #unvisited_nnz_count#21111 :: FiberTensorFType(ElementLevelFType(fv=0)), ##unvisited_nnz_count#21111_local#23861 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##frontier#21080_alt#21155, #G_stored#21167, #G_stored#21182, #G_stored#21197, #G_stored#21212, #frontier#21080, #frontier_alt#21091, #unvisited_alt#21107, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, #unvisited_nnz_count#21111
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
    Finch.@finch_kernel function kernel_9771937d7eab4dc396064b06298a0a32(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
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
# arguments: #unvisited_stored#21149 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#21150 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#21151 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#21152 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#21080_alt#21155 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#21167 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21182 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21197 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21212 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#21080 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#21091 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#21107 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#21133 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_to_sparse#21153 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#21080_alt#21155, #G_stored#21167, #G_stored#21182, #G_stored#21197, #G_stored#21212, #frontier#21080, #frontier_alt#21091, #unvisited_alt#21107, #unvisited_to_sparse#21153, #unvisited_use_dense#21133, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_a7fce48cb89e469a96c401d74fab7c9d

# block kernel 38
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#21080_alt#21155 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#21167 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21182 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21197 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21212 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#21080 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#21091 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#21133 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#21107 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#21080_alt#21155, #G_stored#21167, #G_stored#21182, #G_stored#21197, #G_stored#21212, #frontier#21080, #frontier_alt#21091, #unvisited_alt#21107, #unvisited_use_dense#21133, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_b110b5a4f4df460c84f850f1ad234611

# block kernel 39
# arguments: #unvisited_alt#21107 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#21080_alt#21155 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#21167 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21182 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21197 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21212 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#21080 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#21091 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#21133 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##frontier#21080_alt#21155, #G_stored#21167, #G_stored#21182, #G_stored#21197, #G_stored#21212, #frontier#21080, #frontier_alt#21091, #unvisited_alt#21107, #unvisited_use_dense#21133, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_e7d8fb7b1cfe4f1f91a890063724746f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        for v44 = 1:v19
            for v45 = 1:v20
                v0[v45,v44] &= isequal(v1[v45,v44],0.0)
            end
        end
        return v2,v3,v4,v5,v6,v7,v8,v0,v9,v10,v11,v12,v13,v14,v1,v15,v16,v17,v18
    end
end)

# block kernel 40
# arguments: #unvisited_use_dense#21133 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#21080_alt#21155 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#21167 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21182 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21197 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21212 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#21080 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#21091 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#21107 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_dense#21110 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#21080_alt#21155, #G_stored#21167, #G_stored#21182, #G_stored#21197, #G_stored#21212, #frontier#21080, #frontier_alt#21091, #unvisited_alt#21107, #unvisited_in_dense#21110, #unvisited_use_dense#21133, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_b2ade3af16c445bfa0e86cb2307a6693

# block kernel 41
# arguments: #frontier_stored#21193 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#21194 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_stored#21195 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_size#21196 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#21197 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#21198 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#21080_alt#21155_size#21191 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#21080_alt#21155_size#21192 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#21080_alt#21155 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#21167 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21182 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21212 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#21080 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#21091 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#21107 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#21110 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#21080_est#21199 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#21080_use_dense#21190 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#21080_alt#21155, ##frontier#21080_use_dense#21190, #G_stored#21167, #G_stored#21182, #G_stored#21197, #G_stored#21212, #frontier#21080, #frontier_alt#21091, #unvisited_alt#21107, #unvisited_in_dense#21110, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_8b4d908400114befb147c1699c6c74af(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27)
        v26[] := min(((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)) * max(min(v4[],v5[]),1)),(v6[] * v7[]))
        v27[] := (v26[] > (0.04 * (v6[] * v7[])))
        return v8,v27,v9,v10,v4,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25
    end
end)

# block kernel 42
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_stored#21167 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21182 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21197 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21212 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#21080 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#21091 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#21107 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#21110 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#21080_alt#21155 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ###frontier#21080_alt#21155_nnz_count#21159 :: FiberTensorFType(ElementLevelFType(fv=0)), ####frontier#21080_alt#21155_nnz_count#21159_local#24218 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##frontier#21080_alt#21155, #G_stored#21167, #G_stored#21182, #G_stored#21197, #G_stored#21212, #frontier#21080, #frontier_alt#21091, #unvisited_alt#21107, #unvisited_in_dense#21110, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ###frontier#21080_alt#21155_nnz_count#21159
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
    Finch.@finch_kernel function kernel_4438ad011c004e9194a63edb234d8ff5(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v24)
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
# arguments: ###frontier#21080_alt#21155_stored#21200 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#21080_alt#21155_stored#21201 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#21080_alt#21155_size#21202 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#21080_alt#21155_size#21203 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#21080_alt#21155 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#21167 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21182 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21197 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21212 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#21080 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#21091 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#21107 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#21110 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#21080_use_dense#21190 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#21080_to_sparse#21204 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#21080_alt#21155, ##frontier#21080_to_sparse#21204, ##frontier#21080_use_dense#21190, #G_stored#21167, #G_stored#21182, #G_stored#21197, #G_stored#21212, #frontier#21080, #frontier_alt#21091, #unvisited_alt#21107, #unvisited_in_dense#21110, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_206f8e555cc24f5896315a06cecef6f0

# block kernel 44
# arguments: ##frontier#21080_alt#21155 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#21080_use_dense#21190 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#21167 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21182 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21197 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21212 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#21091 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#21107 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#21110 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#21080 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##frontier#21080_alt#21155, ##frontier#21080_use_dense#21190, #G_stored#21167, #G_stored#21182, #G_stored#21197, #G_stored#21212, #frontier#21080, #frontier_alt#21091, #unvisited_alt#21107, #unvisited_in_dense#21110, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_228f7e4e6ce9402eb7108131b8595892

# block kernel 45
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#21080_alt#21155 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#21080_use_dense#21190 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#21167 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21182 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21197 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21212 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#21091 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#21107 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#21110 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#21080 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##frontier#21080_alt#21155, ##frontier#21080_use_dense#21190, #G_stored#21167, #G_stored#21182, #G_stored#21197, #G_stored#21212, #frontier#21080, #frontier_alt#21091, #unvisited_alt#21107, #unvisited_in_dense#21110, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_7b87f36e206b4cb49e9474459adf0e7a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v23)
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
# arguments: ##frontier#21080_use_dense#21190 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#21080_alt#21155 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#21167 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21182 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21197 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21212 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#21080 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#21091 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#21107 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#21110 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#21080_in_dense#21158 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#21080_alt#21155, ##frontier#21080_in_dense#21158, #G_stored#21167, #G_stored#21182, #G_stored#21197, #G_stored#21212, #frontier#21080, #frontier_alt#21091, #unvisited_alt#21107, #unvisited_in_dense#21110, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_19713dd3b6774fbdbb23068d7b9de432

# block kernel 47
# arguments: #frontier_stored#21208 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##unvisited_alt#21107_size#21209 :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_stored#21210 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_size#21211 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#21212 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##unvisited_alt#21107_stored#21213 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#21080_alt#21155_size#21206 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#21080_alt#21155_size#21207 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#21080_alt#21155 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#21167 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21182 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21197 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#21080 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#21091 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#21107 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#21110 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#21080_est#21214 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#21080_use_dense#21205 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#21080_alt#21155, ##frontier#21080_use_dense#21205, #G_stored#21167, #G_stored#21182, #G_stored#21197, #G_stored#21212, #frontier#21080, #frontier_alt#21091, #unvisited_alt#21107, #unvisited_in_dense#21110, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_aa166045e6544966b700f3dde6b45754(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27)
        v26[] := min(((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)) * max(min(v4[],v5[]),1)),(v6[] * v7[]))
        v27[] := (v26[] > (0.04 * (v6[] * v7[])))
        return v8,v27,v9,v10,v11,v4,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25
    end
end)

# block kernel 48
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#21107 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #G_stored#21167 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21182 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21197 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21212 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#21080 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#21091 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_dense#21110 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#21080_alt#21155 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ###frontier#21080_alt#21155_nnz_count#21159 :: FiberTensorFType(ElementLevelFType(fv=0)), ####frontier#21080_alt#21155_nnz_count#21159_local#24649 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##frontier#21080_alt#21155, #G_stored#21167, #G_stored#21182, #G_stored#21197, #G_stored#21212, #frontier#21080, #frontier_alt#21091, #unvisited_alt#21107, #unvisited_in_dense#21110, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ###frontier#21080_alt#21155_nnz_count#21159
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
    Finch.@finch_kernel function kernel_a32b62b9244041948a60e9c994f30154(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v24)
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
# arguments: ###frontier#21080_alt#21155_stored#21215 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#21080_alt#21155_stored#21216 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#21080_alt#21155_size#21217 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#21080_alt#21155_size#21218 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#21080_alt#21155 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#21167 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21182 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21197 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21212 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#21080 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#21091 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#21107 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#21110 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#21080_use_dense#21205 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#21080_to_sparse#21219 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#21080_alt#21155, ##frontier#21080_to_sparse#21219, ##frontier#21080_use_dense#21205, #G_stored#21167, #G_stored#21182, #G_stored#21197, #G_stored#21212, #frontier#21080, #frontier_alt#21091, #unvisited_alt#21107, #unvisited_in_dense#21110, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_206f8e555cc24f5896315a06cecef6f0

# block kernel 50
# arguments: ##frontier#21080_alt#21155 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#21080_use_dense#21205 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#21167 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21182 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21197 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21212 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#21091 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#21107 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#21110 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#21080 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##frontier#21080_alt#21155, ##frontier#21080_use_dense#21205, #G_stored#21167, #G_stored#21182, #G_stored#21197, #G_stored#21212, #frontier#21080, #frontier_alt#21091, #unvisited_alt#21107, #unvisited_in_dense#21110, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_228f7e4e6ce9402eb7108131b8595892

# block kernel 51
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#21107 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#21080_alt#21155 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#21080_use_dense#21205 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#21167 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21182 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21197 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21212 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#21091 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_dense#21110 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#21080 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##frontier#21080_alt#21155, ##frontier#21080_use_dense#21205, #G_stored#21167, #G_stored#21182, #G_stored#21197, #G_stored#21212, #frontier#21080, #frontier_alt#21091, #unvisited_alt#21107, #unvisited_in_dense#21110, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_dcd5c948c06144c796e00563bd4e2399(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v23)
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
# arguments: ##frontier#21080_use_dense#21205 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#21080_alt#21155 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#21167 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21182 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21197 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21212 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#21080 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#21091 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#21107 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#21110 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#21080_in_dense#21158 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#21080_alt#21155, ##frontier#21080_in_dense#21158, #G_stored#21167, #G_stored#21182, #G_stored#21197, #G_stored#21212, #frontier#21080, #frontier_alt#21091, #unvisited_alt#21107, #unvisited_in_dense#21110, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_19713dd3b6774fbdbb23068d7b9de432

# block kernel 53
# arguments: ##frontier#21080_stored#21099 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#21080_stored#21100 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#21091_size#21097 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier_alt#21091_size#21098 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#21080_alt#21155 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#21080_in_dense#21158 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#21167 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21182 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21197 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21212 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#21080 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#21091 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#21107 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#21110 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_est#21101 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_use_dense#21096 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#21080_alt#21155, ##frontier#21080_in_dense#21158, #G_stored#21167, #G_stored#21182, #G_stored#21197, #G_stored#21212, #frontier#21080, #frontier_alt#21091, #frontier_use_dense#21096, #unvisited_alt#21107, #unvisited_in_dense#21110, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_a8b28845f87d49609519e3060206aa45(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25)
        v24[] := min((max(v0[],1) * max(v1[],1)),(v2[] * v3[]))
        v25[] := (v24[] > (0.04 * (v2[] * v3[])))
        return v4,v5,v6,v7,v8,v9,v10,v11,v25,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23
    end
end)

# block kernel 54
# arguments: ##frontier#21080_alt#21155 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#21080_in_dense#21158 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#21167 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21182 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21197 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21212 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#21080 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#21107 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#21110 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#21091 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier_alt#21091_nnz_count#21095 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier_alt#21091_nnz_count#21095_local#25144 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##frontier#21080_alt#21155, ##frontier#21080_in_dense#21158, #G_stored#21167, #G_stored#21182, #G_stored#21197, #G_stored#21212, #frontier#21080, #frontier_alt#21091, #unvisited_alt#21107, #unvisited_in_dense#21110, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ##frontier_alt#21091_nnz_count#21095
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
    Finch.@finch_kernel function kernel_5fc03492df4741bdb792023f11b4e911(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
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
# arguments: ##frontier_alt#21091_stored#21102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#21091_stored#21103 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#21091_size#21104 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier_alt#21091_size#21105 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#21080_alt#21155 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#21080_in_dense#21158 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#21167 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21182 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21197 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21212 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#21080 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#21091 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#21107 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#21110 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_use_dense#21096 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_to_sparse#21106 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#21080_alt#21155, ##frontier#21080_in_dense#21158, #G_stored#21167, #G_stored#21182, #G_stored#21197, #G_stored#21212, #frontier#21080, #frontier_alt#21091, #frontier_to_sparse#21106, #frontier_use_dense#21096, #unvisited_alt#21107, #unvisited_in_dense#21110, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_2ff36f1066464282bac1a647dfd0f1f6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25)
        v24[] := ((v0[] * v1[]) > (0.04 * (v2[] * v3[])))
        v25 .= false
        v25[] <<Finch.initwrite(false)>>= !(v24[])
        return v4,v5,v6,v7,v8,v9,v10,v11,v25,v24,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23
    end
end)

# block kernel 56
# arguments: ##frontier#21080_alt#21155 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#21080_in_dense#21158 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#21167 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21182 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21197 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21212 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#21080 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#21091 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_use_dense#21096 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#21107 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#21110 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##frontier#21080_alt#21155, ##frontier#21080_in_dense#21158, #G_stored#21167, #G_stored#21182, #G_stored#21197, #G_stored#21212, #frontier#21080, #frontier_alt#21091, #frontier_use_dense#21096, #unvisited_alt#21107, #unvisited_in_dense#21110, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_f377cc59e31446cfb1a3df4202fa61d7(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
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
# arguments: ##frontier#21080_alt#21155 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#21080_in_dense#21158 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#21167 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21182 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21197 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21212 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#21080 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#21091 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_use_dense#21096 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#21107 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#21110 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##frontier#21080_alt#21155, ##frontier#21080_in_dense#21158, #G_stored#21167, #G_stored#21182, #G_stored#21197, #G_stored#21212, #frontier#21080, #frontier_alt#21091, #frontier_use_dense#21096, #unvisited_alt#21107, #unvisited_in_dense#21110, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_f377cc59e31446cfb1a3df4202fa61d7

# block kernel 58
# arguments: ##frontier#21080_stored#21099 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#21080_stored#21100 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#21091_size#21097 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier_alt#21091_size#21098 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#21080_alt#21155 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#21080_in_dense#21158 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#21167 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21182 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21197 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21212 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#21080 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#21091 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#21107 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#21110 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_est#21101 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_use_dense#21096 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#21080_alt#21155, ##frontier#21080_in_dense#21158, #G_stored#21167, #G_stored#21182, #G_stored#21197, #G_stored#21212, #frontier#21080, #frontier_alt#21091, #frontier_use_dense#21096, #unvisited_alt#21107, #unvisited_in_dense#21110, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_a8b28845f87d49609519e3060206aa45

# block kernel 59
# arguments: #frontier#21080 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#21080_alt#21155 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#21080_in_dense#21158 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#21167 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21182 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21197 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21212 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_alt#21107 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#21110 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#21091 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier_alt#21091_nnz_count#21095 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier_alt#21091_nnz_count#21095_local#25508 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##frontier#21080_alt#21155, ##frontier#21080_in_dense#21158, #G_stored#21167, #G_stored#21182, #G_stored#21197, #G_stored#21212, #frontier#21080, #frontier_alt#21091, #unvisited_alt#21107, #unvisited_in_dense#21110, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ##frontier_alt#21091_nnz_count#21095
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
    Finch.@finch_kernel function kernel_1a02b317499b4732aa6a68e82b14d6f7(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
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
# arguments: ##frontier_alt#21091_stored#21102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#21091_stored#21103 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#21091_size#21104 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier_alt#21091_size#21105 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#21080_alt#21155 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#21080_in_dense#21158 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#21167 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21182 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21197 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21212 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#21080 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#21091 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#21107 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#21110 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_use_dense#21096 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_to_sparse#21106 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#21080_alt#21155, ##frontier#21080_in_dense#21158, #G_stored#21167, #G_stored#21182, #G_stored#21197, #G_stored#21212, #frontier#21080, #frontier_alt#21091, #frontier_to_sparse#21106, #frontier_use_dense#21096, #unvisited_alt#21107, #unvisited_in_dense#21110, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_2ff36f1066464282bac1a647dfd0f1f6

# block kernel 61
# arguments: #frontier_alt#21091 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#21080_alt#21155 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#21080_in_dense#21158 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#21167 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21182 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21197 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21212 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#21080 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_use_dense#21096 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#21107 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#21110 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##frontier#21080_alt#21155, ##frontier#21080_in_dense#21158, #G_stored#21167, #G_stored#21182, #G_stored#21197, #G_stored#21212, #frontier#21080, #frontier_alt#21091, #frontier_use_dense#21096, #unvisited_alt#21107, #unvisited_in_dense#21110, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_f8c20ebf1c514c68b5eb5ddc1b91ef8b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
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
# arguments: #frontier#21080 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#21080_alt#21155 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#21080_in_dense#21158 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#21167 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21182 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21197 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21212 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#21091 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_use_dense#21096 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#21107 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#21110 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##frontier#21080_alt#21155, ##frontier#21080_in_dense#21158, #G_stored#21167, #G_stored#21182, #G_stored#21197, #G_stored#21212, #frontier#21080, #frontier_alt#21091, #frontier_use_dense#21096, #unvisited_alt#21107, #unvisited_in_dense#21110, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_d1294c3339dc4e29b6dcb2a386920343(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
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
# arguments: #frontier_use_dense#21096 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#21080_alt#21155 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#21080_in_dense#21158 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#21167 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21182 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21197 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21212 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#21080 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#21091 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#21107 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#21110 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_in_dense#21094 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#21080_alt#21155, ##frontier#21080_in_dense#21158, #G_stored#21167, #G_stored#21182, #G_stored#21197, #G_stored#21212, #frontier#21080, #frontier_alt#21091, #frontier_in_dense#21094, #frontier_use_dense#21096, #unvisited_alt#21107, #unvisited_in_dense#21110, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_c4b0e049b9cf41f8aaa6ed8bf16e5d69(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        v21 .= false
        v21[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v5,v6,v7,v8,v21,v0,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20
    end
end)

# block kernel 64
# arguments: #frontier_alt#21091 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#21080_alt#21155 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#21080_in_dense#21158 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#21167 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21182 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21197 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21212 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#21080 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_in_dense#21094 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#21107 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#21110 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), #nonempty_local#25797 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool)
# produces: ##frontier#21080_alt#21155, ##frontier#21080_in_dense#21158, #G_stored#21167, #G_stored#21182, #G_stored#21197, #G_stored#21212, #frontier#21080, #frontier_alt#21091, #frontier_in_dense#21094, #unvisited_alt#21107, #unvisited_in_dense#21110, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_53737d95a1fd4235aee734925c0a2fba(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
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
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#21080_alt#21155 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#21080_in_dense#21158 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#21167 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21182 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21197 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21212 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#21080 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#21091 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_in_dense#21094 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#21107 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#21110 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), #nonempty_local#25871 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool)
# produces: ##frontier#21080_alt#21155, ##frontier#21080_in_dense#21158, #G_stored#21167, #G_stored#21182, #G_stored#21197, #G_stored#21212, #frontier#21080, #frontier_alt#21091, #frontier_in_dense#21094, #unvisited_alt#21107, #unvisited_in_dense#21110, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_36120a55223d491285ca8bf13e254504(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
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
# arguments: #unvisited_in_dense#21110 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#21080_in_dense#21158 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_alt#21154 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#21080_in_dense#21158, #unvisited_in_alt#21154, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_322095dc3b2a41998a010485b94a3441(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v10 .= false
        v10[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v10,v2,v3,v4,v5,v6,v7,v8,v9
    end
end)

# block kernel 67
# arguments: bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #condition#21088 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #condition#21088, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_f9f0ce790d52476697eae948336a76f7(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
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
# arguments: #W_alt#21220 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #condition#21088 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#21223 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #W_alt#21220, #W_in_dense#21223, #condition#21088, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_ac2d80a592f142fb9ce9f663d4bb6e3b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v10[] := false
        return v0,v10,v1,v2,v3,v4,v5,v6,v7,v8,v9
    end
end)

# block kernel 69
# arguments: #W_alt#21220 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#21223 :: FiberTensorFType(ElementLevelFType(fv=False)), #condition#21088 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#21236 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_in_dense#21239 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #W_alt#21220, #W_in_dense#21223, #condition#21088, #upd_alt#21236, #upd_in_dense#21239, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_ffa0f144022040e3a57baf0bf4e4a85e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12[] := false
        return v0,v1,v2,v3,v12,v4,v5,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 70
# arguments: d :: FiberTensorFType(ElementLevelFType(fv=0)), #H_slice#21074 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), #H_size#21075 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#21076 :: FiberTensorFType(ElementLevelFType(fv=0)), #W_alt#21220 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_alt#21236 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #init_arg#21089 :: FiberTensorFType(ElementLevelFType(fv=0)), ##init_arg#21089_local#26071 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: #H_size#21075, #H_size#21076, #H_slice#21074, #W_alt#21220, #upd_alt#21236, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_149c67ddd18d4f349f2eaa458df0f81f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v18,v19)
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
# arguments: ##H_slice#21074_stored#21228 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##H_slice#21074_stored#21229 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##W_alt#21220_size#21226 :: FiberTensorFType(ElementLevelFType(fv=0)), ##W_alt#21220_size#21227 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#21075 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#21076 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_slice#21074 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #W_alt#21220 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_alt#21236 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #W_est#21230 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #W_use_dense#21225 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #H_size#21075, #H_size#21076, #H_slice#21074, #W_alt#21220, #W_use_dense#21225, #upd_alt#21236, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_34179f9369ac444e9b41030fce4972b4(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v17[] := min((v0[] * v1[]),(v2[] * v3[]))
        v18[] := (v17[] > (0.04 * (v2[] * v3[])))
        return v4,v5,v6,v7,v18,v8,v9,v10,v11,v12,v13,v14,v15,v16
    end
end)

# block kernel 72
# arguments: #H_slice#21074 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #H_size#21075 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#21076 :: FiberTensorFType(ElementLevelFType(fv=0)), #upd_alt#21236 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #W_alt#21220 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##W_alt#21220_nnz_count#21224 :: FiberTensorFType(ElementLevelFType(fv=0)), ###W_alt#21220_nnz_count#21224_local#26180 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: #H_size#21075, #H_size#21076, #W_alt#21220, #upd_alt#21236, G, H, W, bc_update, d, nS0, paths, upd, ##W_alt#21220_nnz_count#21224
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
    Finch.@finch_kernel function kernel_059267c02e664190a85c242c9b9e0c10(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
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
# arguments: ##W_alt#21220_stored#21231 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##W_alt#21220_stored#21232 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##W_alt#21220_size#21233 :: FiberTensorFType(ElementLevelFType(fv=0)), ##W_alt#21220_size#21234 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#21075 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#21076 :: FiberTensorFType(ElementLevelFType(fv=0)), #W_alt#21220 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_alt#21236 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #W_use_dense#21225 :: FiberTensorFType(ElementLevelFType(fv=False)), #W_to_sparse#21235 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #H_size#21075, #H_size#21076, #W_alt#21220, #W_to_sparse#21235, #W_use_dense#21225, #upd_alt#21236, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_5350493056e6403a99c0d51ed2af39ad(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v16[] := ((v0[] * v1[]) > (0.04 * (v2[] * v3[])))
        v17 .= false
        v17[] <<Finch.initwrite(false)>>= !(v16[])
        return v4,v5,v6,v17,v16,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 74
# arguments: #W_alt#21220 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #H_size#21075 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#21076 :: FiberTensorFType(ElementLevelFType(fv=0)), #W_use_dense#21225 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#21236 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: #H_size#21075, #H_size#21076, #W_alt#21220, #W_use_dense#21225, #upd_alt#21236, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_c63559bce1d24ddf9c79f3b188983a79(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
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
# arguments: #H_slice#21074 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #H_size#21075 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#21076 :: FiberTensorFType(ElementLevelFType(fv=0)), #W_alt#21220 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_use_dense#21225 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#21236 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: #H_size#21075, #H_size#21076, #W_alt#21220, #W_use_dense#21225, #upd_alt#21236, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_3a5fc283eeaf4786a6265dee5555020b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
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
# arguments: #W_use_dense#21225 :: FiberTensorFType(ElementLevelFType(fv=False)), #H_size#21075 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#21076 :: FiberTensorFType(ElementLevelFType(fv=0)), #W_alt#21220 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_alt#21236 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#21223 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #H_size#21075, #H_size#21076, #W_alt#21220, #W_in_dense#21223, #W_use_dense#21225, #upd_alt#21236, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_c4fcf1b797f2484b8973ffe3fc07eb46(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v13,v0,v4,v5,v6,v7,v8,v9,v10,v11,v12
    end
end)

# block kernel 77
# arguments: d :: FiberTensorFType(ElementLevelFType(fv=0)), #H_slice#21077 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), #W_alt#21220 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#21223 :: FiberTensorFType(ElementLevelFType(fv=False)), #W_use_dense#21225 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#21236 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #init_arg#21090 :: FiberTensorFType(ElementLevelFType(fv=0)), ##init_arg#21090_local#26424 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: #H_slice#21077, #W_alt#21220, #W_in_dense#21223, #W_use_dense#21225, #upd_alt#21236, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_5f1edf7ec0894ccbb8a19baf05b54743(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v18,v19)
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
# arguments: ##H_slice#21077_stored#21244 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##H_slice#21077_stored#21245 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##upd_alt#21236_size#21242 :: FiberTensorFType(ElementLevelFType(fv=0)), ##upd_alt#21236_size#21243 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_slice#21077 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #W_alt#21220 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#21223 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#21236 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_est#21246 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #upd_use_dense#21241 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #H_slice#21077, #W_alt#21220, #W_in_dense#21223, #upd_alt#21236, #upd_use_dense#21241, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_12b6902d424c48bdaa127c6930451af1(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v16[] := min((v0[] * v1[]),(v2[] * v3[]))
        v17[] := (v16[] > (0.04 * (v2[] * v3[])))
        return v4,v5,v6,v7,v17,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 79
# arguments: #H_slice#21077 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #W_alt#21220 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#21223 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_alt#21236 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##upd_alt#21236_nnz_count#21240 :: FiberTensorFType(ElementLevelFType(fv=0)), ###upd_alt#21236_nnz_count#21240_local#26532 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: #W_alt#21220, #W_in_dense#21223, #upd_alt#21236, G, H, W, bc_update, d, nS0, paths, upd, ##upd_alt#21236_nnz_count#21240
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
    Finch.@finch_kernel function kernel_c3beeca3c73a4cc0b6ff8d05a54907c6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v17)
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
# arguments: ##upd_alt#21236_stored#21247 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##upd_alt#21236_stored#21248 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##upd_alt#21236_size#21249 :: FiberTensorFType(ElementLevelFType(fv=0)), ##upd_alt#21236_size#21250 :: FiberTensorFType(ElementLevelFType(fv=0)), #W_alt#21220 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#21223 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#21236 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_use_dense#21241 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_to_sparse#21251 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #W_alt#21220, #W_in_dense#21223, #upd_alt#21236, #upd_to_sparse#21251, #upd_use_dense#21241, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_73e2d598754f4428aa2c08d5b816dc1f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v15[] := ((v0[] * v1[]) > (0.04 * (v2[] * v3[])))
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= !(v15[])
        return v4,v5,v6,v16,v15,v7,v8,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 81
# arguments: #upd_alt#21236 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_alt#21220 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#21223 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_use_dense#21241 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: #W_alt#21220, #W_in_dense#21223, #upd_alt#21236, #upd_use_dense#21241, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_3827a358496d4b8c9e87cab80fe3beb5(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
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
# arguments: #H_slice#21077 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #W_alt#21220 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#21223 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#21236 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_use_dense#21241 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: #W_alt#21220, #W_in_dense#21223, #upd_alt#21236, #upd_use_dense#21241, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_cd1059ea689a4c22805dad92897dee80(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v16)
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
# arguments: #upd_use_dense#21241 :: FiberTensorFType(ElementLevelFType(fv=False)), #W_alt#21220 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#21223 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#21236 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_in_dense#21239 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #W_alt#21220, #W_in_dense#21223, #upd_alt#21236, #upd_in_dense#21239, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_e7a2ab18436445beae53a372114a9390(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v12,v4,v5,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 84
# arguments: ##H_slice#21077_stored#21255 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##H_slice#21077_stored#21256 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##upd_alt#21236_size#21253 :: FiberTensorFType(ElementLevelFType(fv=0)), ##upd_alt#21236_size#21254 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_slice#21077 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #W_alt#21220 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#21223 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#21236 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_est#21257 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #upd_use_dense#21252 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #H_slice#21077, #W_alt#21220, #W_in_dense#21223, #upd_alt#21236, #upd_use_dense#21252, G, H, W, bc_update, d, nS0, paths, upd
# reuses kernel_12b6902d424c48bdaa127c6930451af1

# block kernel 85
# arguments: #H_slice#21077 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #W_alt#21220 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#21223 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_alt#21236 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##upd_alt#21236_nnz_count#21240 :: FiberTensorFType(ElementLevelFType(fv=0)), ###upd_alt#21236_nnz_count#21240_local#26825 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: #W_alt#21220, #W_in_dense#21223, #upd_alt#21236, G, H, W, bc_update, d, nS0, paths, upd, ##upd_alt#21236_nnz_count#21240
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
    Finch.@finch_kernel function kernel_d0c44f02e08c4709b05314ecd24585e7(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v17)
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
# arguments: ##upd_alt#21236_stored#21258 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##upd_alt#21236_stored#21259 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##upd_alt#21236_size#21260 :: FiberTensorFType(ElementLevelFType(fv=0)), ##upd_alt#21236_size#21261 :: FiberTensorFType(ElementLevelFType(fv=0)), #W_alt#21220 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#21223 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#21236 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_use_dense#21252 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_to_sparse#21262 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #W_alt#21220, #W_in_dense#21223, #upd_alt#21236, #upd_to_sparse#21262, #upd_use_dense#21252, G, H, W, bc_update, d, nS0, paths, upd
# reuses kernel_73e2d598754f4428aa2c08d5b816dc1f

# block kernel 87
# arguments: #upd_alt#21236 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_alt#21220 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#21223 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_use_dense#21252 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: #W_alt#21220, #W_in_dense#21223, #upd_alt#21236, #upd_use_dense#21252, G, H, W, bc_update, d, nS0, paths, upd
# reuses kernel_3827a358496d4b8c9e87cab80fe3beb5

# block kernel 88
# arguments: #H_slice#21077 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #W_alt#21220 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#21223 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#21236 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_use_dense#21252 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: #W_alt#21220, #W_in_dense#21223, #upd_alt#21236, #upd_use_dense#21252, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_e91eab5159624499a9524507e4d88de0(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v16)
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
# arguments: #upd_use_dense#21252 :: FiberTensorFType(ElementLevelFType(fv=False)), #W_alt#21220 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#21223 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#21236 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_in_dense#21239 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #W_alt#21220, #W_in_dense#21223, #upd_alt#21236, #upd_in_dense#21239, G, H, W, bc_update, d, nS0, paths, upd
# reuses kernel_e7a2ab18436445beae53a372114a9390

# block kernel 90
# arguments: bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_alt#21236 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_alt#21220 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#21223 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_in_dense#21239 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: #W_alt#21220, #W_in_dense#21223, #upd_alt#21236, #upd_in_dense#21239, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_1139d01bfd6f4469b6322d8fd73c162b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        for v29 = 1:v12
            for v30 = 1:v13
                v0[v30,v29] += (v1[v30,v29] * v2[v30,v29])
            end
        end
        return v3,v4,v1,v5,v6,v7,v8,v0,v9,v10,v2,v11
    end
end)

# block kernel 91
# arguments: bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_alt#21220 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#21223 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#21236 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_in_dense#21239 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #W_alt#21220, #W_in_dense#21223, #upd_alt#21236, #upd_in_dense#21239, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_6e16dfa9715c42a992fa257a7091705b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        for v29 = 1:v12
            for v30 = 1:v13
                v0[v30,v29] += (v1[v30,v29] * v2[v30,v29])
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v0,v10,v11,v2,v1
    end
end)

# block kernel 92
# arguments: d :: FiberTensorFType(ElementLevelFType(fv=0)), #W_alt#21220 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#21223 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#21236 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_in_dense#21239 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #d#21085 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#21088 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #W_alt#21220, #W_in_dense#21223, #condition#21088, #upd_alt#21236, #upd_in_dense#21239, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_75e01f9046174109b97a74ef1e46a198(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v12[] := (v0[] - 1)
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= (v12[] > 2)
        return v1,v2,v13,v3,v4,v5,v6,v7,v8,v12,v9,v10,v11
    end
end)

# block kernel 93
# arguments: bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), centrality :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #centrality#21083 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #nS0_local#27159 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: centrality
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v4 = Finch.Scalar{0, Int64}(0)
        v5 = 1
        v6 = 1
    Finch.@finch_kernel function kernel_013bf9f15d9e4db499ccbfb560754d5a(v0,v1,v2,v3,v4,v5,v6)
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
    local nS0, nG0, paths, H, unvisited, _unvisited_nnz_count_21111, bc_update, W, upd, frontier, d, nonempty, __unvisited_nnz_count_21111_local_21312, _init_arg_21081, _init_arg_21082, _frontier_21080, _init_arg_21092, _init_arg_21093, _frontier_alt_21091, __frontier_alt_21091_nnz_count_21095, _frontier_in_dense_21094, _init_arg_21108, _init_arg_21109, _unvisited_alt_21107, _unvisited_in_dense_21110, _init_arg_21156, _init_arg_21157, __frontier_21080_alt_21155, ___frontier_21080_alt_21155_nnz_count_21159, __frontier_21080_in_dense_21158, _G_stored_21167, _G_stored_21182, _G_stored_21197, _G_stored_21212, _init_arg_21087, __init_arg_21087_local_21614, _unvisited_size_21113, _unvisited_size_21114, _unvisited_stored_21115, _unvisited_stored_21116, _unvisited_est_21117, _unvisited_use_dense_21112, _unvisited_nnz_delta_21827, __unvisited_nnz_delta_21827_local_21897, _unvisited_stored_21118, _unvisited_stored_21119, _unvisited_size_21120, _unvisited_size_21121, _unvisited_to_sparse_21122, _unvisited_size_21123, _unvisited_size_21124, __unvisited_alt_21107_stored_21125, __unvisited_alt_21107_stored_21126, _unvisited_est_21127, __unvisited_nnz_count_21111_local_22241, _unvisited_stored_21128, _unvisited_stored_21129, _unvisited_size_21130, _unvisited_size_21131, _unvisited_to_sparse_21132, ___frontier_21080_alt_21155_size_21161, ___frontier_21080_alt_21155_size_21162, __frontier_alt_21091_size_21163, _unvisited_stored_21164, __frontier_alt_21091_size_21165, _G_size_21166, _unvisited_stored_21168, __frontier_21080_est_21169, __frontier_21080_use_dense_21160, ____frontier_21080_alt_21155_nnz_count_21159_local_22598, ___frontier_21080_alt_21155_stored_21170, ___frontier_21080_alt_21155_stored_21171, ___frontier_21080_alt_21155_size_21172, ___frontier_21080_alt_21155_size_21173, __frontier_21080_to_sparse_21174, ___frontier_21080_alt_21155_size_21176, ___frontier_21080_alt_21155_size_21177, __frontier_alt_21091_size_21178, __unvisited_alt_21107_size_21179, __frontier_alt_21091_size_21180, _G_size_21181, __unvisited_alt_21107_stored_21183, __frontier_21080_est_21184, __frontier_21080_use_dense_21175, ____frontier_21080_alt_21155_nnz_count_21159_local_23029, ___frontier_21080_alt_21155_stored_21185, ___frontier_21080_alt_21155_stored_21186, ___frontier_21080_alt_21155_size_21187, ___frontier_21080_alt_21155_size_21188, __frontier_21080_to_sparse_21189, __init_arg_21087_local_21686, _unvisited_size_21134, _unvisited_size_21135, _unvisited_stored_21136, _unvisited_stored_21137, _unvisited_est_21138, _unvisited_use_dense_21133, _unvisited_nnz_delta_23447, __unvisited_nnz_delta_23447_local_23517, _unvisited_stored_21139, _unvisited_stored_21140, _unvisited_size_21141, _unvisited_size_21142, _unvisited_to_sparse_21143, _unvisited_size_21144, _unvisited_size_21145, __unvisited_alt_21107_stored_21146, __unvisited_alt_21107_stored_21147, _unvisited_est_21148, __unvisited_nnz_count_21111_local_23861, _unvisited_stored_21149, _unvisited_stored_21150, _unvisited_size_21151, _unvisited_size_21152, _unvisited_to_sparse_21153, ___frontier_21080_alt_21155_size_21191, ___frontier_21080_alt_21155_size_21192, _frontier_stored_21193, _unvisited_stored_21194, _frontier_stored_21195, _G_size_21196, _unvisited_stored_21198, __frontier_21080_est_21199, __frontier_21080_use_dense_21190, ____frontier_21080_alt_21155_nnz_count_21159_local_24218, ___frontier_21080_alt_21155_stored_21200, ___frontier_21080_alt_21155_stored_21201, ___frontier_21080_alt_21155_size_21202, ___frontier_21080_alt_21155_size_21203, __frontier_21080_to_sparse_21204, ___frontier_21080_alt_21155_size_21206, ___frontier_21080_alt_21155_size_21207, _frontier_stored_21208, __unvisited_alt_21107_size_21209, _frontier_stored_21210, _G_size_21211, __unvisited_alt_21107_stored_21213, __frontier_21080_est_21214, __frontier_21080_use_dense_21205, ____frontier_21080_alt_21155_nnz_count_21159_local_24649, ___frontier_21080_alt_21155_stored_21215, ___frontier_21080_alt_21155_stored_21216, ___frontier_21080_alt_21155_size_21217, ___frontier_21080_alt_21155_size_21218, __frontier_21080_to_sparse_21219, __frontier_alt_21091_size_21097, __frontier_alt_21091_size_21098, __frontier_21080_stored_21099, __frontier_21080_stored_21100, _frontier_est_21101, _frontier_use_dense_21096, ___frontier_alt_21091_nnz_count_21095_local_25144, __frontier_alt_21091_stored_21102, __frontier_alt_21091_stored_21103, __frontier_alt_21091_size_21104, __frontier_alt_21091_size_21105, _frontier_to_sparse_21106, ___frontier_alt_21091_nnz_count_21095_local_25508, _nonempty_local_25797, _nonempty_local_25871, _unvisited_in_alt_21154, _condition_21088, _init_arg_21221, _init_arg_21222, _W_alt_21220, __W_alt_21220_nnz_count_21224, _W_in_dense_21223, _init_arg_21237, _init_arg_21238, _upd_alt_21236, __upd_alt_21236_nnz_count_21240, _upd_in_dense_21239, _H_size_21075, _H_size_21076, _H_slice_21074, _init_arg_21089, __init_arg_21089_local_26071, __W_alt_21220_size_21226, __W_alt_21220_size_21227, __H_slice_21074_stored_21228, __H_slice_21074_stored_21229, _W_est_21230, _W_use_dense_21225, ___W_alt_21220_nnz_count_21224_local_26180, __W_alt_21220_stored_21231, __W_alt_21220_stored_21232, __W_alt_21220_size_21233, __W_alt_21220_size_21234, _W_to_sparse_21235, _H_slice_21077, _init_arg_21090, __init_arg_21090_local_26424, __upd_alt_21236_size_21242, __upd_alt_21236_size_21243, __H_slice_21077_stored_21244, __H_slice_21077_stored_21245, _upd_est_21246, _upd_use_dense_21241, ___upd_alt_21236_nnz_count_21240_local_26532, __upd_alt_21236_stored_21247, __upd_alt_21236_stored_21248, __upd_alt_21236_size_21249, __upd_alt_21236_size_21250, _upd_to_sparse_21251, __upd_alt_21236_size_21253, __upd_alt_21236_size_21254, __H_slice_21077_stored_21255, __H_slice_21077_stored_21256, _upd_est_21257, _upd_use_dense_21252, ___upd_alt_21236_nnz_count_21240_local_26825, __upd_alt_21236_stored_21258, __upd_alt_21236_stored_21259, __upd_alt_21236_size_21260, __upd_alt_21236_size_21261, _upd_to_sparse_21262, _d_21085, centrality, _centrality_21083, _nS0_local_27159
    glam_args = (G, S, )
    nS0 = glam_size(S, 0)
    nG0 = glam_size(G, 0)
    paths = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(nS0[]) * Int(nG0[]))), Int(nG0[])), Int(nS0[])))
    H = Finch.Tensor(Finch.SparseHashLevel{Int64}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, fill(Bool(false), 0)), Int(nG0[]), Finch.PlusOneVector(zeros(Int64, 0 * Int(nS0[]) + 1)), Finch.PlusOneVector(Int64[])), Int(nS0[])), Int(nG0[]), 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(zeros(Int64, 2)), UInt8[], Int64[], Tuple{Int64,Int64,UInt8}[], Int64[], zeros(Int, 1)))
    unvisited = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(nS0[]) * Int(nG0[]))), Int(nG0[])), Int(nS0[])))
    _unvisited_nnz_count_21111 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
    _unvisited_nnz_count_21111 = glam_release!(_unvisited_nnz_count_21111, glam_args)
    bc_update = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(nS0[]) * Int(nG0[]))), Int(nG0[])), Int(nS0[])))
    W = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(nS0[]) * Int(nG0[]))), Int(nG0[]), Finch.PlusOneVector(zeros(Int64, Int(nS0[]) + 1)), zeros(Bool, Int(nS0[]) * Int(nG0[])), Finch.PlusOneVector(Int64[])), Int(nS0[])))
    upd = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(nS0[]) * Int(nG0[]))), Int(nG0[]), Finch.PlusOneVector(zeros(Int64, Int(nS0[]) + 1)), zeros(Bool, Int(nS0[]) * Int(nG0[])), Finch.PlusOneVector(Int64[])), Int(nS0[])))
    nG0 = glam_release!(nG0, glam_args)
    frontier = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(S, 0), finch_size(S, 1), ))
    d = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    nonempty = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    _unvisited_nnz_count_21111 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    __unvisited_nnz_count_21111_local_21312 = Finch.Scalar{0, Int64}(0)
    (G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, _unvisited_nnz_count_21111, ) = kernel_095eceeeabe04684a4e1b937c104cfa5(S, paths, unvisited, G, H, W, bc_update, nS0, upd, frontier, d, nonempty, _unvisited_nnz_count_21111, __unvisited_nnz_count_21111_local_21312, finch_size(S, 0), finch_size(S, 1), finch_size(unvisited, 0), finch_size(unvisited, 1))
    __unvisited_nnz_count_21111_local_21312 = glam_release!(__unvisited_nnz_count_21111_local_21312, glam_args)
    _init_arg_21081 = glam_size(frontier, 0)
    _init_arg_21082 = glam_size(frontier, 1)
    _frontier_21080 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(_init_arg_21081[]) * Int(_init_arg_21082[]))), Int(_init_arg_21082[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_21081[]) + 1)), zeros(Bool, Int(_init_arg_21081[]) * Int(_init_arg_21082[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_21081[])))
    _init_arg_21081 = glam_release!(_init_arg_21081, glam_args)
    _init_arg_21082 = glam_release!(_init_arg_21082, glam_args)
    _init_arg_21092 = glam_size(frontier, 0)
    _init_arg_21093 = glam_size(frontier, 1)
    _frontier_alt_21091 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(_init_arg_21092[]) * Int(_init_arg_21093[]))), Int(_init_arg_21093[])), Int(_init_arg_21092[])))
    _init_arg_21092 = glam_release!(_init_arg_21092, glam_args)
    _init_arg_21093 = glam_release!(_init_arg_21093, glam_args)
    __frontier_alt_21091_nnz_count_21095 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
    __frontier_alt_21091_nnz_count_21095 = glam_release!(__frontier_alt_21091_nnz_count_21095, glam_args)
    _frontier_in_dense_21094 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (_frontier_21080, _frontier_alt_21091, _frontier_in_dense_21094, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, ) = kernel_f5b8e6e2ef82409183d479580bd9440b(_frontier_21080, _frontier_alt_21091, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, _frontier_in_dense_21094)
    _init_arg_21108 = glam_size(unvisited, 0)
    _init_arg_21109 = glam_size(unvisited, 1)
    _unvisited_alt_21107 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_21108[]) * Int(_init_arg_21109[]))), Int(_init_arg_21109[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_21108[]) + 1)), zeros(Bool, Int(_init_arg_21108[]) * Int(_init_arg_21109[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_21108[])))
    _init_arg_21108 = glam_release!(_init_arg_21108, glam_args)
    _init_arg_21109 = glam_release!(_init_arg_21109, glam_args)
    _unvisited_in_dense_21110 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (_frontier_21080, _frontier_alt_21091, _frontier_in_dense_21094, _unvisited_alt_21107, _unvisited_in_dense_21110, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, ) = kernel_fa8d249937cc46b798f841d1322190be(_frontier_21080, _frontier_alt_21091, _frontier_in_dense_21094, _unvisited_alt_21107, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, _unvisited_in_dense_21110)
    _init_arg_21156 = glam_size(_frontier_21080, 0)
    _init_arg_21157 = glam_size(_frontier_21080, 1)
    __frontier_21080_alt_21155 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(_init_arg_21156[]) * Int(_init_arg_21157[]))), Int(_init_arg_21157[])), Int(_init_arg_21156[])))
    _init_arg_21156 = glam_release!(_init_arg_21156, glam_args)
    _init_arg_21157 = glam_release!(_init_arg_21157, glam_args)
    ___frontier_21080_alt_21155_nnz_count_21159 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
    __frontier_21080_in_dense_21158 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (__frontier_21080_alt_21155, __frontier_21080_in_dense_21158, _frontier_21080, _frontier_alt_21091, _frontier_in_dense_21094, _unvisited_alt_21107, _unvisited_in_dense_21110, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, ) = kernel_d42d436bd4614c97a8655d33776e2164(__frontier_21080_alt_21155, _frontier_21080, _frontier_alt_21091, _frontier_in_dense_21094, _unvisited_alt_21107, _unvisited_in_dense_21110, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, __frontier_21080_in_dense_21158)
    _G_stored_21167 = glam_dimension_size(G, 1)
    _G_stored_21182 = glam_dimension_size(G, 1)
    _G_stored_21197 = glam_dimension_size(G, 1)
    _G_stored_21212 = glam_dimension_size(G, 1)
    while nonempty[]
        nonempty = glam_release!(nonempty, glam_args)
        (__frontier_21080_alt_21155, _G_stored_21167, _G_stored_21182, _G_stored_21197, _G_stored_21212, _frontier_21080, _frontier_alt_21091, _frontier_in_dense_21094, _unvisited_alt_21107, _unvisited_in_dense_21110, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_5939a4910a424692a76900e9dcc863ec(d, __frontier_21080_alt_21155, _G_stored_21167, _G_stored_21182, _G_stored_21197, _G_stored_21212, _frontier_21080, _frontier_alt_21091, _frontier_in_dense_21094, _unvisited_alt_21107, _unvisited_in_dense_21110, G, H, W, bc_update, frontier, nS0, paths, unvisited, upd)
        __frontier_21080_in_dense_21158 = glam_release!(__frontier_21080_in_dense_21158, glam_args)
        if _frontier_in_dense_21094[]
            _frontier_in_dense_21094 = glam_release!(_frontier_in_dense_21094, glam_args)
            _init_arg_21087 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            __init_arg_21087_local_21614 = Finch.Scalar{0, Int64}(0)
            (__frontier_21080_alt_21155, _G_stored_21167, _G_stored_21182, _G_stored_21197, _G_stored_21212, _frontier_21080, _frontier_alt_21091, _unvisited_alt_21107, _unvisited_in_dense_21110, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_fe86fe18cbbc4b96aff6368b753c67c9(paths, _frontier_alt_21091, d, H, __frontier_21080_alt_21155, _G_stored_21167, _G_stored_21182, _G_stored_21197, _G_stored_21212, _frontier_21080, _unvisited_alt_21107, _unvisited_in_dense_21110, G, W, bc_update, frontier, nS0, unvisited, upd, _init_arg_21087, __init_arg_21087_local_21614, finch_size(paths, 0), finch_size(paths, 1))
            __init_arg_21087_local_21614 = glam_release!(__init_arg_21087_local_21614, glam_args)
            _init_arg_21087 = glam_release!(_init_arg_21087, glam_args)
            if _unvisited_in_dense_21110[]
                _unvisited_in_dense_21110 = glam_release!(_unvisited_in_dense_21110, glam_args)
                _unvisited_size_21113 = glam_size(unvisited, 0)
                _unvisited_size_21114 = glam_size(unvisited, 1)
                _unvisited_stored_21115 = glam_nnz(unvisited, _unvisited_nnz_count_21111, 0)
                _unvisited_stored_21116 = glam_nnz(unvisited, _unvisited_nnz_count_21111, 1)
                _unvisited_est_21117 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _unvisited_use_dense_21112 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_21080_alt_21155, _G_stored_21167, _G_stored_21182, _G_stored_21197, _G_stored_21212, _frontier_21080, _frontier_alt_21091, _unvisited_alt_21107, _unvisited_use_dense_21112, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_15ec9ebb8fa449a8bafdf03a52602a36(_unvisited_stored_21115, _unvisited_stored_21116, _unvisited_size_21113, _unvisited_size_21114, __frontier_21080_alt_21155, _G_stored_21167, _G_stored_21182, _G_stored_21197, _G_stored_21212, _frontier_21080, _frontier_alt_21091, _unvisited_alt_21107, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_est_21117, _unvisited_use_dense_21112)
                _unvisited_est_21117 = glam_release!(_unvisited_est_21117, glam_args)
                _unvisited_size_21113 = glam_release!(_unvisited_size_21113, glam_args)
                _unvisited_size_21114 = glam_release!(_unvisited_size_21114, glam_args)
                _unvisited_stored_21115 = glam_release!(_unvisited_stored_21115, glam_args)
                _unvisited_stored_21116 = glam_release!(_unvisited_stored_21116, glam_args)
                if _unvisited_use_dense_21112[]
                    _unvisited_nnz_delta_21827 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    __unvisited_nnz_delta_21827_local_21897 = Finch.Scalar{0, Int64}(0)
                    (__frontier_21080_alt_21155, _G_stored_21167, _G_stored_21182, _G_stored_21197, _G_stored_21212, _frontier_21080, _frontier_alt_21091, _unvisited_alt_21107, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_nnz_count_21111, ) = kernel_f3645ca63dc742b98372effb3d54ab76(unvisited, _frontier_alt_21091, __frontier_21080_alt_21155, _G_stored_21167, _G_stored_21182, _G_stored_21197, _G_stored_21212, _frontier_21080, _unvisited_alt_21107, G, H, W, bc_update, d, frontier, nS0, paths, upd, _unvisited_nnz_count_21111, _unvisited_nnz_delta_21827, __unvisited_nnz_delta_21827_local_21897, finch_size(unvisited, 0), finch_size(unvisited, 1))
                    __unvisited_nnz_delta_21827_local_21897 = glam_release!(__unvisited_nnz_delta_21827_local_21897, glam_args)
                    _unvisited_nnz_delta_21827 = glam_release!(_unvisited_nnz_delta_21827, glam_args)
                    _unvisited_use_dense_21112 = glam_release!(_unvisited_use_dense_21112, glam_args)
                    _unvisited_stored_21118 = glam_nnz(unvisited, _unvisited_nnz_count_21111, 0)
                    _unvisited_stored_21119 = glam_nnz(unvisited, _unvisited_nnz_count_21111, 1)
                    _unvisited_size_21120 = glam_size(unvisited, 0)
                    _unvisited_size_21121 = glam_size(unvisited, 1)
                    _unvisited_use_dense_21112 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _unvisited_to_sparse_21122 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__frontier_21080_alt_21155, _G_stored_21167, _G_stored_21182, _G_stored_21197, _G_stored_21212, _frontier_21080, _frontier_alt_21091, _unvisited_alt_21107, _unvisited_to_sparse_21122, _unvisited_use_dense_21112, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_a7fce48cb89e469a96c401d74fab7c9d(_unvisited_stored_21118, _unvisited_stored_21119, _unvisited_size_21120, _unvisited_size_21121, __frontier_21080_alt_21155, _G_stored_21167, _G_stored_21182, _G_stored_21197, _G_stored_21212, _frontier_21080, _frontier_alt_21091, _unvisited_alt_21107, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_use_dense_21112, _unvisited_to_sparse_21122)
                    _unvisited_size_21120 = glam_release!(_unvisited_size_21120, glam_args)
                    _unvisited_size_21121 = glam_release!(_unvisited_size_21121, glam_args)
                    _unvisited_stored_21118 = glam_release!(_unvisited_stored_21118, glam_args)
                    _unvisited_stored_21119 = glam_release!(_unvisited_stored_21119, glam_args)
                    if _unvisited_to_sparse_21122[]
                        _unvisited_to_sparse_21122 = glam_release!(_unvisited_to_sparse_21122, glam_args)
                        _unvisited_alt_21107 = glam_release!(_unvisited_alt_21107, glam_args)
                        _unvisited_alt_21107 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(unvisited, 0), finch_size(unvisited, 1), ))
                        (__frontier_21080_alt_21155, _G_stored_21167, _G_stored_21182, _G_stored_21197, _G_stored_21212, _frontier_21080, _frontier_alt_21091, _unvisited_alt_21107, _unvisited_use_dense_21112, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_b110b5a4f4df460c84f850f1ad234611(unvisited, __frontier_21080_alt_21155, _G_stored_21167, _G_stored_21182, _G_stored_21197, _G_stored_21212, _frontier_21080, _frontier_alt_21091, _unvisited_use_dense_21112, G, H, W, bc_update, d, frontier, nS0, paths, upd, _unvisited_alt_21107, finch_size(unvisited, 0), finch_size(unvisited, 1))
                    else
                        _unvisited_to_sparse_21122 = glam_release!(_unvisited_to_sparse_21122, glam_args)
                    end
                else
                    _unvisited_alt_21107 = glam_release!(_unvisited_alt_21107, glam_args)
                    _unvisited_alt_21107 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(unvisited, 0), finch_size(unvisited, 1), ))
                    (__frontier_21080_alt_21155, _G_stored_21167, _G_stored_21182, _G_stored_21197, _G_stored_21212, _frontier_21080, _frontier_alt_21091, _unvisited_alt_21107, _unvisited_use_dense_21112, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_f46fea357f2e4c1281e05fa7a34b7784(unvisited, _frontier_alt_21091, __frontier_21080_alt_21155, _G_stored_21167, _G_stored_21182, _G_stored_21197, _G_stored_21212, _frontier_21080, _unvisited_use_dense_21112, G, H, W, bc_update, d, frontier, nS0, paths, upd, _unvisited_alt_21107, finch_size(unvisited, 0), finch_size(unvisited, 1))
                end
            else
                _unvisited_in_dense_21110 = glam_release!(_unvisited_in_dense_21110, glam_args)
                _unvisited_size_21123 = glam_size(unvisited, 0)
                _unvisited_size_21124 = glam_size(unvisited, 1)
                __unvisited_alt_21107_stored_21125 = glam_dimension_size(_unvisited_alt_21107, 0)
                __unvisited_alt_21107_stored_21126 = glam_dimension_size(_unvisited_alt_21107, 1)
                _unvisited_est_21127 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _unvisited_use_dense_21112 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_21080_alt_21155, _G_stored_21167, _G_stored_21182, _G_stored_21197, _G_stored_21212, _frontier_21080, _frontier_alt_21091, _unvisited_alt_21107, _unvisited_use_dense_21112, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_15ec9ebb8fa449a8bafdf03a52602a36(__unvisited_alt_21107_stored_21125, __unvisited_alt_21107_stored_21126, _unvisited_size_21123, _unvisited_size_21124, __frontier_21080_alt_21155, _G_stored_21167, _G_stored_21182, _G_stored_21197, _G_stored_21212, _frontier_21080, _frontier_alt_21091, _unvisited_alt_21107, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_est_21127, _unvisited_use_dense_21112)
                __unvisited_alt_21107_stored_21125 = glam_release!(__unvisited_alt_21107_stored_21125, glam_args)
                __unvisited_alt_21107_stored_21126 = glam_release!(__unvisited_alt_21107_stored_21126, glam_args)
                _unvisited_est_21127 = glam_release!(_unvisited_est_21127, glam_args)
                _unvisited_size_21123 = glam_release!(_unvisited_size_21123, glam_args)
                _unvisited_size_21124 = glam_release!(_unvisited_size_21124, glam_args)
                if _unvisited_use_dense_21112[]
                    _unvisited_nnz_count_21111 = glam_release!(_unvisited_nnz_count_21111, glam_args)
                    unvisited = glam_release!(unvisited, glam_args)
                    unvisited = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_unvisited_alt_21107, 0), finch_size(_unvisited_alt_21107, 1), ))
                    _unvisited_nnz_count_21111 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    __unvisited_nnz_count_21111_local_22241 = Finch.Scalar{0, Int64}(0)
                    (__frontier_21080_alt_21155, _G_stored_21167, _G_stored_21182, _G_stored_21197, _G_stored_21212, _frontier_21080, _frontier_alt_21091, _unvisited_alt_21107, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_nnz_count_21111, ) = kernel_c62768d6781d4579bcfadf19c3895a34(_unvisited_alt_21107, _frontier_alt_21091, __frontier_21080_alt_21155, _G_stored_21167, _G_stored_21182, _G_stored_21197, _G_stored_21212, _frontier_21080, G, H, W, bc_update, d, frontier, nS0, paths, upd, unvisited, _unvisited_nnz_count_21111, __unvisited_nnz_count_21111_local_22241, finch_size(_unvisited_alt_21107, 0), finch_size(_unvisited_alt_21107, 1))
                    __unvisited_nnz_count_21111_local_22241 = glam_release!(__unvisited_nnz_count_21111_local_22241, glam_args)
                    _unvisited_use_dense_21112 = glam_release!(_unvisited_use_dense_21112, glam_args)
                    _unvisited_stored_21128 = glam_nnz(unvisited, _unvisited_nnz_count_21111, 0)
                    _unvisited_stored_21129 = glam_nnz(unvisited, _unvisited_nnz_count_21111, 1)
                    _unvisited_size_21130 = glam_size(unvisited, 0)
                    _unvisited_size_21131 = glam_size(unvisited, 1)
                    _unvisited_use_dense_21112 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _unvisited_to_sparse_21132 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__frontier_21080_alt_21155, _G_stored_21167, _G_stored_21182, _G_stored_21197, _G_stored_21212, _frontier_21080, _frontier_alt_21091, _unvisited_alt_21107, _unvisited_to_sparse_21132, _unvisited_use_dense_21112, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_a7fce48cb89e469a96c401d74fab7c9d(_unvisited_stored_21128, _unvisited_stored_21129, _unvisited_size_21130, _unvisited_size_21131, __frontier_21080_alt_21155, _G_stored_21167, _G_stored_21182, _G_stored_21197, _G_stored_21212, _frontier_21080, _frontier_alt_21091, _unvisited_alt_21107, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_use_dense_21112, _unvisited_to_sparse_21132)
                    _unvisited_size_21130 = glam_release!(_unvisited_size_21130, glam_args)
                    _unvisited_size_21131 = glam_release!(_unvisited_size_21131, glam_args)
                    _unvisited_stored_21128 = glam_release!(_unvisited_stored_21128, glam_args)
                    _unvisited_stored_21129 = glam_release!(_unvisited_stored_21129, glam_args)
                    if _unvisited_to_sparse_21132[]
                        _unvisited_to_sparse_21132 = glam_release!(_unvisited_to_sparse_21132, glam_args)
                        _unvisited_alt_21107 = glam_release!(_unvisited_alt_21107, glam_args)
                        _unvisited_alt_21107 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(unvisited, 0), finch_size(unvisited, 1), ))
                        (__frontier_21080_alt_21155, _G_stored_21167, _G_stored_21182, _G_stored_21197, _G_stored_21212, _frontier_21080, _frontier_alt_21091, _unvisited_alt_21107, _unvisited_use_dense_21112, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_b110b5a4f4df460c84f850f1ad234611(unvisited, __frontier_21080_alt_21155, _G_stored_21167, _G_stored_21182, _G_stored_21197, _G_stored_21212, _frontier_21080, _frontier_alt_21091, _unvisited_use_dense_21112, G, H, W, bc_update, d, frontier, nS0, paths, upd, _unvisited_alt_21107, finch_size(unvisited, 0), finch_size(unvisited, 1))
                    else
                        _unvisited_to_sparse_21132 = glam_release!(_unvisited_to_sparse_21132, glam_args)
                    end
                else
                    (__frontier_21080_alt_21155, _G_stored_21167, _G_stored_21182, _G_stored_21197, _G_stored_21212, _frontier_21080, _frontier_alt_21091, _unvisited_alt_21107, _unvisited_use_dense_21112, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_c6cbb40ac0d44e0cb96c3590c557c7cf(_unvisited_alt_21107, _frontier_alt_21091, __frontier_21080_alt_21155, _G_stored_21167, _G_stored_21182, _G_stored_21197, _G_stored_21212, _frontier_21080, _unvisited_use_dense_21112, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, finch_size(_unvisited_alt_21107, 0), finch_size(_unvisited_alt_21107, 1))
                end
            end
            _unvisited_in_dense_21110 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__frontier_21080_alt_21155, _G_stored_21167, _G_stored_21182, _G_stored_21197, _G_stored_21212, _frontier_21080, _frontier_alt_21091, _unvisited_alt_21107, _unvisited_in_dense_21110, _unvisited_use_dense_21112, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_b2ade3af16c445bfa0e86cb2307a6693(_unvisited_use_dense_21112, __frontier_21080_alt_21155, _G_stored_21167, _G_stored_21182, _G_stored_21197, _G_stored_21212, _frontier_21080, _frontier_alt_21091, _unvisited_alt_21107, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_in_dense_21110)
            if _unvisited_use_dense_21112[]
                _unvisited_use_dense_21112 = glam_release!(_unvisited_use_dense_21112, glam_args)
                ___frontier_21080_alt_21155_size_21161 = glam_size(__frontier_21080_alt_21155, 0)
                ___frontier_21080_alt_21155_size_21162 = glam_size(__frontier_21080_alt_21155, 1)
                __frontier_alt_21091_size_21163 = glam_size(_frontier_alt_21091, 0)
                _unvisited_stored_21164 = glam_nnz(unvisited, _unvisited_nnz_count_21111, 0)
                __frontier_alt_21091_size_21165 = glam_size(_frontier_alt_21091, 1)
                _G_size_21166 = glam_size(G, 0)
                _unvisited_stored_21168 = glam_nnz(unvisited, _unvisited_nnz_count_21111, 1)
                __frontier_21080_est_21169 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                __frontier_21080_use_dense_21160 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_21080_alt_21155, __frontier_21080_use_dense_21160, _G_stored_21167, _G_stored_21182, _G_stored_21197, _G_stored_21212, _frontier_21080, _frontier_alt_21091, _unvisited_alt_21107, _unvisited_in_dense_21110, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_ddaa7abd9fc046d0af20d0129c22a5ba(__frontier_alt_21091_size_21163, _unvisited_stored_21164, __frontier_alt_21091_size_21165, _G_size_21166, _G_stored_21167, _unvisited_stored_21168, ___frontier_21080_alt_21155_size_21161, ___frontier_21080_alt_21155_size_21162, __frontier_21080_alt_21155, _G_stored_21182, _G_stored_21197, _G_stored_21212, _frontier_21080, _frontier_alt_21091, _unvisited_alt_21107, _unvisited_in_dense_21110, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_21080_est_21169, __frontier_21080_use_dense_21160)
                ___frontier_21080_alt_21155_size_21161 = glam_release!(___frontier_21080_alt_21155_size_21161, glam_args)
                ___frontier_21080_alt_21155_size_21162 = glam_release!(___frontier_21080_alt_21155_size_21162, glam_args)
                __frontier_21080_est_21169 = glam_release!(__frontier_21080_est_21169, glam_args)
                __frontier_alt_21091_size_21163 = glam_release!(__frontier_alt_21091_size_21163, glam_args)
                __frontier_alt_21091_size_21165 = glam_release!(__frontier_alt_21091_size_21165, glam_args)
                _G_size_21166 = glam_release!(_G_size_21166, glam_args)
                _unvisited_stored_21164 = glam_release!(_unvisited_stored_21164, glam_args)
                _unvisited_stored_21168 = glam_release!(_unvisited_stored_21168, glam_args)
                if __frontier_21080_use_dense_21160[]
                    ___frontier_21080_alt_21155_nnz_count_21159 = glam_release!(___frontier_21080_alt_21155_nnz_count_21159, glam_args)
                    __frontier_21080_alt_21155 = glam_release!(__frontier_21080_alt_21155, glam_args)
                    __frontier_21080_alt_21155 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_frontier_alt_21091, 0), finch_size(G, 1), ))
                    ___frontier_21080_alt_21155_nnz_count_21159 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    ____frontier_21080_alt_21155_nnz_count_21159_local_22598 = Finch.Scalar{0, Int64}(0)
                    (__frontier_21080_alt_21155, _G_stored_21167, _G_stored_21182, _G_stored_21197, _G_stored_21212, _frontier_21080, _frontier_alt_21091, _unvisited_alt_21107, _unvisited_in_dense_21110, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ___frontier_21080_alt_21155_nnz_count_21159, ) = kernel_b7ec0621f4ab4b6d8d5776e46f77d55c(_frontier_alt_21091, G, unvisited, _G_stored_21167, _G_stored_21182, _G_stored_21197, _G_stored_21212, _frontier_21080, _unvisited_alt_21107, _unvisited_in_dense_21110, H, W, bc_update, d, frontier, nS0, paths, upd, __frontier_21080_alt_21155, ___frontier_21080_alt_21155_nnz_count_21159, ____frontier_21080_alt_21155_nnz_count_21159_local_22598, finch_size(_frontier_alt_21091, 0), finch_size(_frontier_alt_21091, 1), finch_size(G, 1))
                    ____frontier_21080_alt_21155_nnz_count_21159_local_22598 = glam_release!(____frontier_21080_alt_21155_nnz_count_21159_local_22598, glam_args)
                    __frontier_21080_use_dense_21160 = glam_release!(__frontier_21080_use_dense_21160, glam_args)
                    ___frontier_21080_alt_21155_stored_21170 = glam_nnz(__frontier_21080_alt_21155, ___frontier_21080_alt_21155_nnz_count_21159, 0)
                    ___frontier_21080_alt_21155_stored_21171 = glam_nnz(__frontier_21080_alt_21155, ___frontier_21080_alt_21155_nnz_count_21159, 1)
                    ___frontier_21080_alt_21155_size_21172 = glam_size(__frontier_21080_alt_21155, 0)
                    ___frontier_21080_alt_21155_size_21173 = glam_size(__frontier_21080_alt_21155, 1)
                    __frontier_21080_use_dense_21160 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __frontier_21080_to_sparse_21174 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__frontier_21080_alt_21155, __frontier_21080_to_sparse_21174, __frontier_21080_use_dense_21160, _G_stored_21167, _G_stored_21182, _G_stored_21197, _G_stored_21212, _frontier_21080, _frontier_alt_21091, _unvisited_alt_21107, _unvisited_in_dense_21110, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_206f8e555cc24f5896315a06cecef6f0(___frontier_21080_alt_21155_stored_21170, ___frontier_21080_alt_21155_stored_21171, ___frontier_21080_alt_21155_size_21172, ___frontier_21080_alt_21155_size_21173, __frontier_21080_alt_21155, _G_stored_21167, _G_stored_21182, _G_stored_21197, _G_stored_21212, _frontier_21080, _frontier_alt_21091, _unvisited_alt_21107, _unvisited_in_dense_21110, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_21080_use_dense_21160, __frontier_21080_to_sparse_21174)
                    ___frontier_21080_alt_21155_size_21172 = glam_release!(___frontier_21080_alt_21155_size_21172, glam_args)
                    ___frontier_21080_alt_21155_size_21173 = glam_release!(___frontier_21080_alt_21155_size_21173, glam_args)
                    ___frontier_21080_alt_21155_stored_21170 = glam_release!(___frontier_21080_alt_21155_stored_21170, glam_args)
                    ___frontier_21080_alt_21155_stored_21171 = glam_release!(___frontier_21080_alt_21155_stored_21171, glam_args)
                    if __frontier_21080_to_sparse_21174[]
                        __frontier_21080_to_sparse_21174 = glam_release!(__frontier_21080_to_sparse_21174, glam_args)
                        _frontier_21080 = glam_release!(_frontier_21080, glam_args)
                        _frontier_21080 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_21080_alt_21155, 0), finch_size(__frontier_21080_alt_21155, 1), ))
                        (__frontier_21080_alt_21155, __frontier_21080_use_dense_21160, _G_stored_21167, _G_stored_21182, _G_stored_21197, _G_stored_21212, _frontier_21080, _frontier_alt_21091, _unvisited_alt_21107, _unvisited_in_dense_21110, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_228f7e4e6ce9402eb7108131b8595892(__frontier_21080_alt_21155, __frontier_21080_use_dense_21160, _G_stored_21167, _G_stored_21182, _G_stored_21197, _G_stored_21212, _frontier_alt_21091, _unvisited_alt_21107, _unvisited_in_dense_21110, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_21080, finch_size(__frontier_21080_alt_21155, 0), finch_size(__frontier_21080_alt_21155, 1))
                    else
                        __frontier_21080_to_sparse_21174 = glam_release!(__frontier_21080_to_sparse_21174, glam_args)
                    end
                else
                    _frontier_21080 = glam_release!(_frontier_21080, glam_args)
                    _frontier_21080 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_frontier_alt_21091, 0), finch_size(G, 1), ))
                    (__frontier_21080_alt_21155, __frontier_21080_use_dense_21160, _G_stored_21167, _G_stored_21182, _G_stored_21197, _G_stored_21212, _frontier_21080, _frontier_alt_21091, _unvisited_alt_21107, _unvisited_in_dense_21110, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_6948d027edc54ef6802ed5357c8471e4(_frontier_alt_21091, G, unvisited, __frontier_21080_alt_21155, __frontier_21080_use_dense_21160, _G_stored_21167, _G_stored_21182, _G_stored_21197, _G_stored_21212, _unvisited_alt_21107, _unvisited_in_dense_21110, H, W, bc_update, d, frontier, nS0, paths, upd, _frontier_21080, finch_size(_frontier_alt_21091, 0), finch_size(_frontier_alt_21091, 1), finch_size(G, 1))
                end
                __frontier_21080_in_dense_21158 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_21080_alt_21155, __frontier_21080_in_dense_21158, _G_stored_21167, _G_stored_21182, _G_stored_21197, _G_stored_21212, _frontier_21080, _frontier_alt_21091, _unvisited_alt_21107, _unvisited_in_dense_21110, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_19713dd3b6774fbdbb23068d7b9de432(__frontier_21080_use_dense_21160, __frontier_21080_alt_21155, _G_stored_21167, _G_stored_21182, _G_stored_21197, _G_stored_21212, _frontier_21080, _frontier_alt_21091, _unvisited_alt_21107, _unvisited_in_dense_21110, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_21080_in_dense_21158)
                __frontier_21080_use_dense_21160 = glam_release!(__frontier_21080_use_dense_21160, glam_args)
            else
                _unvisited_use_dense_21112 = glam_release!(_unvisited_use_dense_21112, glam_args)
                ___frontier_21080_alt_21155_size_21176 = glam_size(__frontier_21080_alt_21155, 0)
                ___frontier_21080_alt_21155_size_21177 = glam_size(__frontier_21080_alt_21155, 1)
                __frontier_alt_21091_size_21178 = glam_size(_frontier_alt_21091, 0)
                __unvisited_alt_21107_size_21179 = glam_size(_unvisited_alt_21107, 0)
                __frontier_alt_21091_size_21180 = glam_size(_frontier_alt_21091, 1)
                _G_size_21181 = glam_size(G, 0)
                __unvisited_alt_21107_stored_21183 = glam_dimension_size(_unvisited_alt_21107, 1)
                __frontier_21080_est_21184 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                __frontier_21080_use_dense_21175 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_21080_alt_21155, __frontier_21080_use_dense_21175, _G_stored_21167, _G_stored_21182, _G_stored_21197, _G_stored_21212, _frontier_21080, _frontier_alt_21091, _unvisited_alt_21107, _unvisited_in_dense_21110, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_390010f4a7274c1c8ea97e26f2989c51(__frontier_alt_21091_size_21178, __unvisited_alt_21107_size_21179, __frontier_alt_21091_size_21180, _G_size_21181, _G_stored_21182, __unvisited_alt_21107_stored_21183, ___frontier_21080_alt_21155_size_21176, ___frontier_21080_alt_21155_size_21177, __frontier_21080_alt_21155, _G_stored_21167, _G_stored_21197, _G_stored_21212, _frontier_21080, _frontier_alt_21091, _unvisited_alt_21107, _unvisited_in_dense_21110, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_21080_est_21184, __frontier_21080_use_dense_21175)
                ___frontier_21080_alt_21155_size_21176 = glam_release!(___frontier_21080_alt_21155_size_21176, glam_args)
                ___frontier_21080_alt_21155_size_21177 = glam_release!(___frontier_21080_alt_21155_size_21177, glam_args)
                __frontier_21080_est_21184 = glam_release!(__frontier_21080_est_21184, glam_args)
                __frontier_alt_21091_size_21178 = glam_release!(__frontier_alt_21091_size_21178, glam_args)
                __frontier_alt_21091_size_21180 = glam_release!(__frontier_alt_21091_size_21180, glam_args)
                __unvisited_alt_21107_size_21179 = glam_release!(__unvisited_alt_21107_size_21179, glam_args)
                __unvisited_alt_21107_stored_21183 = glam_release!(__unvisited_alt_21107_stored_21183, glam_args)
                _G_size_21181 = glam_release!(_G_size_21181, glam_args)
                if __frontier_21080_use_dense_21175[]
                    ___frontier_21080_alt_21155_nnz_count_21159 = glam_release!(___frontier_21080_alt_21155_nnz_count_21159, glam_args)
                    __frontier_21080_alt_21155 = glam_release!(__frontier_21080_alt_21155, glam_args)
                    __frontier_21080_alt_21155 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_frontier_alt_21091, 0), finch_size(G, 1), ))
                    ___frontier_21080_alt_21155_nnz_count_21159 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    ____frontier_21080_alt_21155_nnz_count_21159_local_23029 = Finch.Scalar{0, Int64}(0)
                    (__frontier_21080_alt_21155, _G_stored_21167, _G_stored_21182, _G_stored_21197, _G_stored_21212, _frontier_21080, _frontier_alt_21091, _unvisited_alt_21107, _unvisited_in_dense_21110, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ___frontier_21080_alt_21155_nnz_count_21159, ) = kernel_bf5773c0c89b4decb7f4248a3d9674f7(_frontier_alt_21091, G, _unvisited_alt_21107, _G_stored_21167, _G_stored_21182, _G_stored_21197, _G_stored_21212, _frontier_21080, _unvisited_in_dense_21110, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_21080_alt_21155, ___frontier_21080_alt_21155_nnz_count_21159, ____frontier_21080_alt_21155_nnz_count_21159_local_23029, finch_size(_frontier_alt_21091, 0), finch_size(_frontier_alt_21091, 1), finch_size(G, 1))
                    ____frontier_21080_alt_21155_nnz_count_21159_local_23029 = glam_release!(____frontier_21080_alt_21155_nnz_count_21159_local_23029, glam_args)
                    __frontier_21080_use_dense_21175 = glam_release!(__frontier_21080_use_dense_21175, glam_args)
                    ___frontier_21080_alt_21155_stored_21185 = glam_nnz(__frontier_21080_alt_21155, ___frontier_21080_alt_21155_nnz_count_21159, 0)
                    ___frontier_21080_alt_21155_stored_21186 = glam_nnz(__frontier_21080_alt_21155, ___frontier_21080_alt_21155_nnz_count_21159, 1)
                    ___frontier_21080_alt_21155_size_21187 = glam_size(__frontier_21080_alt_21155, 0)
                    ___frontier_21080_alt_21155_size_21188 = glam_size(__frontier_21080_alt_21155, 1)
                    __frontier_21080_use_dense_21175 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __frontier_21080_to_sparse_21189 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__frontier_21080_alt_21155, __frontier_21080_to_sparse_21189, __frontier_21080_use_dense_21175, _G_stored_21167, _G_stored_21182, _G_stored_21197, _G_stored_21212, _frontier_21080, _frontier_alt_21091, _unvisited_alt_21107, _unvisited_in_dense_21110, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_206f8e555cc24f5896315a06cecef6f0(___frontier_21080_alt_21155_stored_21185, ___frontier_21080_alt_21155_stored_21186, ___frontier_21080_alt_21155_size_21187, ___frontier_21080_alt_21155_size_21188, __frontier_21080_alt_21155, _G_stored_21167, _G_stored_21182, _G_stored_21197, _G_stored_21212, _frontier_21080, _frontier_alt_21091, _unvisited_alt_21107, _unvisited_in_dense_21110, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_21080_use_dense_21175, __frontier_21080_to_sparse_21189)
                    ___frontier_21080_alt_21155_size_21187 = glam_release!(___frontier_21080_alt_21155_size_21187, glam_args)
                    ___frontier_21080_alt_21155_size_21188 = glam_release!(___frontier_21080_alt_21155_size_21188, glam_args)
                    ___frontier_21080_alt_21155_stored_21185 = glam_release!(___frontier_21080_alt_21155_stored_21185, glam_args)
                    ___frontier_21080_alt_21155_stored_21186 = glam_release!(___frontier_21080_alt_21155_stored_21186, glam_args)
                    if __frontier_21080_to_sparse_21189[]
                        __frontier_21080_to_sparse_21189 = glam_release!(__frontier_21080_to_sparse_21189, glam_args)
                        _frontier_21080 = glam_release!(_frontier_21080, glam_args)
                        _frontier_21080 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_21080_alt_21155, 0), finch_size(__frontier_21080_alt_21155, 1), ))
                        (__frontier_21080_alt_21155, __frontier_21080_use_dense_21175, _G_stored_21167, _G_stored_21182, _G_stored_21197, _G_stored_21212, _frontier_21080, _frontier_alt_21091, _unvisited_alt_21107, _unvisited_in_dense_21110, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_228f7e4e6ce9402eb7108131b8595892(__frontier_21080_alt_21155, __frontier_21080_use_dense_21175, _G_stored_21167, _G_stored_21182, _G_stored_21197, _G_stored_21212, _frontier_alt_21091, _unvisited_alt_21107, _unvisited_in_dense_21110, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_21080, finch_size(__frontier_21080_alt_21155, 0), finch_size(__frontier_21080_alt_21155, 1))
                    else
                        __frontier_21080_to_sparse_21189 = glam_release!(__frontier_21080_to_sparse_21189, glam_args)
                    end
                else
                    _frontier_21080 = glam_release!(_frontier_21080, glam_args)
                    _frontier_21080 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_frontier_alt_21091, 0), finch_size(G, 1), ))
                    (__frontier_21080_alt_21155, __frontier_21080_use_dense_21175, _G_stored_21167, _G_stored_21182, _G_stored_21197, _G_stored_21212, _frontier_21080, _frontier_alt_21091, _unvisited_alt_21107, _unvisited_in_dense_21110, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_48708c8652ec47a8a9b58cd56557f8a2(_frontier_alt_21091, G, _unvisited_alt_21107, __frontier_21080_alt_21155, __frontier_21080_use_dense_21175, _G_stored_21167, _G_stored_21182, _G_stored_21197, _G_stored_21212, _unvisited_in_dense_21110, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_21080, finch_size(_frontier_alt_21091, 0), finch_size(_frontier_alt_21091, 1), finch_size(G, 1))
                end
                __frontier_21080_in_dense_21158 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_21080_alt_21155, __frontier_21080_in_dense_21158, _G_stored_21167, _G_stored_21182, _G_stored_21197, _G_stored_21212, _frontier_21080, _frontier_alt_21091, _unvisited_alt_21107, _unvisited_in_dense_21110, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_19713dd3b6774fbdbb23068d7b9de432(__frontier_21080_use_dense_21175, __frontier_21080_alt_21155, _G_stored_21167, _G_stored_21182, _G_stored_21197, _G_stored_21212, _frontier_21080, _frontier_alt_21091, _unvisited_alt_21107, _unvisited_in_dense_21110, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_21080_in_dense_21158)
                __frontier_21080_use_dense_21175 = glam_release!(__frontier_21080_use_dense_21175, glam_args)
            end
        else
            _frontier_in_dense_21094 = glam_release!(_frontier_in_dense_21094, glam_args)
            _init_arg_21087 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            __init_arg_21087_local_21686 = Finch.Scalar{0, Int64}(0)
            (__frontier_21080_alt_21155, _G_stored_21167, _G_stored_21182, _G_stored_21197, _G_stored_21212, _frontier_21080, _frontier_alt_21091, _unvisited_alt_21107, _unvisited_in_dense_21110, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_962a6dd404a94d9595ccaa70e0b693a2(paths, frontier, d, H, __frontier_21080_alt_21155, _G_stored_21167, _G_stored_21182, _G_stored_21197, _G_stored_21212, _frontier_21080, _frontier_alt_21091, _unvisited_alt_21107, _unvisited_in_dense_21110, G, W, bc_update, nS0, unvisited, upd, _init_arg_21087, __init_arg_21087_local_21686, finch_size(paths, 0), finch_size(paths, 1))
            __init_arg_21087_local_21686 = glam_release!(__init_arg_21087_local_21686, glam_args)
            _init_arg_21087 = glam_release!(_init_arg_21087, glam_args)
            if _unvisited_in_dense_21110[]
                _unvisited_in_dense_21110 = glam_release!(_unvisited_in_dense_21110, glam_args)
                _unvisited_size_21134 = glam_size(unvisited, 0)
                _unvisited_size_21135 = glam_size(unvisited, 1)
                _unvisited_stored_21136 = glam_nnz(unvisited, _unvisited_nnz_count_21111, 0)
                _unvisited_stored_21137 = glam_nnz(unvisited, _unvisited_nnz_count_21111, 1)
                _unvisited_est_21138 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _unvisited_use_dense_21133 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_21080_alt_21155, _G_stored_21167, _G_stored_21182, _G_stored_21197, _G_stored_21212, _frontier_21080, _frontier_alt_21091, _unvisited_alt_21107, _unvisited_use_dense_21133, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_15ec9ebb8fa449a8bafdf03a52602a36(_unvisited_stored_21136, _unvisited_stored_21137, _unvisited_size_21134, _unvisited_size_21135, __frontier_21080_alt_21155, _G_stored_21167, _G_stored_21182, _G_stored_21197, _G_stored_21212, _frontier_21080, _frontier_alt_21091, _unvisited_alt_21107, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_est_21138, _unvisited_use_dense_21133)
                _unvisited_est_21138 = glam_release!(_unvisited_est_21138, glam_args)
                _unvisited_size_21134 = glam_release!(_unvisited_size_21134, glam_args)
                _unvisited_size_21135 = glam_release!(_unvisited_size_21135, glam_args)
                _unvisited_stored_21136 = glam_release!(_unvisited_stored_21136, glam_args)
                _unvisited_stored_21137 = glam_release!(_unvisited_stored_21137, glam_args)
                if _unvisited_use_dense_21133[]
                    _unvisited_nnz_delta_23447 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    __unvisited_nnz_delta_23447_local_23517 = Finch.Scalar{0, Int64}(0)
                    (__frontier_21080_alt_21155, _G_stored_21167, _G_stored_21182, _G_stored_21197, _G_stored_21212, _frontier_21080, _frontier_alt_21091, _unvisited_alt_21107, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_nnz_count_21111, ) = kernel_c557084362e344469019e2834be64550(unvisited, frontier, __frontier_21080_alt_21155, _G_stored_21167, _G_stored_21182, _G_stored_21197, _G_stored_21212, _frontier_21080, _frontier_alt_21091, _unvisited_alt_21107, G, H, W, bc_update, d, nS0, paths, upd, _unvisited_nnz_count_21111, _unvisited_nnz_delta_23447, __unvisited_nnz_delta_23447_local_23517, finch_size(unvisited, 0), finch_size(unvisited, 1))
                    __unvisited_nnz_delta_23447_local_23517 = glam_release!(__unvisited_nnz_delta_23447_local_23517, glam_args)
                    _unvisited_nnz_delta_23447 = glam_release!(_unvisited_nnz_delta_23447, glam_args)
                    _unvisited_use_dense_21133 = glam_release!(_unvisited_use_dense_21133, glam_args)
                    _unvisited_stored_21139 = glam_nnz(unvisited, _unvisited_nnz_count_21111, 0)
                    _unvisited_stored_21140 = glam_nnz(unvisited, _unvisited_nnz_count_21111, 1)
                    _unvisited_size_21141 = glam_size(unvisited, 0)
                    _unvisited_size_21142 = glam_size(unvisited, 1)
                    _unvisited_use_dense_21133 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _unvisited_to_sparse_21143 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__frontier_21080_alt_21155, _G_stored_21167, _G_stored_21182, _G_stored_21197, _G_stored_21212, _frontier_21080, _frontier_alt_21091, _unvisited_alt_21107, _unvisited_to_sparse_21143, _unvisited_use_dense_21133, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_a7fce48cb89e469a96c401d74fab7c9d(_unvisited_stored_21139, _unvisited_stored_21140, _unvisited_size_21141, _unvisited_size_21142, __frontier_21080_alt_21155, _G_stored_21167, _G_stored_21182, _G_stored_21197, _G_stored_21212, _frontier_21080, _frontier_alt_21091, _unvisited_alt_21107, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_use_dense_21133, _unvisited_to_sparse_21143)
                    _unvisited_size_21141 = glam_release!(_unvisited_size_21141, glam_args)
                    _unvisited_size_21142 = glam_release!(_unvisited_size_21142, glam_args)
                    _unvisited_stored_21139 = glam_release!(_unvisited_stored_21139, glam_args)
                    _unvisited_stored_21140 = glam_release!(_unvisited_stored_21140, glam_args)
                    if _unvisited_to_sparse_21143[]
                        _unvisited_to_sparse_21143 = glam_release!(_unvisited_to_sparse_21143, glam_args)
                        _unvisited_alt_21107 = glam_release!(_unvisited_alt_21107, glam_args)
                        _unvisited_alt_21107 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(unvisited, 0), finch_size(unvisited, 1), ))
                        (__frontier_21080_alt_21155, _G_stored_21167, _G_stored_21182, _G_stored_21197, _G_stored_21212, _frontier_21080, _frontier_alt_21091, _unvisited_alt_21107, _unvisited_use_dense_21133, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_b110b5a4f4df460c84f850f1ad234611(unvisited, __frontier_21080_alt_21155, _G_stored_21167, _G_stored_21182, _G_stored_21197, _G_stored_21212, _frontier_21080, _frontier_alt_21091, _unvisited_use_dense_21133, G, H, W, bc_update, d, frontier, nS0, paths, upd, _unvisited_alt_21107, finch_size(unvisited, 0), finch_size(unvisited, 1))
                    else
                        _unvisited_to_sparse_21143 = glam_release!(_unvisited_to_sparse_21143, glam_args)
                    end
                else
                    _unvisited_alt_21107 = glam_release!(_unvisited_alt_21107, glam_args)
                    _unvisited_alt_21107 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(unvisited, 0), finch_size(unvisited, 1), ))
                    (__frontier_21080_alt_21155, _G_stored_21167, _G_stored_21182, _G_stored_21197, _G_stored_21212, _frontier_21080, _frontier_alt_21091, _unvisited_alt_21107, _unvisited_use_dense_21133, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_3b981b45de0145cca661cdcf7b062dd1(unvisited, frontier, __frontier_21080_alt_21155, _G_stored_21167, _G_stored_21182, _G_stored_21197, _G_stored_21212, _frontier_21080, _frontier_alt_21091, _unvisited_use_dense_21133, G, H, W, bc_update, d, nS0, paths, upd, _unvisited_alt_21107, finch_size(unvisited, 0), finch_size(unvisited, 1))
                end
            else
                _unvisited_in_dense_21110 = glam_release!(_unvisited_in_dense_21110, glam_args)
                _unvisited_size_21144 = glam_size(unvisited, 0)
                _unvisited_size_21145 = glam_size(unvisited, 1)
                __unvisited_alt_21107_stored_21146 = glam_dimension_size(_unvisited_alt_21107, 0)
                __unvisited_alt_21107_stored_21147 = glam_dimension_size(_unvisited_alt_21107, 1)
                _unvisited_est_21148 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _unvisited_use_dense_21133 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_21080_alt_21155, _G_stored_21167, _G_stored_21182, _G_stored_21197, _G_stored_21212, _frontier_21080, _frontier_alt_21091, _unvisited_alt_21107, _unvisited_use_dense_21133, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_15ec9ebb8fa449a8bafdf03a52602a36(__unvisited_alt_21107_stored_21146, __unvisited_alt_21107_stored_21147, _unvisited_size_21144, _unvisited_size_21145, __frontier_21080_alt_21155, _G_stored_21167, _G_stored_21182, _G_stored_21197, _G_stored_21212, _frontier_21080, _frontier_alt_21091, _unvisited_alt_21107, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_est_21148, _unvisited_use_dense_21133)
                __unvisited_alt_21107_stored_21146 = glam_release!(__unvisited_alt_21107_stored_21146, glam_args)
                __unvisited_alt_21107_stored_21147 = glam_release!(__unvisited_alt_21107_stored_21147, glam_args)
                _unvisited_est_21148 = glam_release!(_unvisited_est_21148, glam_args)
                _unvisited_size_21144 = glam_release!(_unvisited_size_21144, glam_args)
                _unvisited_size_21145 = glam_release!(_unvisited_size_21145, glam_args)
                if _unvisited_use_dense_21133[]
                    _unvisited_nnz_count_21111 = glam_release!(_unvisited_nnz_count_21111, glam_args)
                    unvisited = glam_release!(unvisited, glam_args)
                    unvisited = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_unvisited_alt_21107, 0), finch_size(_unvisited_alt_21107, 1), ))
                    _unvisited_nnz_count_21111 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    __unvisited_nnz_count_21111_local_23861 = Finch.Scalar{0, Int64}(0)
                    (__frontier_21080_alt_21155, _G_stored_21167, _G_stored_21182, _G_stored_21197, _G_stored_21212, _frontier_21080, _frontier_alt_21091, _unvisited_alt_21107, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_nnz_count_21111, ) = kernel_9771937d7eab4dc396064b06298a0a32(_unvisited_alt_21107, frontier, __frontier_21080_alt_21155, _G_stored_21167, _G_stored_21182, _G_stored_21197, _G_stored_21212, _frontier_21080, _frontier_alt_21091, G, H, W, bc_update, d, nS0, paths, upd, unvisited, _unvisited_nnz_count_21111, __unvisited_nnz_count_21111_local_23861, finch_size(_unvisited_alt_21107, 0), finch_size(_unvisited_alt_21107, 1))
                    __unvisited_nnz_count_21111_local_23861 = glam_release!(__unvisited_nnz_count_21111_local_23861, glam_args)
                    _unvisited_use_dense_21133 = glam_release!(_unvisited_use_dense_21133, glam_args)
                    _unvisited_stored_21149 = glam_nnz(unvisited, _unvisited_nnz_count_21111, 0)
                    _unvisited_stored_21150 = glam_nnz(unvisited, _unvisited_nnz_count_21111, 1)
                    _unvisited_size_21151 = glam_size(unvisited, 0)
                    _unvisited_size_21152 = glam_size(unvisited, 1)
                    _unvisited_use_dense_21133 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _unvisited_to_sparse_21153 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__frontier_21080_alt_21155, _G_stored_21167, _G_stored_21182, _G_stored_21197, _G_stored_21212, _frontier_21080, _frontier_alt_21091, _unvisited_alt_21107, _unvisited_to_sparse_21153, _unvisited_use_dense_21133, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_a7fce48cb89e469a96c401d74fab7c9d(_unvisited_stored_21149, _unvisited_stored_21150, _unvisited_size_21151, _unvisited_size_21152, __frontier_21080_alt_21155, _G_stored_21167, _G_stored_21182, _G_stored_21197, _G_stored_21212, _frontier_21080, _frontier_alt_21091, _unvisited_alt_21107, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_use_dense_21133, _unvisited_to_sparse_21153)
                    _unvisited_size_21151 = glam_release!(_unvisited_size_21151, glam_args)
                    _unvisited_size_21152 = glam_release!(_unvisited_size_21152, glam_args)
                    _unvisited_stored_21149 = glam_release!(_unvisited_stored_21149, glam_args)
                    _unvisited_stored_21150 = glam_release!(_unvisited_stored_21150, glam_args)
                    if _unvisited_to_sparse_21153[]
                        _unvisited_to_sparse_21153 = glam_release!(_unvisited_to_sparse_21153, glam_args)
                        _unvisited_alt_21107 = glam_release!(_unvisited_alt_21107, glam_args)
                        _unvisited_alt_21107 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(unvisited, 0), finch_size(unvisited, 1), ))
                        (__frontier_21080_alt_21155, _G_stored_21167, _G_stored_21182, _G_stored_21197, _G_stored_21212, _frontier_21080, _frontier_alt_21091, _unvisited_alt_21107, _unvisited_use_dense_21133, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_b110b5a4f4df460c84f850f1ad234611(unvisited, __frontier_21080_alt_21155, _G_stored_21167, _G_stored_21182, _G_stored_21197, _G_stored_21212, _frontier_21080, _frontier_alt_21091, _unvisited_use_dense_21133, G, H, W, bc_update, d, frontier, nS0, paths, upd, _unvisited_alt_21107, finch_size(unvisited, 0), finch_size(unvisited, 1))
                    else
                        _unvisited_to_sparse_21153 = glam_release!(_unvisited_to_sparse_21153, glam_args)
                    end
                else
                    (__frontier_21080_alt_21155, _G_stored_21167, _G_stored_21182, _G_stored_21197, _G_stored_21212, _frontier_21080, _frontier_alt_21091, _unvisited_alt_21107, _unvisited_use_dense_21133, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_e7d8fb7b1cfe4f1f91a890063724746f(_unvisited_alt_21107, frontier, __frontier_21080_alt_21155, _G_stored_21167, _G_stored_21182, _G_stored_21197, _G_stored_21212, _frontier_21080, _frontier_alt_21091, _unvisited_use_dense_21133, G, H, W, bc_update, d, nS0, paths, unvisited, upd, finch_size(_unvisited_alt_21107, 0), finch_size(_unvisited_alt_21107, 1))
                end
            end
            _unvisited_in_dense_21110 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__frontier_21080_alt_21155, _G_stored_21167, _G_stored_21182, _G_stored_21197, _G_stored_21212, _frontier_21080, _frontier_alt_21091, _unvisited_alt_21107, _unvisited_in_dense_21110, _unvisited_use_dense_21133, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_b2ade3af16c445bfa0e86cb2307a6693(_unvisited_use_dense_21133, __frontier_21080_alt_21155, _G_stored_21167, _G_stored_21182, _G_stored_21197, _G_stored_21212, _frontier_21080, _frontier_alt_21091, _unvisited_alt_21107, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_in_dense_21110)
            if _unvisited_use_dense_21133[]
                _unvisited_use_dense_21133 = glam_release!(_unvisited_use_dense_21133, glam_args)
                ___frontier_21080_alt_21155_size_21191 = glam_size(__frontier_21080_alt_21155, 0)
                ___frontier_21080_alt_21155_size_21192 = glam_size(__frontier_21080_alt_21155, 1)
                _frontier_stored_21193 = glam_dimension_size(frontier, 0)
                _unvisited_stored_21194 = glam_nnz(unvisited, _unvisited_nnz_count_21111, 0)
                _frontier_stored_21195 = glam_dimension_size(frontier, 1)
                _G_size_21196 = glam_size(G, 0)
                _unvisited_stored_21198 = glam_nnz(unvisited, _unvisited_nnz_count_21111, 1)
                __frontier_21080_est_21199 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                __frontier_21080_use_dense_21190 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_21080_alt_21155, __frontier_21080_use_dense_21190, _G_stored_21167, _G_stored_21182, _G_stored_21197, _G_stored_21212, _frontier_21080, _frontier_alt_21091, _unvisited_alt_21107, _unvisited_in_dense_21110, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_8b4d908400114befb147c1699c6c74af(_frontier_stored_21193, _unvisited_stored_21194, _frontier_stored_21195, _G_size_21196, _G_stored_21197, _unvisited_stored_21198, ___frontier_21080_alt_21155_size_21191, ___frontier_21080_alt_21155_size_21192, __frontier_21080_alt_21155, _G_stored_21167, _G_stored_21182, _G_stored_21212, _frontier_21080, _frontier_alt_21091, _unvisited_alt_21107, _unvisited_in_dense_21110, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_21080_est_21199, __frontier_21080_use_dense_21190)
                ___frontier_21080_alt_21155_size_21191 = glam_release!(___frontier_21080_alt_21155_size_21191, glam_args)
                ___frontier_21080_alt_21155_size_21192 = glam_release!(___frontier_21080_alt_21155_size_21192, glam_args)
                __frontier_21080_est_21199 = glam_release!(__frontier_21080_est_21199, glam_args)
                _G_size_21196 = glam_release!(_G_size_21196, glam_args)
                _frontier_stored_21193 = glam_release!(_frontier_stored_21193, glam_args)
                _frontier_stored_21195 = glam_release!(_frontier_stored_21195, glam_args)
                _unvisited_stored_21194 = glam_release!(_unvisited_stored_21194, glam_args)
                _unvisited_stored_21198 = glam_release!(_unvisited_stored_21198, glam_args)
                if __frontier_21080_use_dense_21190[]
                    ___frontier_21080_alt_21155_nnz_count_21159 = glam_release!(___frontier_21080_alt_21155_nnz_count_21159, glam_args)
                    __frontier_21080_alt_21155 = glam_release!(__frontier_21080_alt_21155, glam_args)
                    __frontier_21080_alt_21155 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(frontier, 0), finch_size(G, 1), ))
                    ___frontier_21080_alt_21155_nnz_count_21159 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    ____frontier_21080_alt_21155_nnz_count_21159_local_24218 = Finch.Scalar{0, Int64}(0)
                    (__frontier_21080_alt_21155, _G_stored_21167, _G_stored_21182, _G_stored_21197, _G_stored_21212, _frontier_21080, _frontier_alt_21091, _unvisited_alt_21107, _unvisited_in_dense_21110, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ___frontier_21080_alt_21155_nnz_count_21159, ) = kernel_4438ad011c004e9194a63edb234d8ff5(frontier, G, unvisited, _G_stored_21167, _G_stored_21182, _G_stored_21197, _G_stored_21212, _frontier_21080, _frontier_alt_21091, _unvisited_alt_21107, _unvisited_in_dense_21110, H, W, bc_update, d, nS0, paths, upd, __frontier_21080_alt_21155, ___frontier_21080_alt_21155_nnz_count_21159, ____frontier_21080_alt_21155_nnz_count_21159_local_24218, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(G, 1))
                    ____frontier_21080_alt_21155_nnz_count_21159_local_24218 = glam_release!(____frontier_21080_alt_21155_nnz_count_21159_local_24218, glam_args)
                    __frontier_21080_use_dense_21190 = glam_release!(__frontier_21080_use_dense_21190, glam_args)
                    ___frontier_21080_alt_21155_stored_21200 = glam_nnz(__frontier_21080_alt_21155, ___frontier_21080_alt_21155_nnz_count_21159, 0)
                    ___frontier_21080_alt_21155_stored_21201 = glam_nnz(__frontier_21080_alt_21155, ___frontier_21080_alt_21155_nnz_count_21159, 1)
                    ___frontier_21080_alt_21155_size_21202 = glam_size(__frontier_21080_alt_21155, 0)
                    ___frontier_21080_alt_21155_size_21203 = glam_size(__frontier_21080_alt_21155, 1)
                    __frontier_21080_use_dense_21190 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __frontier_21080_to_sparse_21204 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__frontier_21080_alt_21155, __frontier_21080_to_sparse_21204, __frontier_21080_use_dense_21190, _G_stored_21167, _G_stored_21182, _G_stored_21197, _G_stored_21212, _frontier_21080, _frontier_alt_21091, _unvisited_alt_21107, _unvisited_in_dense_21110, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_206f8e555cc24f5896315a06cecef6f0(___frontier_21080_alt_21155_stored_21200, ___frontier_21080_alt_21155_stored_21201, ___frontier_21080_alt_21155_size_21202, ___frontier_21080_alt_21155_size_21203, __frontier_21080_alt_21155, _G_stored_21167, _G_stored_21182, _G_stored_21197, _G_stored_21212, _frontier_21080, _frontier_alt_21091, _unvisited_alt_21107, _unvisited_in_dense_21110, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_21080_use_dense_21190, __frontier_21080_to_sparse_21204)
                    ___frontier_21080_alt_21155_size_21202 = glam_release!(___frontier_21080_alt_21155_size_21202, glam_args)
                    ___frontier_21080_alt_21155_size_21203 = glam_release!(___frontier_21080_alt_21155_size_21203, glam_args)
                    ___frontier_21080_alt_21155_stored_21200 = glam_release!(___frontier_21080_alt_21155_stored_21200, glam_args)
                    ___frontier_21080_alt_21155_stored_21201 = glam_release!(___frontier_21080_alt_21155_stored_21201, glam_args)
                    if __frontier_21080_to_sparse_21204[]
                        __frontier_21080_to_sparse_21204 = glam_release!(__frontier_21080_to_sparse_21204, glam_args)
                        _frontier_21080 = glam_release!(_frontier_21080, glam_args)
                        _frontier_21080 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_21080_alt_21155, 0), finch_size(__frontier_21080_alt_21155, 1), ))
                        (__frontier_21080_alt_21155, __frontier_21080_use_dense_21190, _G_stored_21167, _G_stored_21182, _G_stored_21197, _G_stored_21212, _frontier_21080, _frontier_alt_21091, _unvisited_alt_21107, _unvisited_in_dense_21110, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_228f7e4e6ce9402eb7108131b8595892(__frontier_21080_alt_21155, __frontier_21080_use_dense_21190, _G_stored_21167, _G_stored_21182, _G_stored_21197, _G_stored_21212, _frontier_alt_21091, _unvisited_alt_21107, _unvisited_in_dense_21110, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_21080, finch_size(__frontier_21080_alt_21155, 0), finch_size(__frontier_21080_alt_21155, 1))
                    else
                        __frontier_21080_to_sparse_21204 = glam_release!(__frontier_21080_to_sparse_21204, glam_args)
                    end
                else
                    _frontier_21080 = glam_release!(_frontier_21080, glam_args)
                    _frontier_21080 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(frontier, 0), finch_size(G, 1), ))
                    (__frontier_21080_alt_21155, __frontier_21080_use_dense_21190, _G_stored_21167, _G_stored_21182, _G_stored_21197, _G_stored_21212, _frontier_21080, _frontier_alt_21091, _unvisited_alt_21107, _unvisited_in_dense_21110, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_7b87f36e206b4cb49e9474459adf0e7a(frontier, G, unvisited, __frontier_21080_alt_21155, __frontier_21080_use_dense_21190, _G_stored_21167, _G_stored_21182, _G_stored_21197, _G_stored_21212, _frontier_alt_21091, _unvisited_alt_21107, _unvisited_in_dense_21110, H, W, bc_update, d, nS0, paths, upd, _frontier_21080, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(G, 1))
                end
                __frontier_21080_in_dense_21158 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_21080_alt_21155, __frontier_21080_in_dense_21158, _G_stored_21167, _G_stored_21182, _G_stored_21197, _G_stored_21212, _frontier_21080, _frontier_alt_21091, _unvisited_alt_21107, _unvisited_in_dense_21110, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_19713dd3b6774fbdbb23068d7b9de432(__frontier_21080_use_dense_21190, __frontier_21080_alt_21155, _G_stored_21167, _G_stored_21182, _G_stored_21197, _G_stored_21212, _frontier_21080, _frontier_alt_21091, _unvisited_alt_21107, _unvisited_in_dense_21110, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_21080_in_dense_21158)
                __frontier_21080_use_dense_21190 = glam_release!(__frontier_21080_use_dense_21190, glam_args)
            else
                _unvisited_use_dense_21133 = glam_release!(_unvisited_use_dense_21133, glam_args)
                ___frontier_21080_alt_21155_size_21206 = glam_size(__frontier_21080_alt_21155, 0)
                ___frontier_21080_alt_21155_size_21207 = glam_size(__frontier_21080_alt_21155, 1)
                _frontier_stored_21208 = glam_dimension_size(frontier, 0)
                __unvisited_alt_21107_size_21209 = glam_size(_unvisited_alt_21107, 0)
                _frontier_stored_21210 = glam_dimension_size(frontier, 1)
                _G_size_21211 = glam_size(G, 0)
                __unvisited_alt_21107_stored_21213 = glam_dimension_size(_unvisited_alt_21107, 1)
                __frontier_21080_est_21214 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                __frontier_21080_use_dense_21205 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_21080_alt_21155, __frontier_21080_use_dense_21205, _G_stored_21167, _G_stored_21182, _G_stored_21197, _G_stored_21212, _frontier_21080, _frontier_alt_21091, _unvisited_alt_21107, _unvisited_in_dense_21110, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_aa166045e6544966b700f3dde6b45754(_frontier_stored_21208, __unvisited_alt_21107_size_21209, _frontier_stored_21210, _G_size_21211, _G_stored_21212, __unvisited_alt_21107_stored_21213, ___frontier_21080_alt_21155_size_21206, ___frontier_21080_alt_21155_size_21207, __frontier_21080_alt_21155, _G_stored_21167, _G_stored_21182, _G_stored_21197, _frontier_21080, _frontier_alt_21091, _unvisited_alt_21107, _unvisited_in_dense_21110, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_21080_est_21214, __frontier_21080_use_dense_21205)
                ___frontier_21080_alt_21155_size_21206 = glam_release!(___frontier_21080_alt_21155_size_21206, glam_args)
                ___frontier_21080_alt_21155_size_21207 = glam_release!(___frontier_21080_alt_21155_size_21207, glam_args)
                __frontier_21080_est_21214 = glam_release!(__frontier_21080_est_21214, glam_args)
                __unvisited_alt_21107_size_21209 = glam_release!(__unvisited_alt_21107_size_21209, glam_args)
                __unvisited_alt_21107_stored_21213 = glam_release!(__unvisited_alt_21107_stored_21213, glam_args)
                _G_size_21211 = glam_release!(_G_size_21211, glam_args)
                _frontier_stored_21208 = glam_release!(_frontier_stored_21208, glam_args)
                _frontier_stored_21210 = glam_release!(_frontier_stored_21210, glam_args)
                if __frontier_21080_use_dense_21205[]
                    ___frontier_21080_alt_21155_nnz_count_21159 = glam_release!(___frontier_21080_alt_21155_nnz_count_21159, glam_args)
                    __frontier_21080_alt_21155 = glam_release!(__frontier_21080_alt_21155, glam_args)
                    __frontier_21080_alt_21155 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(frontier, 0), finch_size(G, 1), ))
                    ___frontier_21080_alt_21155_nnz_count_21159 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    ____frontier_21080_alt_21155_nnz_count_21159_local_24649 = Finch.Scalar{0, Int64}(0)
                    (__frontier_21080_alt_21155, _G_stored_21167, _G_stored_21182, _G_stored_21197, _G_stored_21212, _frontier_21080, _frontier_alt_21091, _unvisited_alt_21107, _unvisited_in_dense_21110, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ___frontier_21080_alt_21155_nnz_count_21159, ) = kernel_a32b62b9244041948a60e9c994f30154(frontier, G, _unvisited_alt_21107, _G_stored_21167, _G_stored_21182, _G_stored_21197, _G_stored_21212, _frontier_21080, _frontier_alt_21091, _unvisited_in_dense_21110, H, W, bc_update, d, nS0, paths, unvisited, upd, __frontier_21080_alt_21155, ___frontier_21080_alt_21155_nnz_count_21159, ____frontier_21080_alt_21155_nnz_count_21159_local_24649, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(G, 1))
                    ____frontier_21080_alt_21155_nnz_count_21159_local_24649 = glam_release!(____frontier_21080_alt_21155_nnz_count_21159_local_24649, glam_args)
                    __frontier_21080_use_dense_21205 = glam_release!(__frontier_21080_use_dense_21205, glam_args)
                    ___frontier_21080_alt_21155_stored_21215 = glam_nnz(__frontier_21080_alt_21155, ___frontier_21080_alt_21155_nnz_count_21159, 0)
                    ___frontier_21080_alt_21155_stored_21216 = glam_nnz(__frontier_21080_alt_21155, ___frontier_21080_alt_21155_nnz_count_21159, 1)
                    ___frontier_21080_alt_21155_size_21217 = glam_size(__frontier_21080_alt_21155, 0)
                    ___frontier_21080_alt_21155_size_21218 = glam_size(__frontier_21080_alt_21155, 1)
                    __frontier_21080_use_dense_21205 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __frontier_21080_to_sparse_21219 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__frontier_21080_alt_21155, __frontier_21080_to_sparse_21219, __frontier_21080_use_dense_21205, _G_stored_21167, _G_stored_21182, _G_stored_21197, _G_stored_21212, _frontier_21080, _frontier_alt_21091, _unvisited_alt_21107, _unvisited_in_dense_21110, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_206f8e555cc24f5896315a06cecef6f0(___frontier_21080_alt_21155_stored_21215, ___frontier_21080_alt_21155_stored_21216, ___frontier_21080_alt_21155_size_21217, ___frontier_21080_alt_21155_size_21218, __frontier_21080_alt_21155, _G_stored_21167, _G_stored_21182, _G_stored_21197, _G_stored_21212, _frontier_21080, _frontier_alt_21091, _unvisited_alt_21107, _unvisited_in_dense_21110, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_21080_use_dense_21205, __frontier_21080_to_sparse_21219)
                    ___frontier_21080_alt_21155_size_21217 = glam_release!(___frontier_21080_alt_21155_size_21217, glam_args)
                    ___frontier_21080_alt_21155_size_21218 = glam_release!(___frontier_21080_alt_21155_size_21218, glam_args)
                    ___frontier_21080_alt_21155_stored_21215 = glam_release!(___frontier_21080_alt_21155_stored_21215, glam_args)
                    ___frontier_21080_alt_21155_stored_21216 = glam_release!(___frontier_21080_alt_21155_stored_21216, glam_args)
                    if __frontier_21080_to_sparse_21219[]
                        __frontier_21080_to_sparse_21219 = glam_release!(__frontier_21080_to_sparse_21219, glam_args)
                        _frontier_21080 = glam_release!(_frontier_21080, glam_args)
                        _frontier_21080 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_21080_alt_21155, 0), finch_size(__frontier_21080_alt_21155, 1), ))
                        (__frontier_21080_alt_21155, __frontier_21080_use_dense_21205, _G_stored_21167, _G_stored_21182, _G_stored_21197, _G_stored_21212, _frontier_21080, _frontier_alt_21091, _unvisited_alt_21107, _unvisited_in_dense_21110, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_228f7e4e6ce9402eb7108131b8595892(__frontier_21080_alt_21155, __frontier_21080_use_dense_21205, _G_stored_21167, _G_stored_21182, _G_stored_21197, _G_stored_21212, _frontier_alt_21091, _unvisited_alt_21107, _unvisited_in_dense_21110, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_21080, finch_size(__frontier_21080_alt_21155, 0), finch_size(__frontier_21080_alt_21155, 1))
                    else
                        __frontier_21080_to_sparse_21219 = glam_release!(__frontier_21080_to_sparse_21219, glam_args)
                    end
                else
                    _frontier_21080 = glam_release!(_frontier_21080, glam_args)
                    _frontier_21080 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(frontier, 0), finch_size(G, 1), ))
                    (__frontier_21080_alt_21155, __frontier_21080_use_dense_21205, _G_stored_21167, _G_stored_21182, _G_stored_21197, _G_stored_21212, _frontier_21080, _frontier_alt_21091, _unvisited_alt_21107, _unvisited_in_dense_21110, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_dcd5c948c06144c796e00563bd4e2399(frontier, G, _unvisited_alt_21107, __frontier_21080_alt_21155, __frontier_21080_use_dense_21205, _G_stored_21167, _G_stored_21182, _G_stored_21197, _G_stored_21212, _frontier_alt_21091, _unvisited_in_dense_21110, H, W, bc_update, d, nS0, paths, unvisited, upd, _frontier_21080, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(G, 1))
                end
                __frontier_21080_in_dense_21158 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_21080_alt_21155, __frontier_21080_in_dense_21158, _G_stored_21167, _G_stored_21182, _G_stored_21197, _G_stored_21212, _frontier_21080, _frontier_alt_21091, _unvisited_alt_21107, _unvisited_in_dense_21110, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_19713dd3b6774fbdbb23068d7b9de432(__frontier_21080_use_dense_21205, __frontier_21080_alt_21155, _G_stored_21167, _G_stored_21182, _G_stored_21197, _G_stored_21212, _frontier_21080, _frontier_alt_21091, _unvisited_alt_21107, _unvisited_in_dense_21110, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_21080_in_dense_21158)
                __frontier_21080_use_dense_21205 = glam_release!(__frontier_21080_use_dense_21205, glam_args)
            end
        end
        __frontier_alt_21091_size_21097 = glam_size(_frontier_alt_21091, 0)
        __frontier_alt_21091_size_21098 = glam_size(_frontier_alt_21091, 1)
        if __frontier_21080_in_dense_21158[]
            __frontier_21080_stored_21099 = glam_nnz(__frontier_21080_alt_21155, ___frontier_21080_alt_21155_nnz_count_21159, 0)
            __frontier_21080_stored_21100 = glam_nnz(__frontier_21080_alt_21155, ___frontier_21080_alt_21155_nnz_count_21159, 1)
            _frontier_est_21101 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _frontier_use_dense_21096 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__frontier_21080_alt_21155, __frontier_21080_in_dense_21158, _G_stored_21167, _G_stored_21182, _G_stored_21197, _G_stored_21212, _frontier_21080, _frontier_alt_21091, _frontier_use_dense_21096, _unvisited_alt_21107, _unvisited_in_dense_21110, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_a8b28845f87d49609519e3060206aa45(__frontier_21080_stored_21099, __frontier_21080_stored_21100, __frontier_alt_21091_size_21097, __frontier_alt_21091_size_21098, __frontier_21080_alt_21155, __frontier_21080_in_dense_21158, _G_stored_21167, _G_stored_21182, _G_stored_21197, _G_stored_21212, _frontier_21080, _frontier_alt_21091, _unvisited_alt_21107, _unvisited_in_dense_21110, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_est_21101, _frontier_use_dense_21096)
            __frontier_21080_stored_21099 = glam_release!(__frontier_21080_stored_21099, glam_args)
            __frontier_21080_stored_21100 = glam_release!(__frontier_21080_stored_21100, glam_args)
            __frontier_alt_21091_size_21097 = glam_release!(__frontier_alt_21091_size_21097, glam_args)
            __frontier_alt_21091_size_21098 = glam_release!(__frontier_alt_21091_size_21098, glam_args)
            _frontier_est_21101 = glam_release!(_frontier_est_21101, glam_args)
            if _frontier_use_dense_21096[]
                _frontier_alt_21091 = glam_release!(_frontier_alt_21091, glam_args)
                _frontier_alt_21091 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__frontier_21080_alt_21155, 0), finch_size(__frontier_21080_alt_21155, 1), ))
                __frontier_alt_21091_nnz_count_21095 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                ___frontier_alt_21091_nnz_count_21095_local_25144 = Finch.Scalar{0, Int64}(0)
                (__frontier_21080_alt_21155, __frontier_21080_in_dense_21158, _G_stored_21167, _G_stored_21182, _G_stored_21197, _G_stored_21212, _frontier_21080, _frontier_alt_21091, _unvisited_alt_21107, _unvisited_in_dense_21110, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_alt_21091_nnz_count_21095, ) = kernel_5fc03492df4741bdb792023f11b4e911(__frontier_21080_alt_21155, __frontier_21080_in_dense_21158, _G_stored_21167, _G_stored_21182, _G_stored_21197, _G_stored_21212, _frontier_21080, _unvisited_alt_21107, _unvisited_in_dense_21110, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_alt_21091, __frontier_alt_21091_nnz_count_21095, ___frontier_alt_21091_nnz_count_21095_local_25144, finch_size(__frontier_21080_alt_21155, 0), finch_size(__frontier_21080_alt_21155, 1))
                ___frontier_alt_21091_nnz_count_21095_local_25144 = glam_release!(___frontier_alt_21091_nnz_count_21095_local_25144, glam_args)
                _frontier_use_dense_21096 = glam_release!(_frontier_use_dense_21096, glam_args)
                __frontier_alt_21091_stored_21102 = glam_nnz(_frontier_alt_21091, __frontier_alt_21091_nnz_count_21095, 0)
                __frontier_alt_21091_stored_21103 = glam_nnz(_frontier_alt_21091, __frontier_alt_21091_nnz_count_21095, 1)
                __frontier_alt_21091_nnz_count_21095 = glam_release!(__frontier_alt_21091_nnz_count_21095, glam_args)
                __frontier_alt_21091_size_21104 = glam_size(_frontier_alt_21091, 0)
                __frontier_alt_21091_size_21105 = glam_size(_frontier_alt_21091, 1)
                _frontier_use_dense_21096 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _frontier_to_sparse_21106 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_21080_alt_21155, __frontier_21080_in_dense_21158, _G_stored_21167, _G_stored_21182, _G_stored_21197, _G_stored_21212, _frontier_21080, _frontier_alt_21091, _frontier_to_sparse_21106, _frontier_use_dense_21096, _unvisited_alt_21107, _unvisited_in_dense_21110, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_2ff36f1066464282bac1a647dfd0f1f6(__frontier_alt_21091_stored_21102, __frontier_alt_21091_stored_21103, __frontier_alt_21091_size_21104, __frontier_alt_21091_size_21105, __frontier_21080_alt_21155, __frontier_21080_in_dense_21158, _G_stored_21167, _G_stored_21182, _G_stored_21197, _G_stored_21212, _frontier_21080, _frontier_alt_21091, _unvisited_alt_21107, _unvisited_in_dense_21110, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_use_dense_21096, _frontier_to_sparse_21106)
                __frontier_alt_21091_size_21104 = glam_release!(__frontier_alt_21091_size_21104, glam_args)
                __frontier_alt_21091_size_21105 = glam_release!(__frontier_alt_21091_size_21105, glam_args)
                __frontier_alt_21091_stored_21102 = glam_release!(__frontier_alt_21091_stored_21102, glam_args)
                __frontier_alt_21091_stored_21103 = glam_release!(__frontier_alt_21091_stored_21103, glam_args)
                if _frontier_to_sparse_21106[]
                    _frontier_to_sparse_21106 = glam_release!(_frontier_to_sparse_21106, glam_args)
                    frontier = glam_release!(frontier, glam_args)
                    frontier = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_21080_alt_21155, 0), finch_size(__frontier_21080_alt_21155, 1), ))
                    (__frontier_21080_alt_21155, __frontier_21080_in_dense_21158, _G_stored_21167, _G_stored_21182, _G_stored_21197, _G_stored_21212, _frontier_21080, _frontier_alt_21091, _frontier_use_dense_21096, _unvisited_alt_21107, _unvisited_in_dense_21110, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_f377cc59e31446cfb1a3df4202fa61d7(__frontier_21080_alt_21155, __frontier_21080_in_dense_21158, _G_stored_21167, _G_stored_21182, _G_stored_21197, _G_stored_21212, _frontier_21080, _frontier_alt_21091, _frontier_use_dense_21096, _unvisited_alt_21107, _unvisited_in_dense_21110, G, H, W, bc_update, d, nS0, paths, unvisited, upd, frontier, finch_size(__frontier_21080_alt_21155, 0), finch_size(__frontier_21080_alt_21155, 1))
                else
                    _frontier_to_sparse_21106 = glam_release!(_frontier_to_sparse_21106, glam_args)
                end
            else
                frontier = glam_release!(frontier, glam_args)
                frontier = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_21080_alt_21155, 0), finch_size(__frontier_21080_alt_21155, 1), ))
                (__frontier_21080_alt_21155, __frontier_21080_in_dense_21158, _G_stored_21167, _G_stored_21182, _G_stored_21197, _G_stored_21212, _frontier_21080, _frontier_alt_21091, _frontier_use_dense_21096, _unvisited_alt_21107, _unvisited_in_dense_21110, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_f377cc59e31446cfb1a3df4202fa61d7(__frontier_21080_alt_21155, __frontier_21080_in_dense_21158, _G_stored_21167, _G_stored_21182, _G_stored_21197, _G_stored_21212, _frontier_21080, _frontier_alt_21091, _frontier_use_dense_21096, _unvisited_alt_21107, _unvisited_in_dense_21110, G, H, W, bc_update, d, nS0, paths, unvisited, upd, frontier, finch_size(__frontier_21080_alt_21155, 0), finch_size(__frontier_21080_alt_21155, 1))
            end
        else
            __frontier_21080_stored_21099 = glam_dimension_size(_frontier_21080, 0)
            __frontier_21080_stored_21100 = glam_dimension_size(_frontier_21080, 1)
            _frontier_est_21101 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _frontier_use_dense_21096 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__frontier_21080_alt_21155, __frontier_21080_in_dense_21158, _G_stored_21167, _G_stored_21182, _G_stored_21197, _G_stored_21212, _frontier_21080, _frontier_alt_21091, _frontier_use_dense_21096, _unvisited_alt_21107, _unvisited_in_dense_21110, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_a8b28845f87d49609519e3060206aa45(__frontier_21080_stored_21099, __frontier_21080_stored_21100, __frontier_alt_21091_size_21097, __frontier_alt_21091_size_21098, __frontier_21080_alt_21155, __frontier_21080_in_dense_21158, _G_stored_21167, _G_stored_21182, _G_stored_21197, _G_stored_21212, _frontier_21080, _frontier_alt_21091, _unvisited_alt_21107, _unvisited_in_dense_21110, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_est_21101, _frontier_use_dense_21096)
            __frontier_21080_stored_21099 = glam_release!(__frontier_21080_stored_21099, glam_args)
            __frontier_21080_stored_21100 = glam_release!(__frontier_21080_stored_21100, glam_args)
            __frontier_alt_21091_size_21097 = glam_release!(__frontier_alt_21091_size_21097, glam_args)
            __frontier_alt_21091_size_21098 = glam_release!(__frontier_alt_21091_size_21098, glam_args)
            _frontier_est_21101 = glam_release!(_frontier_est_21101, glam_args)
            if _frontier_use_dense_21096[]
                _frontier_alt_21091 = glam_release!(_frontier_alt_21091, glam_args)
                _frontier_alt_21091 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_frontier_21080, 0), finch_size(_frontier_21080, 1), ))
                __frontier_alt_21091_nnz_count_21095 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                ___frontier_alt_21091_nnz_count_21095_local_25508 = Finch.Scalar{0, Int64}(0)
                (__frontier_21080_alt_21155, __frontier_21080_in_dense_21158, _G_stored_21167, _G_stored_21182, _G_stored_21197, _G_stored_21212, _frontier_21080, _frontier_alt_21091, _unvisited_alt_21107, _unvisited_in_dense_21110, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_alt_21091_nnz_count_21095, ) = kernel_1a02b317499b4732aa6a68e82b14d6f7(_frontier_21080, __frontier_21080_alt_21155, __frontier_21080_in_dense_21158, _G_stored_21167, _G_stored_21182, _G_stored_21197, _G_stored_21212, _unvisited_alt_21107, _unvisited_in_dense_21110, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_alt_21091, __frontier_alt_21091_nnz_count_21095, ___frontier_alt_21091_nnz_count_21095_local_25508, finch_size(_frontier_21080, 0), finch_size(_frontier_21080, 1))
                ___frontier_alt_21091_nnz_count_21095_local_25508 = glam_release!(___frontier_alt_21091_nnz_count_21095_local_25508, glam_args)
                _frontier_use_dense_21096 = glam_release!(_frontier_use_dense_21096, glam_args)
                __frontier_alt_21091_stored_21102 = glam_nnz(_frontier_alt_21091, __frontier_alt_21091_nnz_count_21095, 0)
                __frontier_alt_21091_stored_21103 = glam_nnz(_frontier_alt_21091, __frontier_alt_21091_nnz_count_21095, 1)
                __frontier_alt_21091_nnz_count_21095 = glam_release!(__frontier_alt_21091_nnz_count_21095, glam_args)
                __frontier_alt_21091_size_21104 = glam_size(_frontier_alt_21091, 0)
                __frontier_alt_21091_size_21105 = glam_size(_frontier_alt_21091, 1)
                _frontier_use_dense_21096 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _frontier_to_sparse_21106 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_21080_alt_21155, __frontier_21080_in_dense_21158, _G_stored_21167, _G_stored_21182, _G_stored_21197, _G_stored_21212, _frontier_21080, _frontier_alt_21091, _frontier_to_sparse_21106, _frontier_use_dense_21096, _unvisited_alt_21107, _unvisited_in_dense_21110, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_2ff36f1066464282bac1a647dfd0f1f6(__frontier_alt_21091_stored_21102, __frontier_alt_21091_stored_21103, __frontier_alt_21091_size_21104, __frontier_alt_21091_size_21105, __frontier_21080_alt_21155, __frontier_21080_in_dense_21158, _G_stored_21167, _G_stored_21182, _G_stored_21197, _G_stored_21212, _frontier_21080, _frontier_alt_21091, _unvisited_alt_21107, _unvisited_in_dense_21110, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_use_dense_21096, _frontier_to_sparse_21106)
                __frontier_alt_21091_size_21104 = glam_release!(__frontier_alt_21091_size_21104, glam_args)
                __frontier_alt_21091_size_21105 = glam_release!(__frontier_alt_21091_size_21105, glam_args)
                __frontier_alt_21091_stored_21102 = glam_release!(__frontier_alt_21091_stored_21102, glam_args)
                __frontier_alt_21091_stored_21103 = glam_release!(__frontier_alt_21091_stored_21103, glam_args)
                if _frontier_to_sparse_21106[]
                    _frontier_to_sparse_21106 = glam_release!(_frontier_to_sparse_21106, glam_args)
                    frontier = glam_release!(frontier, glam_args)
                    frontier = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_frontier_alt_21091, 0), finch_size(_frontier_alt_21091, 1), ))
                    (__frontier_21080_alt_21155, __frontier_21080_in_dense_21158, _G_stored_21167, _G_stored_21182, _G_stored_21197, _G_stored_21212, _frontier_21080, _frontier_alt_21091, _frontier_use_dense_21096, _unvisited_alt_21107, _unvisited_in_dense_21110, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_f8c20ebf1c514c68b5eb5ddc1b91ef8b(_frontier_alt_21091, __frontier_21080_alt_21155, __frontier_21080_in_dense_21158, _G_stored_21167, _G_stored_21182, _G_stored_21197, _G_stored_21212, _frontier_21080, _frontier_use_dense_21096, _unvisited_alt_21107, _unvisited_in_dense_21110, G, H, W, bc_update, d, nS0, paths, unvisited, upd, frontier, finch_size(_frontier_alt_21091, 0), finch_size(_frontier_alt_21091, 1))
                else
                    _frontier_to_sparse_21106 = glam_release!(_frontier_to_sparse_21106, glam_args)
                end
            else
                frontier = glam_release!(frontier, glam_args)
                frontier = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_frontier_21080, 0), finch_size(_frontier_21080, 1), ))
                (__frontier_21080_alt_21155, __frontier_21080_in_dense_21158, _G_stored_21167, _G_stored_21182, _G_stored_21197, _G_stored_21212, _frontier_21080, _frontier_alt_21091, _frontier_use_dense_21096, _unvisited_alt_21107, _unvisited_in_dense_21110, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_d1294c3339dc4e29b6dcb2a386920343(_frontier_21080, __frontier_21080_alt_21155, __frontier_21080_in_dense_21158, _G_stored_21167, _G_stored_21182, _G_stored_21197, _G_stored_21212, _frontier_alt_21091, _frontier_use_dense_21096, _unvisited_alt_21107, _unvisited_in_dense_21110, G, H, W, bc_update, d, nS0, paths, unvisited, upd, frontier, finch_size(_frontier_21080, 0), finch_size(_frontier_21080, 1))
            end
        end
        _frontier_in_dense_21094 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (__frontier_21080_alt_21155, __frontier_21080_in_dense_21158, _G_stored_21167, _G_stored_21182, _G_stored_21197, _G_stored_21212, _frontier_21080, _frontier_alt_21091, _frontier_in_dense_21094, _frontier_use_dense_21096, _unvisited_alt_21107, _unvisited_in_dense_21110, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_c4b0e049b9cf41f8aaa6ed8bf16e5d69(_frontier_use_dense_21096, __frontier_21080_alt_21155, __frontier_21080_in_dense_21158, _G_stored_21167, _G_stored_21182, _G_stored_21197, _G_stored_21212, _frontier_21080, _frontier_alt_21091, _unvisited_alt_21107, _unvisited_in_dense_21110, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_in_dense_21094)
        if _frontier_use_dense_21096[]
            _frontier_use_dense_21096 = glam_release!(_frontier_use_dense_21096, glam_args)
            nonempty = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            _nonempty_local_25797 = Finch.Scalar{false, Bool}(false)
            (__frontier_21080_alt_21155, __frontier_21080_in_dense_21158, _G_stored_21167, _G_stored_21182, _G_stored_21197, _G_stored_21212, _frontier_21080, _frontier_alt_21091, _frontier_in_dense_21094, _unvisited_alt_21107, _unvisited_in_dense_21110, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, ) = kernel_53737d95a1fd4235aee734925c0a2fba(_frontier_alt_21091, __frontier_21080_alt_21155, __frontier_21080_in_dense_21158, _G_stored_21167, _G_stored_21182, _G_stored_21197, _G_stored_21212, _frontier_21080, _frontier_in_dense_21094, _unvisited_alt_21107, _unvisited_in_dense_21110, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, nonempty, _nonempty_local_25797, finch_size(_frontier_alt_21091, 0), finch_size(_frontier_alt_21091, 1))
            _nonempty_local_25797 = glam_release!(_nonempty_local_25797, glam_args)
        else
            _frontier_use_dense_21096 = glam_release!(_frontier_use_dense_21096, glam_args)
            nonempty = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            _nonempty_local_25871 = Finch.Scalar{false, Bool}(false)
            (__frontier_21080_alt_21155, __frontier_21080_in_dense_21158, _G_stored_21167, _G_stored_21182, _G_stored_21197, _G_stored_21212, _frontier_21080, _frontier_alt_21091, _frontier_in_dense_21094, _unvisited_alt_21107, _unvisited_in_dense_21110, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, ) = kernel_36120a55223d491285ca8bf13e254504(frontier, __frontier_21080_alt_21155, __frontier_21080_in_dense_21158, _G_stored_21167, _G_stored_21182, _G_stored_21197, _G_stored_21212, _frontier_21080, _frontier_alt_21091, _frontier_in_dense_21094, _unvisited_alt_21107, _unvisited_in_dense_21110, G, H, W, bc_update, d, nS0, paths, unvisited, upd, nonempty, _nonempty_local_25871, finch_size(frontier, 0), finch_size(frontier, 1))
            _nonempty_local_25871 = glam_release!(_nonempty_local_25871, glam_args)
        end
    end
    nonempty = glam_release!(nonempty, glam_args)
    ___frontier_21080_alt_21155_nnz_count_21159 = glam_release!(___frontier_21080_alt_21155_nnz_count_21159, glam_args)
    __frontier_21080_alt_21155 = glam_release!(__frontier_21080_alt_21155, glam_args)
    _G_stored_21167 = glam_release!(_G_stored_21167, glam_args)
    _G_stored_21182 = glam_release!(_G_stored_21182, glam_args)
    _G_stored_21197 = glam_release!(_G_stored_21197, glam_args)
    _G_stored_21212 = glam_release!(_G_stored_21212, glam_args)
    _frontier_21080 = glam_release!(_frontier_21080, glam_args)
    _frontier_alt_21091 = glam_release!(_frontier_alt_21091, glam_args)
    _unvisited_alt_21107 = glam_release!(_unvisited_alt_21107, glam_args)
    _unvisited_nnz_count_21111 = glam_release!(_unvisited_nnz_count_21111, glam_args)
    frontier = glam_release!(frontier, glam_args)
    unvisited = glam_release!(unvisited, glam_args)
    if _frontier_in_dense_21094[]
        _frontier_in_dense_21094 = glam_release!(_frontier_in_dense_21094, glam_args)
    else
        _frontier_in_dense_21094 = glam_release!(_frontier_in_dense_21094, glam_args)
    end
    _unvisited_in_alt_21154 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (__frontier_21080_in_dense_21158, _unvisited_in_alt_21154, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_322095dc3b2a41998a010485b94a3441(_unvisited_in_dense_21110, __frontier_21080_in_dense_21158, G, H, W, bc_update, d, nS0, paths, upd, _unvisited_in_alt_21154)
    _unvisited_in_dense_21110 = glam_release!(_unvisited_in_dense_21110, glam_args)
    if _unvisited_in_alt_21154[]
        _unvisited_in_alt_21154 = glam_release!(_unvisited_in_alt_21154, glam_args)
    else
        _unvisited_in_alt_21154 = glam_release!(_unvisited_in_alt_21154, glam_args)
    end
    if __frontier_21080_in_dense_21158[]
        __frontier_21080_in_dense_21158 = glam_release!(__frontier_21080_in_dense_21158, glam_args)
    else
        __frontier_21080_in_dense_21158 = glam_release!(__frontier_21080_in_dense_21158, glam_args)
    end
    _condition_21088 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (_condition_21088, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_f9f0ce790d52476697eae948336a76f7(bc_update, d, G, H, W, nS0, paths, upd, _condition_21088, finch_size(bc_update, 0), finch_size(bc_update, 1))
    _init_arg_21221 = glam_size(W, 0)
    _init_arg_21222 = glam_size(W, 1)
    _W_alt_21220 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(_init_arg_21221[]) * Int(_init_arg_21222[]))), Int(_init_arg_21222[])), Int(_init_arg_21221[])))
    _init_arg_21221 = glam_release!(_init_arg_21221, glam_args)
    _init_arg_21222 = glam_release!(_init_arg_21222, glam_args)
    __W_alt_21220_nnz_count_21224 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
    __W_alt_21220_nnz_count_21224 = glam_release!(__W_alt_21220_nnz_count_21224, glam_args)
    _W_in_dense_21223 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (_W_alt_21220, _W_in_dense_21223, _condition_21088, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_ac2d80a592f142fb9ce9f663d4bb6e3b(_W_alt_21220, _condition_21088, G, H, W, bc_update, d, nS0, paths, upd, _W_in_dense_21223)
    _init_arg_21237 = glam_size(upd, 0)
    _init_arg_21238 = glam_size(upd, 1)
    _upd_alt_21236 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(_init_arg_21237[]) * Int(_init_arg_21238[]))), Int(_init_arg_21238[])), Int(_init_arg_21237[])))
    _init_arg_21237 = glam_release!(_init_arg_21237, glam_args)
    _init_arg_21238 = glam_release!(_init_arg_21238, glam_args)
    __upd_alt_21236_nnz_count_21240 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
    __upd_alt_21236_nnz_count_21240 = glam_release!(__upd_alt_21236_nnz_count_21240, glam_args)
    _upd_in_dense_21239 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (_W_alt_21220, _W_in_dense_21223, _condition_21088, _upd_alt_21236, _upd_in_dense_21239, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_ffa0f144022040e3a57baf0bf4e4a85e(_W_alt_21220, _W_in_dense_21223, _condition_21088, _upd_alt_21236, G, H, W, bc_update, d, nS0, paths, upd, _upd_in_dense_21239)
    while _condition_21088[]
        _condition_21088 = glam_release!(_condition_21088, glam_args)
        _H_size_21075 = glam_size(H, 1)
        _W_in_dense_21223 = glam_release!(_W_in_dense_21223, glam_args)
        _upd_in_dense_21239 = glam_release!(_upd_in_dense_21239, glam_args)
        _H_size_21076 = glam_size(H, 2)
        _H_slice_21074 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, fill(Bool(false), 0)), Int(_H_size_21076[]), Finch.PlusOneVector(zeros(Int64, Int(_H_size_21075[]) + 1)), Finch.PlusOneVector(Int64[])), Int(_H_size_21075[])))
        _init_arg_21089 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        __init_arg_21089_local_26071 = Finch.Scalar{0, Int64}(0)
        (_H_size_21075, _H_size_21076, _H_slice_21074, _W_alt_21220, _upd_alt_21236, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_149c67ddd18d4f349f2eaa458df0f81f(d, _H_slice_21074, H, _H_size_21075, _H_size_21076, _W_alt_21220, _upd_alt_21236, G, W, bc_update, nS0, paths, upd, _init_arg_21089, __init_arg_21089_local_26071, finch_size(H, 1), finch_size(H, 2))
        __init_arg_21089_local_26071 = glam_release!(__init_arg_21089_local_26071, glam_args)
        _init_arg_21089 = glam_release!(_init_arg_21089, glam_args)
        __W_alt_21220_size_21226 = glam_size(_W_alt_21220, 0)
        __W_alt_21220_size_21227 = glam_size(_W_alt_21220, 1)
        __H_slice_21074_stored_21228 = glam_dimension_size(_H_slice_21074, 0)
        __H_slice_21074_stored_21229 = glam_dimension_size(_H_slice_21074, 1)
        _W_est_21230 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        _W_use_dense_21225 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (_H_size_21075, _H_size_21076, _H_slice_21074, _W_alt_21220, _W_use_dense_21225, _upd_alt_21236, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_34179f9369ac444e9b41030fce4972b4(__H_slice_21074_stored_21228, __H_slice_21074_stored_21229, __W_alt_21220_size_21226, __W_alt_21220_size_21227, _H_size_21075, _H_size_21076, _H_slice_21074, _W_alt_21220, _upd_alt_21236, G, H, W, bc_update, d, nS0, paths, upd, _W_est_21230, _W_use_dense_21225)
        __H_slice_21074_stored_21228 = glam_release!(__H_slice_21074_stored_21228, glam_args)
        __H_slice_21074_stored_21229 = glam_release!(__H_slice_21074_stored_21229, glam_args)
        __W_alt_21220_size_21226 = glam_release!(__W_alt_21220_size_21226, glam_args)
        __W_alt_21220_size_21227 = glam_release!(__W_alt_21220_size_21227, glam_args)
        _W_est_21230 = glam_release!(_W_est_21230, glam_args)
        if _W_use_dense_21225[]
            _W_alt_21220 = glam_release!(_W_alt_21220, glam_args)
            _W_alt_21220 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_H_slice_21074, 0), finch_size(_H_slice_21074, 1), ))
            __W_alt_21220_nnz_count_21224 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            ___W_alt_21220_nnz_count_21224_local_26180 = Finch.Scalar{0, Int64}(0)
            (_H_size_21075, _H_size_21076, _W_alt_21220, _upd_alt_21236, G, H, W, bc_update, d, nS0, paths, upd, __W_alt_21220_nnz_count_21224, ) = kernel_059267c02e664190a85c242c9b9e0c10(_H_slice_21074, bc_update, paths, _H_size_21075, _H_size_21076, _upd_alt_21236, G, H, W, d, nS0, upd, _W_alt_21220, __W_alt_21220_nnz_count_21224, ___W_alt_21220_nnz_count_21224_local_26180, finch_size(_H_slice_21074, 0), finch_size(_H_slice_21074, 1))
            ___W_alt_21220_nnz_count_21224_local_26180 = glam_release!(___W_alt_21220_nnz_count_21224_local_26180, glam_args)
            _H_slice_21074 = glam_release!(_H_slice_21074, glam_args)
            _W_use_dense_21225 = glam_release!(_W_use_dense_21225, glam_args)
            __W_alt_21220_stored_21231 = glam_nnz(_W_alt_21220, __W_alt_21220_nnz_count_21224, 0)
            __W_alt_21220_stored_21232 = glam_nnz(_W_alt_21220, __W_alt_21220_nnz_count_21224, 1)
            __W_alt_21220_nnz_count_21224 = glam_release!(__W_alt_21220_nnz_count_21224, glam_args)
            __W_alt_21220_size_21233 = glam_size(_W_alt_21220, 0)
            __W_alt_21220_size_21234 = glam_size(_W_alt_21220, 1)
            _W_use_dense_21225 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            _W_to_sparse_21235 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_H_size_21075, _H_size_21076, _W_alt_21220, _W_to_sparse_21235, _W_use_dense_21225, _upd_alt_21236, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_5350493056e6403a99c0d51ed2af39ad(__W_alt_21220_stored_21231, __W_alt_21220_stored_21232, __W_alt_21220_size_21233, __W_alt_21220_size_21234, _H_size_21075, _H_size_21076, _W_alt_21220, _upd_alt_21236, G, H, W, bc_update, d, nS0, paths, upd, _W_use_dense_21225, _W_to_sparse_21235)
            __W_alt_21220_size_21233 = glam_release!(__W_alt_21220_size_21233, glam_args)
            __W_alt_21220_size_21234 = glam_release!(__W_alt_21220_size_21234, glam_args)
            __W_alt_21220_stored_21231 = glam_release!(__W_alt_21220_stored_21231, glam_args)
            __W_alt_21220_stored_21232 = glam_release!(__W_alt_21220_stored_21232, glam_args)
            if _W_to_sparse_21235[]
                _W_to_sparse_21235 = glam_release!(_W_to_sparse_21235, glam_args)
                W = glam_release!(W, glam_args)
                W = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_W_alt_21220, 0), finch_size(_W_alt_21220, 1), ))
                (_H_size_21075, _H_size_21076, _W_alt_21220, _W_use_dense_21225, _upd_alt_21236, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_c63559bce1d24ddf9c79f3b188983a79(_W_alt_21220, _H_size_21075, _H_size_21076, _W_use_dense_21225, _upd_alt_21236, G, H, bc_update, d, nS0, paths, upd, W, finch_size(_W_alt_21220, 0), finch_size(_W_alt_21220, 1))
            else
                _W_to_sparse_21235 = glam_release!(_W_to_sparse_21235, glam_args)
            end
        else
            W = glam_release!(W, glam_args)
            W = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_H_slice_21074, 0), finch_size(_H_slice_21074, 1), ))
            (_H_size_21075, _H_size_21076, _W_alt_21220, _W_use_dense_21225, _upd_alt_21236, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_3a5fc283eeaf4786a6265dee5555020b(_H_slice_21074, bc_update, paths, _H_size_21075, _H_size_21076, _W_alt_21220, _W_use_dense_21225, _upd_alt_21236, G, H, d, nS0, upd, W, finch_size(_H_slice_21074, 0), finch_size(_H_slice_21074, 1))
            _H_slice_21074 = glam_release!(_H_slice_21074, glam_args)
        end
        _W_in_dense_21223 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (_H_size_21075, _H_size_21076, _W_alt_21220, _W_in_dense_21223, _W_use_dense_21225, _upd_alt_21236, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_c4fcf1b797f2484b8973ffe3fc07eb46(_W_use_dense_21225, _H_size_21075, _H_size_21076, _W_alt_21220, _upd_alt_21236, G, H, W, bc_update, d, nS0, paths, upd, _W_in_dense_21223)
        _H_slice_21077 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, fill(Bool(false), 0)), Int(_H_size_21076[]), Finch.PlusOneVector(zeros(Int64, Int(_H_size_21075[]) + 1)), Finch.PlusOneVector(Int64[])), Int(_H_size_21075[])))
        _H_size_21075 = glam_release!(_H_size_21075, glam_args)
        _H_size_21076 = glam_release!(_H_size_21076, glam_args)
        _init_arg_21090 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        __init_arg_21090_local_26424 = Finch.Scalar{0, Int64}(0)
        (_H_slice_21077, _W_alt_21220, _W_in_dense_21223, _W_use_dense_21225, _upd_alt_21236, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_5f1edf7ec0894ccbb8a19baf05b54743(d, _H_slice_21077, H, _W_alt_21220, _W_in_dense_21223, _W_use_dense_21225, _upd_alt_21236, G, W, bc_update, nS0, paths, upd, _init_arg_21090, __init_arg_21090_local_26424, finch_size(H, 1), finch_size(H, 2))
        __init_arg_21090_local_26424 = glam_release!(__init_arg_21090_local_26424, glam_args)
        _init_arg_21090 = glam_release!(_init_arg_21090, glam_args)
        if _W_use_dense_21225[]
            _W_use_dense_21225 = glam_release!(_W_use_dense_21225, glam_args)
            __upd_alt_21236_size_21242 = glam_size(_upd_alt_21236, 0)
            __upd_alt_21236_size_21243 = glam_size(_upd_alt_21236, 1)
            __H_slice_21077_stored_21244 = glam_dimension_size(_H_slice_21077, 0)
            __H_slice_21077_stored_21245 = glam_dimension_size(_H_slice_21077, 1)
            _upd_est_21246 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _upd_use_dense_21241 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_H_slice_21077, _W_alt_21220, _W_in_dense_21223, _upd_alt_21236, _upd_use_dense_21241, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_12b6902d424c48bdaa127c6930451af1(__H_slice_21077_stored_21244, __H_slice_21077_stored_21245, __upd_alt_21236_size_21242, __upd_alt_21236_size_21243, _H_slice_21077, _W_alt_21220, _W_in_dense_21223, _upd_alt_21236, G, H, W, bc_update, d, nS0, paths, upd, _upd_est_21246, _upd_use_dense_21241)
            __H_slice_21077_stored_21244 = glam_release!(__H_slice_21077_stored_21244, glam_args)
            __H_slice_21077_stored_21245 = glam_release!(__H_slice_21077_stored_21245, glam_args)
            __upd_alt_21236_size_21242 = glam_release!(__upd_alt_21236_size_21242, glam_args)
            __upd_alt_21236_size_21243 = glam_release!(__upd_alt_21236_size_21243, glam_args)
            _upd_est_21246 = glam_release!(_upd_est_21246, glam_args)
            if _upd_use_dense_21241[]
                _upd_alt_21236 = glam_release!(_upd_alt_21236, glam_args)
                _upd_alt_21236 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_H_slice_21077, 0), finch_size(_H_slice_21077, 1), ))
                __upd_alt_21236_nnz_count_21240 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                ___upd_alt_21236_nnz_count_21240_local_26532 = Finch.Scalar{0, Int64}(0)
                (_W_alt_21220, _W_in_dense_21223, _upd_alt_21236, G, H, W, bc_update, d, nS0, paths, upd, __upd_alt_21236_nnz_count_21240, ) = kernel_c3beeca3c73a4cc0b6ff8d05a54907c6(_H_slice_21077, G, _W_alt_21220, _W_in_dense_21223, H, W, bc_update, d, nS0, paths, upd, _upd_alt_21236, __upd_alt_21236_nnz_count_21240, ___upd_alt_21236_nnz_count_21240_local_26532, finch_size(_H_slice_21077, 0), finch_size(_H_slice_21077, 1), finch_size(G, 1))
                ___upd_alt_21236_nnz_count_21240_local_26532 = glam_release!(___upd_alt_21236_nnz_count_21240_local_26532, glam_args)
                _H_slice_21077 = glam_release!(_H_slice_21077, glam_args)
                _upd_use_dense_21241 = glam_release!(_upd_use_dense_21241, glam_args)
                __upd_alt_21236_stored_21247 = glam_nnz(_upd_alt_21236, __upd_alt_21236_nnz_count_21240, 0)
                __upd_alt_21236_stored_21248 = glam_nnz(_upd_alt_21236, __upd_alt_21236_nnz_count_21240, 1)
                __upd_alt_21236_nnz_count_21240 = glam_release!(__upd_alt_21236_nnz_count_21240, glam_args)
                __upd_alt_21236_size_21249 = glam_size(_upd_alt_21236, 0)
                __upd_alt_21236_size_21250 = glam_size(_upd_alt_21236, 1)
                _upd_use_dense_21241 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _upd_to_sparse_21251 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_W_alt_21220, _W_in_dense_21223, _upd_alt_21236, _upd_to_sparse_21251, _upd_use_dense_21241, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_73e2d598754f4428aa2c08d5b816dc1f(__upd_alt_21236_stored_21247, __upd_alt_21236_stored_21248, __upd_alt_21236_size_21249, __upd_alt_21236_size_21250, _W_alt_21220, _W_in_dense_21223, _upd_alt_21236, G, H, W, bc_update, d, nS0, paths, upd, _upd_use_dense_21241, _upd_to_sparse_21251)
                __upd_alt_21236_size_21249 = glam_release!(__upd_alt_21236_size_21249, glam_args)
                __upd_alt_21236_size_21250 = glam_release!(__upd_alt_21236_size_21250, glam_args)
                __upd_alt_21236_stored_21247 = glam_release!(__upd_alt_21236_stored_21247, glam_args)
                __upd_alt_21236_stored_21248 = glam_release!(__upd_alt_21236_stored_21248, glam_args)
                if _upd_to_sparse_21251[]
                    _upd_to_sparse_21251 = glam_release!(_upd_to_sparse_21251, glam_args)
                    upd = glam_release!(upd, glam_args)
                    upd = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_upd_alt_21236, 0), finch_size(_upd_alt_21236, 1), ))
                    (_W_alt_21220, _W_in_dense_21223, _upd_alt_21236, _upd_use_dense_21241, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_3827a358496d4b8c9e87cab80fe3beb5(_upd_alt_21236, _W_alt_21220, _W_in_dense_21223, _upd_use_dense_21241, G, H, W, bc_update, d, nS0, paths, upd, finch_size(_upd_alt_21236, 0), finch_size(_upd_alt_21236, 1))
                else
                    _upd_to_sparse_21251 = glam_release!(_upd_to_sparse_21251, glam_args)
                end
            else
                upd = glam_release!(upd, glam_args)
                upd = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_H_slice_21077, 0), finch_size(_H_slice_21077, 1), ))
                (_W_alt_21220, _W_in_dense_21223, _upd_alt_21236, _upd_use_dense_21241, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_cd1059ea689a4c22805dad92897dee80(_H_slice_21077, G, _W_alt_21220, _W_in_dense_21223, _upd_alt_21236, _upd_use_dense_21241, H, W, bc_update, d, nS0, paths, upd, finch_size(_H_slice_21077, 0), finch_size(_H_slice_21077, 1), finch_size(G, 1))
                _H_slice_21077 = glam_release!(_H_slice_21077, glam_args)
            end
            _upd_in_dense_21239 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_W_alt_21220, _W_in_dense_21223, _upd_alt_21236, _upd_in_dense_21239, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_e7a2ab18436445beae53a372114a9390(_upd_use_dense_21241, _W_alt_21220, _W_in_dense_21223, _upd_alt_21236, G, H, W, bc_update, d, nS0, paths, upd, _upd_in_dense_21239)
            _upd_use_dense_21241 = glam_release!(_upd_use_dense_21241, glam_args)
        else
            _W_use_dense_21225 = glam_release!(_W_use_dense_21225, glam_args)
            __upd_alt_21236_size_21253 = glam_size(_upd_alt_21236, 0)
            __upd_alt_21236_size_21254 = glam_size(_upd_alt_21236, 1)
            __H_slice_21077_stored_21255 = glam_dimension_size(_H_slice_21077, 0)
            __H_slice_21077_stored_21256 = glam_dimension_size(_H_slice_21077, 1)
            _upd_est_21257 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _upd_use_dense_21252 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_H_slice_21077, _W_alt_21220, _W_in_dense_21223, _upd_alt_21236, _upd_use_dense_21252, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_12b6902d424c48bdaa127c6930451af1(__H_slice_21077_stored_21255, __H_slice_21077_stored_21256, __upd_alt_21236_size_21253, __upd_alt_21236_size_21254, _H_slice_21077, _W_alt_21220, _W_in_dense_21223, _upd_alt_21236, G, H, W, bc_update, d, nS0, paths, upd, _upd_est_21257, _upd_use_dense_21252)
            __H_slice_21077_stored_21255 = glam_release!(__H_slice_21077_stored_21255, glam_args)
            __H_slice_21077_stored_21256 = glam_release!(__H_slice_21077_stored_21256, glam_args)
            __upd_alt_21236_size_21253 = glam_release!(__upd_alt_21236_size_21253, glam_args)
            __upd_alt_21236_size_21254 = glam_release!(__upd_alt_21236_size_21254, glam_args)
            _upd_est_21257 = glam_release!(_upd_est_21257, glam_args)
            if _upd_use_dense_21252[]
                _upd_alt_21236 = glam_release!(_upd_alt_21236, glam_args)
                _upd_alt_21236 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_H_slice_21077, 0), finch_size(_H_slice_21077, 1), ))
                __upd_alt_21236_nnz_count_21240 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                ___upd_alt_21236_nnz_count_21240_local_26825 = Finch.Scalar{0, Int64}(0)
                (_W_alt_21220, _W_in_dense_21223, _upd_alt_21236, G, H, W, bc_update, d, nS0, paths, upd, __upd_alt_21236_nnz_count_21240, ) = kernel_d0c44f02e08c4709b05314ecd24585e7(_H_slice_21077, G, W, _W_alt_21220, _W_in_dense_21223, H, bc_update, d, nS0, paths, upd, _upd_alt_21236, __upd_alt_21236_nnz_count_21240, ___upd_alt_21236_nnz_count_21240_local_26825, finch_size(_H_slice_21077, 0), finch_size(_H_slice_21077, 1), finch_size(G, 1))
                ___upd_alt_21236_nnz_count_21240_local_26825 = glam_release!(___upd_alt_21236_nnz_count_21240_local_26825, glam_args)
                _H_slice_21077 = glam_release!(_H_slice_21077, glam_args)
                _upd_use_dense_21252 = glam_release!(_upd_use_dense_21252, glam_args)
                __upd_alt_21236_stored_21258 = glam_nnz(_upd_alt_21236, __upd_alt_21236_nnz_count_21240, 0)
                __upd_alt_21236_stored_21259 = glam_nnz(_upd_alt_21236, __upd_alt_21236_nnz_count_21240, 1)
                __upd_alt_21236_nnz_count_21240 = glam_release!(__upd_alt_21236_nnz_count_21240, glam_args)
                __upd_alt_21236_size_21260 = glam_size(_upd_alt_21236, 0)
                __upd_alt_21236_size_21261 = glam_size(_upd_alt_21236, 1)
                _upd_use_dense_21252 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _upd_to_sparse_21262 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_W_alt_21220, _W_in_dense_21223, _upd_alt_21236, _upd_to_sparse_21262, _upd_use_dense_21252, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_73e2d598754f4428aa2c08d5b816dc1f(__upd_alt_21236_stored_21258, __upd_alt_21236_stored_21259, __upd_alt_21236_size_21260, __upd_alt_21236_size_21261, _W_alt_21220, _W_in_dense_21223, _upd_alt_21236, G, H, W, bc_update, d, nS0, paths, upd, _upd_use_dense_21252, _upd_to_sparse_21262)
                __upd_alt_21236_size_21260 = glam_release!(__upd_alt_21236_size_21260, glam_args)
                __upd_alt_21236_size_21261 = glam_release!(__upd_alt_21236_size_21261, glam_args)
                __upd_alt_21236_stored_21258 = glam_release!(__upd_alt_21236_stored_21258, glam_args)
                __upd_alt_21236_stored_21259 = glam_release!(__upd_alt_21236_stored_21259, glam_args)
                if _upd_to_sparse_21262[]
                    _upd_to_sparse_21262 = glam_release!(_upd_to_sparse_21262, glam_args)
                    upd = glam_release!(upd, glam_args)
                    upd = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_upd_alt_21236, 0), finch_size(_upd_alt_21236, 1), ))
                    (_W_alt_21220, _W_in_dense_21223, _upd_alt_21236, _upd_use_dense_21252, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_3827a358496d4b8c9e87cab80fe3beb5(_upd_alt_21236, _W_alt_21220, _W_in_dense_21223, _upd_use_dense_21252, G, H, W, bc_update, d, nS0, paths, upd, finch_size(_upd_alt_21236, 0), finch_size(_upd_alt_21236, 1))
                else
                    _upd_to_sparse_21262 = glam_release!(_upd_to_sparse_21262, glam_args)
                end
            else
                upd = glam_release!(upd, glam_args)
                upd = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_H_slice_21077, 0), finch_size(_H_slice_21077, 1), ))
                (_W_alt_21220, _W_in_dense_21223, _upd_alt_21236, _upd_use_dense_21252, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_e91eab5159624499a9524507e4d88de0(_H_slice_21077, G, W, _W_alt_21220, _W_in_dense_21223, _upd_alt_21236, _upd_use_dense_21252, H, bc_update, d, nS0, paths, upd, finch_size(_H_slice_21077, 0), finch_size(_H_slice_21077, 1), finch_size(G, 1))
                _H_slice_21077 = glam_release!(_H_slice_21077, glam_args)
            end
            _upd_in_dense_21239 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_W_alt_21220, _W_in_dense_21223, _upd_alt_21236, _upd_in_dense_21239, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_e7a2ab18436445beae53a372114a9390(_upd_use_dense_21252, _W_alt_21220, _W_in_dense_21223, _upd_alt_21236, G, H, W, bc_update, d, nS0, paths, upd, _upd_in_dense_21239)
            _upd_use_dense_21252 = glam_release!(_upd_use_dense_21252, glam_args)
        end
        if _upd_in_dense_21239[]
            (_W_alt_21220, _W_in_dense_21223, _upd_alt_21236, _upd_in_dense_21239, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_1139d01bfd6f4469b6322d8fd73c162b(bc_update, _upd_alt_21236, paths, _W_alt_21220, _W_in_dense_21223, _upd_in_dense_21239, G, H, W, d, nS0, upd, finch_size(bc_update, 0), finch_size(bc_update, 1))
        else
            (_W_alt_21220, _W_in_dense_21223, _upd_alt_21236, _upd_in_dense_21239, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_6e16dfa9715c42a992fa257a7091705b(bc_update, upd, paths, _W_alt_21220, _W_in_dense_21223, _upd_alt_21236, _upd_in_dense_21239, G, H, W, d, nS0, finch_size(bc_update, 0), finch_size(bc_update, 1))
        end
        _d_21085 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        _condition_21088 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        glam_release!(d, glam_args)
        (_W_alt_21220, _W_in_dense_21223, _condition_21088, _upd_alt_21236, _upd_in_dense_21239, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_75e01f9046174109b97a74ef1e46a198(d, _W_alt_21220, _W_in_dense_21223, _upd_alt_21236, _upd_in_dense_21239, G, H, W, bc_update, nS0, paths, upd, _d_21085, _condition_21088)
    end
    _condition_21088 = glam_release!(_condition_21088, glam_args)
    _W_alt_21220 = glam_release!(_W_alt_21220, glam_args)
    _upd_alt_21236 = glam_release!(_upd_alt_21236, glam_args)
    H = glam_release!(H, glam_args)
    W = glam_release!(W, glam_args)
    d = glam_release!(d, glam_args)
    paths = glam_release!(paths, glam_args)
    upd = glam_release!(upd, glam_args)
    if _W_in_dense_21223[]
        _W_in_dense_21223 = glam_release!(_W_in_dense_21223, glam_args)
    else
        _W_in_dense_21223 = glam_release!(_W_in_dense_21223, glam_args)
    end
    if _upd_in_dense_21239[]
        _upd_in_dense_21239 = glam_release!(_upd_in_dense_21239, glam_args)
    else
        _upd_in_dense_21239 = glam_release!(_upd_in_dense_21239, glam_args)
    end
    centrality = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(bc_update, 1), ))
    _centrality_21083 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(bc_update, 1), ))
    _nS0_local_27159 = Finch.Scalar{0, Int64}(0)
    glam_release!(centrality, glam_args)
    (centrality, ) = kernel_013bf9f15d9e4db499ccbfb560754d5a(bc_update, nS0, centrality, _centrality_21083, _nS0_local_27159, finch_size(bc_update, 0), finch_size(bc_update, 1))
    _nS0_local_27159 = glam_release!(_nS0_local_27159, glam_args)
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
