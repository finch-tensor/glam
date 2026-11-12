module Glam_bfs

using Finch

const GLAM_ARG_NAMES = ("G", "source", )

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
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), source :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_nnz_count#17 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: G, frontier, level, level_idx, nonempty, unvisited, #unvisited_nnz_count#17
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Scalar{0, Int64}(0)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v5 = Finch.Scalar{0, Int64}(0)
        v6 = Finch.Scalar{false, Bool}(false)
        v7 = Finch.Scalar{0, Int64}(0)
        v9 = 1
    Finch.@finch_kernel function kernel_fa6a7b274ff04d0ea7e5ba8d670e7d66_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v9)
        if !isequal(true,false)
            v0[identity(v1[] + 1)] <<Finch.initwrite(false)>>= true
        end
        v7 .= 0
        for v13 = 1:v9
            v2[v13] := true
            v7[] += !isequal(true,false)
        end
        v5[] := 1
        v6[] := true
        return v3,v0,v4,v5,v6,v2,v7
    end
end)

function kernel_fa6a7b274ff04d0ea7e5ba8d670e7d66(v0, v1, v2, v3, v4, v5, v6, v7, v9)
    glam_s_v1 = Finch.Scalar{0, Int64}(glam_scalar_value(v1))
    glam_s_v5 = Finch.Scalar{0, Int64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0, Int64}(glam_scalar_value(v7))
    glam_results = kernel_fa6a7b274ff04d0ea7e5ba8d670e7d66_scalars(v0, glam_s_v1, v2, v3, v4, glam_s_v5, glam_s_v6, glam_s_v7, v9)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    return map(x -> x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 1
# arguments: #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#3 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#5 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #frontier#0, #frontier_alt#3, #frontier_in_dense#5, G, frontier, level, level_idx, nonempty, unvisited
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v5 = Finch.Scalar{0, Int64}(0)
        v6 = Finch.Scalar{false, Bool}(false)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v8 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_d9eeec11ebe84ffbb439f69741bb015d_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8)
        v8[] := false
        return v0,v1,v8,v2,v3,v4,v5,v6,v7
    end
end)

function kernel_d9eeec11ebe84ffbb439f69741bb015d(v0, v1, v2, v3, v4, v5, v6, v7, v8)
    glam_s_v5 = Finch.Scalar{0, Int64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v8 = Finch.Scalar{false, Bool}(glam_scalar_value(v8))
    glam_results = kernel_d9eeec11ebe84ffbb439f69741bb015d_scalars(v0, v1, v2, v3, v4, glam_s_v5, glam_s_v6, v7, glam_s_v8)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v8, glam_s_v8)
    return map(x -> x === glam_s_v8 ? v8 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x, glam_results)
end

# block kernel 2
# arguments: #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#3 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#5 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#14 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#16 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #frontier#0, #frontier_alt#3, #frontier_in_dense#5, #unvisited_alt#14, #unvisited_in_dense#16, G, frontier, level, level_idx, nonempty, unvisited
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Scalar{false, Bool}(false)
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v7 = Finch.Scalar{0, Int64}(0)
        v8 = Finch.Scalar{false, Bool}(false)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_227da12082ad477ba8343997f0430a4b_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v10[] := true
        return v0,v1,v2,v3,v10,v4,v5,v6,v7,v8,v9
    end
end)

function kernel_227da12082ad477ba8343997f0430a4b(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v7 = Finch.Scalar{0, Int64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{false, Bool}(glam_scalar_value(v8))
    glam_s_v10 = Finch.Scalar{false, Bool}(glam_scalar_value(v10))
    glam_results = kernel_227da12082ad477ba8343997f0430a4b_scalars(v0, v1, glam_s_v2, v3, v4, v5, v6, glam_s_v7, glam_s_v8, v9, glam_s_v10)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v10, glam_s_v10)
    return map(x -> x === glam_s_v10 ? v10 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 3
# arguments: ##frontier#0_alt#50 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#3 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#5 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#14 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#16 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_in_dense#52 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#0_alt#50, ##frontier#0_in_dense#52, #frontier#0, #frontier_alt#3, #frontier_in_dense#5, #unvisited_alt#14, #unvisited_in_dense#16, G, frontier, level, level_idx, nonempty, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Scalar{false, Bool}(false)
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Scalar{false, Bool}(false)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = Finch.Scalar{false, Bool}(false)
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v12 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_13a852d63d134f7bb72867068a6bdeea_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12[] := false
        return v0,v12,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11
    end
end)

function kernel_13a852d63d134f7bb72867068a6bdeea(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12)
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{false, Bool}(glam_scalar_value(v10))
    glam_s_v12 = Finch.Scalar{false, Bool}(glam_scalar_value(v12))
    glam_results = kernel_13a852d63d134f7bb72867068a6bdeea_scalars(v0, v1, v2, glam_s_v3, v4, glam_s_v5, v6, v7, v8, glam_s_v9, glam_s_v10, v11, glam_s_v12)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v12, glam_s_v12)
    return map(x -> x === glam_s_v12 ? v12 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v5 ? v5 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 4
# arguments: level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #frontier_alt#3 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#0_alt#50 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_stored#58 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#68 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#78 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#88 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#14 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#16 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##frontier#0_alt#50, #G_stored#58, #G_stored#68, #G_stored#78, #G_stored#88, #frontier#0, #frontier_alt#3, #unvisited_alt#14, #unvisited_in_dense#16, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Scalar{0, Int64}(0)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Scalar{false, Bool}(false)
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v14 = 1
    Finch.@finch_kernel function kernel_c75016ee81e048b7b0a57b3f0492f84b_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        for v23 = 1:v14
            v0[v23] |= (v1[v23] * v2[])
        end
        return v3,v4,v5,v6,v7,v8,v1,v9,v10,v11,v12,v0,v2,v13
    end
end)

function kernel_c75016ee81e048b7b0a57b3f0492f84b(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14)
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v10 = Finch.Scalar{false, Bool}(glam_scalar_value(v10))
    glam_results = kernel_c75016ee81e048b7b0a57b3f0492f84b_scalars(v0, v1, glam_s_v2, v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, v9, glam_s_v10, v11, v12, v13, v14)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v10, glam_s_v10)
    return map(x -> x === glam_s_v10 ? v10 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 5
# arguments: #unvisited_stored#21 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#3_size#20 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#19 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#0_alt#50 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_stored#58 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#68 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#78 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#88 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#3 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#14 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_est#22 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_use_dense#18 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#0_alt#50, #G_stored#58, #G_stored#68, #G_stored#78, #G_stored#88, #frontier#0, #frontier_alt#3, #unvisited_alt#14, #unvisited_use_dense#18, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Scalar{0, Int64}(0)
        v2 = Finch.Scalar{0, Int64}(0)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v14 = Finch.Scalar{0, Int64}(0)
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v16 = Finch.Scalar{0.0, Float64}(0.0)
        v17 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_778a76bc7c6e4c5d82984737c9933943_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v16[] := min(min(v0[],max(v1[],1)),v2[])
        v17[] := (v16[] > (0.04 * v2[]))
        return v3,v4,v5,v6,v7,v8,v9,v10,v17,v11,v12,v13,v14,v15
    end
end)

function kernel_778a76bc7c6e4c5d82984737c9933943(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0, Int64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v14 = Finch.Scalar{0, Int64}(glam_scalar_value(v14))
    glam_s_v16 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v16))
    glam_s_v17 = Finch.Scalar{false, Bool}(glam_scalar_value(v17))
    glam_results = kernel_778a76bc7c6e4c5d82984737c9933943_scalars(glam_s_v0, glam_s_v1, glam_s_v2, v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, v9, v10, v11, v12, v13, glam_s_v14, v15, glam_s_v16, glam_s_v17)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v16, glam_s_v16)
    glam_scalar_store!(v17, glam_s_v17)
    return map(x -> x === glam_s_v17 ? v17 : x === glam_s_v16 ? v16 : x === glam_s_v14 ? v14 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 6
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_alt#3 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_alt#50 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_stored#58 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#68 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#78 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#88 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#14 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_nnz_count#17 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_nnz_delta#368 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##frontier#0_alt#50, #G_stored#58, #G_stored#68, #G_stored#78, #G_stored#88, #frontier#0, #frontier_alt#3, #unvisited_alt#14, G, frontier, level, level_idx, unvisited, #unvisited_nnz_count#17
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v12 = Finch.Scalar{0, Int64}(0)
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = Finch.Scalar{0, Int64}(0)
        v15 = 1
    Finch.@finch_kernel function kernel_26a7e0746cd340e9a13000fef691c352_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v14 .= 0
        for v24 = 1:v15
            v14[] += Finch.and(v0[v24],v1[v24])
        end
        v13[] += -(v14[])
        for v25 = 1:v15
            v0[v25] &= !(v1[v25])
        end
        return v2,v3,v4,v5,v6,v7,v1,v8,v9,v10,v11,v12,v0,v13
    end
end)

function kernel_26a7e0746cd340e9a13000fef691c352(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0, Int64}(glam_scalar_value(v14))
    glam_results = kernel_26a7e0746cd340e9a13000fef691c352_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, v8, v9, v10, v11, glam_s_v12, glam_s_v13, glam_s_v14, v15)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    return map(x -> x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 7
# arguments: #unvisited_stored#23 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#24 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#0_alt#50 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_stored#58 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#68 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#78 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#88 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#3 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#14 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_use_dense#18 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_to_sparse#25 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#0_alt#50, #G_stored#58, #G_stored#68, #G_stored#78, #G_stored#88, #frontier#0, #frontier_alt#3, #unvisited_alt#14, #unvisited_to_sparse#25, #unvisited_use_dense#18, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Scalar{0, Int64}(0)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v15 = Finch.Scalar{false, Bool}(false)
        v16 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_06626c0a5d3d4b198a1cf912f0cf47e0_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v15[] := (v0[] > (0.04 * v1[]))
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= !(v15[])
        return v2,v3,v4,v5,v6,v7,v8,v9,v16,v15,v10,v11,v12,v13,v14
    end
end)

function kernel_06626c0a5d3d4b198a1cf912f0cf47e0(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0, Int64}(glam_scalar_value(v1))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_s_v15 = Finch.Scalar{false, Bool}(glam_scalar_value(v15))
    glam_s_v16 = Finch.Scalar{false, Bool}(glam_scalar_value(v16))
    glam_results = kernel_06626c0a5d3d4b198a1cf912f0cf47e0_scalars(glam_s_v0, glam_s_v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, v8, v9, v10, v11, v12, glam_s_v13, v14, glam_s_v15, glam_s_v16)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v16, glam_s_v16)
    return map(x -> x === glam_s_v16 ? v16 : x === glam_s_v15 ? v15 : x === glam_s_v13 ? v13 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 8
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_alt#50 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_stored#58 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#68 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#78 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#88 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#3 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_use_dense#18 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_alt#14 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##frontier#0_alt#50, #G_stored#58, #G_stored#68, #G_stored#78, #G_stored#88, #frontier#0, #frontier_alt#3, #unvisited_alt#14, #unvisited_use_dense#18, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v8 = Finch.Scalar{false, Bool}(false)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v12 = Finch.Scalar{0, Int64}(0)
        v13 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v14 = 1
    Finch.@finch_kernel function kernel_26867bf631cc44e39460c9c53f8eefd4_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v13 .= false
        for v23 = 1:v14
            let v24 = v0[v23]
                if !isequal(v24,false)
                    v13[v23] <<Finch.initwrite(false)>>= v24
                end
            end
        end
        return v1,v2,v3,v4,v5,v6,v7,v13,v8,v9,v10,v11,v12,v0
    end
end)

function kernel_26867bf631cc44e39460c9c53f8eefd4(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14)
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v8 = Finch.Scalar{false, Bool}(glam_scalar_value(v8))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_results = kernel_26867bf631cc44e39460c9c53f8eefd4_scalars(v0, v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, v7, glam_s_v8, v9, v10, v11, glam_s_v12, v13, v14)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v12, glam_s_v12)
    return map(x -> x === glam_s_v12 ? v12 : x === glam_s_v8 ? v8 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 9
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_alt#3 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_alt#50 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_stored#58 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#68 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#78 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#88 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_use_dense#18 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_alt#14 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##frontier#0_alt#50, #G_stored#58, #G_stored#68, #G_stored#78, #G_stored#88, #frontier#0, #frontier_alt#3, #unvisited_alt#14, #unvisited_use_dense#18, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Scalar{false, Bool}(false)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v12 = Finch.Scalar{0, Int64}(0)
        v13 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v14 = 1
    Finch.@finch_kernel function kernel_93deb986e09e4f118744bb4398bd4f5a_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v13 .= false
        for v23 = 1:v14
            let v24 = v1[v23]
                let v25 = v0[v23]
                    if !isequal(Finch.and(v25,!(v24)),false)
                        v13[v23] <<Finch.initwrite(false)>>= Finch.and(v25,!(v24))
                    end
                end
            end
        end
        return v2,v3,v4,v5,v6,v7,v1,v13,v8,v9,v10,v11,v12,v0
    end
end)

function kernel_93deb986e09e4f118744bb4398bd4f5a(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v8 = Finch.Scalar{false, Bool}(glam_scalar_value(v8))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_results = kernel_93deb986e09e4f118744bb4398bd4f5a_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, glam_s_v8, v9, v10, v11, glam_s_v12, v13, v14)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v12, glam_s_v12)
    return map(x -> x === glam_s_v12 ? v12 : x === glam_s_v8 ? v8 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 10
# arguments: ##unvisited_alt#14_stored#27 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#3_size#20 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#26 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#0_alt#50 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_stored#58 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#68 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#78 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#88 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#3 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#14 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_est#28 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_use_dense#18 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#0_alt#50, #G_stored#58, #G_stored#68, #G_stored#78, #G_stored#88, #frontier#0, #frontier_alt#3, #unvisited_alt#14, #unvisited_use_dense#18, G, frontier, level, level_idx, unvisited
# reuses kernel_778a76bc7c6e4c5d82984737c9933943

# block kernel 11
# arguments: #unvisited_alt#14 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#3 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_alt#50 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_stored#58 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#68 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#78 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#88 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_nnz_count#17 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##frontier#0_alt#50, #G_stored#58, #G_stored#68, #G_stored#78, #G_stored#88, #frontier#0, #frontier_alt#3, #unvisited_alt#14, G, frontier, level, level_idx, unvisited, #unvisited_nnz_count#17
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v11 = Finch.Scalar{0, Int64}(0)
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = 1
    Finch.@finch_kernel function kernel_ff24a5657f5f4b6ca002843607b7cc39_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v12 .= false
        v13 .= 0
        for v23 = 1:v14
            let v24 = v1[v23]
                let v25 = v0[v23]
                    v12[v23] <<Finch.initwrite(false)>>= Finch.and(v25,!(v24))
                    v13[] += !isequal(Finch.and(v25,!(v24)),false)
                end
            end
        end
        return v2,v3,v4,v5,v6,v7,v1,v0,v8,v9,v10,v11,v12,v13
    end
end)

function kernel_ff24a5657f5f4b6ca002843607b7cc39(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_results = kernel_ff24a5657f5f4b6ca002843607b7cc39_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, v8, v9, v10, glam_s_v11, v12, glam_s_v13, v14)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v13, glam_s_v13)
    return map(x -> x === glam_s_v13 ? v13 : x === glam_s_v11 ? v11 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 12
# arguments: #unvisited_stored#29 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#30 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#0_alt#50 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_stored#58 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#68 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#78 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#88 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#3 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#14 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_use_dense#18 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_to_sparse#31 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#0_alt#50, #G_stored#58, #G_stored#68, #G_stored#78, #G_stored#88, #frontier#0, #frontier_alt#3, #unvisited_alt#14, #unvisited_to_sparse#31, #unvisited_use_dense#18, G, frontier, level, level_idx, unvisited
# reuses kernel_06626c0a5d3d4b198a1cf912f0cf47e0

# block kernel 13
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_alt#50 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_stored#58 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#68 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#78 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#88 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#3 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_use_dense#18 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_alt#14 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##frontier#0_alt#50, #G_stored#58, #G_stored#68, #G_stored#78, #G_stored#88, #frontier#0, #frontier_alt#3, #unvisited_alt#14, #unvisited_use_dense#18, G, frontier, level, level_idx, unvisited
# reuses kernel_26867bf631cc44e39460c9c53f8eefd4

# block kernel 14
# arguments: #unvisited_alt#14 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#3 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_alt#50 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_stored#58 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#68 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#78 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#88 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_use_dense#18 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##frontier#0_alt#50, #G_stored#58, #G_stored#68, #G_stored#78, #G_stored#88, #frontier#0, #frontier_alt#3, #unvisited_alt#14, #unvisited_use_dense#18, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Scalar{false, Bool}(false)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v12 = Finch.Scalar{0, Int64}(0)
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v14 = 1
    Finch.@finch_kernel function kernel_ade46591b88b403caf20e28c135171e8_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        for v23 = 1:v14
            v0[v23] &= !(v1[v23])
        end
        return v2,v3,v4,v5,v6,v7,v1,v0,v8,v9,v10,v11,v12,v13
    end
end)

function kernel_ade46591b88b403caf20e28c135171e8(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v8 = Finch.Scalar{false, Bool}(glam_scalar_value(v8))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_results = kernel_ade46591b88b403caf20e28c135171e8_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, glam_s_v8, v9, v10, v11, glam_s_v12, v13, v14)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v12, glam_s_v12)
    return map(x -> x === glam_s_v12 ? v12 : x === glam_s_v8 ? v8 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 15
# arguments: #unvisited_use_dense#18 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#0_alt#50 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_stored#58 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#68 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#78 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#88 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#3 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#14 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#16 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#0_alt#50, #G_stored#58, #G_stored#68, #G_stored#78, #G_stored#88, #frontier#0, #frontier_alt#3, #unvisited_alt#14, #unvisited_in_dense#16, #unvisited_use_dense#18, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Scalar{false, Bool}(false)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v12 = Finch.Scalar{0, Int64}(0)
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v14 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_a31b6695819d4eba9010631526f9a61c_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v14 .= false
        v14[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v5,v6,v7,v8,v14,v0,v9,v10,v11,v12,v13
    end
end)

function kernel_a31b6695819d4eba9010631526f9a61c(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_s_v14 = Finch.Scalar{false, Bool}(glam_scalar_value(v14))
    glam_results = kernel_a31b6695819d4eba9010631526f9a61c_scalars(glam_s_v0, v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, v7, v8, v9, v10, v11, glam_s_v12, v13, glam_s_v14)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v14, glam_s_v14)
    return map(x -> x === glam_s_v14 ? v14 : x === glam_s_v12 ? v12 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 16
# arguments: ##frontier_alt#3_size#56 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_size#57 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#58 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#59 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#0_alt#50_size#55 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#0_alt#50 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_stored#68 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#78 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#88 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#3 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#14 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#16 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_est#60 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#0_use_dense#54 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#0_alt#50, ##frontier#0_use_dense#54, #G_stored#58, #G_stored#68, #G_stored#78, #G_stored#88, #frontier#0, #frontier_alt#3, #unvisited_alt#14, #unvisited_in_dense#16, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Scalar{0, Int64}(0)
        v1 = Finch.Scalar{0, Int64}(0)
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0, Int64}(0)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = Finch.Scalar{false, Bool}(false)
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v16 = Finch.Scalar{0, Int64}(0)
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v18 = Finch.Scalar{0.0, Float64}(0.0)
        v19 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_dd71bbcfc1314d47bd2f1cd152d19ec5_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v18[] := min((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)),v4[])
        v19[] := (v18[] > (0.04 * v4[]))
        return v5,v19,v2,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17
    end
end)

function kernel_dd71bbcfc1314d47bd2f1cd152d19ec5(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19)
    glam_s_v0 = Finch.Scalar{0, Int64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0, Int64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0, Int64}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v12 = Finch.Scalar{false, Bool}(glam_scalar_value(v12))
    glam_s_v16 = Finch.Scalar{0, Int64}(glam_scalar_value(v16))
    glam_s_v18 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v18))
    glam_s_v19 = Finch.Scalar{false, Bool}(glam_scalar_value(v19))
    glam_results = kernel_dd71bbcfc1314d47bd2f1cd152d19ec5_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, v5, glam_s_v6, glam_s_v7, glam_s_v8, v9, v10, v11, glam_s_v12, v13, v14, v15, glam_s_v16, v17, glam_s_v18, glam_s_v19)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v16, glam_s_v16)
    glam_scalar_store!(v18, glam_s_v18)
    glam_scalar_store!(v19, glam_s_v19)
    return map(x -> x === glam_s_v19 ? v19 : x === glam_s_v18 ? v18 : x === glam_s_v16 ? v16 : x === glam_s_v12 ? v12 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 17
# arguments: #frontier_alt#3 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_stored#58 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#68 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#78 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#88 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#14 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#16 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#0_alt#50 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ###frontier#0_alt#50_nnz_count#53 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##frontier#0_alt#50, #G_stored#58, #G_stored#68, #G_stored#78, #G_stored#88, #frontier#0, #frontier_alt#3, #unvisited_alt#14, #unvisited_in_dense#16, G, frontier, level, level_idx, unvisited, ###frontier#0_alt#50_nnz_count#53
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Scalar{false, Bool}(false)
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v12 = Finch.Scalar{0, Int64}(0)
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v14 = Finch.Scalar{0, Int64}(0)
        v15 = 1
        v17 = 1
    Finch.@finch_kernel function kernel_ceb06052698046578f110312debc000f_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v17)
        v13 .= false
        for v24 = 1:v15
            let v25 = v0[v24]
                if !isequal(v25,false)
                    for v26 = 1:v17
                        v13[v26] |= Finch.and(Finch.and(v25,v1[v26,v24]),v2[v26])
                    end
                end
            end
        end
        v14 .= 0
        for v27 = 1:v17
            v14[] += !isequal(v13[v27],false)
        end
        return v13,v3,v4,v5,v6,v7,v0,v8,v9,v1,v10,v11,v12,v2,v14
    end
end)

function kernel_ceb06052698046578f110312debc000f(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v17)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v9 = Finch.Scalar{false, Bool}(glam_scalar_value(v9))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_s_v14 = Finch.Scalar{0, Int64}(glam_scalar_value(v14))
    glam_results = kernel_ceb06052698046578f110312debc000f_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, v8, glam_s_v9, v10, v11, glam_s_v12, v13, glam_s_v14, v15, v17)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v14, glam_s_v14)
    return map(x -> x === glam_s_v14 ? v14 : x === glam_s_v12 ? v12 : x === glam_s_v9 ? v9 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 18
# arguments: ###frontier#0_alt#50_stored#61 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#0_alt#50_size#62 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#0_alt#50 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_stored#58 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#68 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#78 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#88 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#3 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#14 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#16 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_use_dense#54 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#0_to_sparse#63 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#0_alt#50, ##frontier#0_to_sparse#63, ##frontier#0_use_dense#54, #G_stored#58, #G_stored#68, #G_stored#78, #G_stored#88, #frontier#0, #frontier_alt#3, #unvisited_alt#14, #unvisited_in_dense#16, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Scalar{0, Int64}(0)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Scalar{false, Bool}(false)
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v14 = Finch.Scalar{0, Int64}(0)
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v16 = Finch.Scalar{false, Bool}(false)
        v17 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_76c57f3a91494ccbb14dcbe1fd255a6a_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v16[] := (v0[] > (0.04 * v1[]))
        v17 .= false
        v17[] <<Finch.initwrite(false)>>= !(v16[])
        return v2,v17,v16,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

function kernel_76c57f3a91494ccbb14dcbe1fd255a6a(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0, Int64}(glam_scalar_value(v1))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v10 = Finch.Scalar{false, Bool}(glam_scalar_value(v10))
    glam_s_v14 = Finch.Scalar{0, Int64}(glam_scalar_value(v14))
    glam_s_v16 = Finch.Scalar{false, Bool}(glam_scalar_value(v16))
    glam_s_v17 = Finch.Scalar{false, Bool}(glam_scalar_value(v17))
    glam_results = kernel_76c57f3a91494ccbb14dcbe1fd255a6a_scalars(glam_s_v0, glam_s_v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, v8, v9, glam_s_v10, v11, v12, v13, glam_s_v14, v15, glam_s_v16, glam_s_v17)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v16, glam_s_v16)
    glam_scalar_store!(v17, glam_s_v17)
    return map(x -> x === glam_s_v17 ? v17 : x === glam_s_v16 ? v16 : x === glam_s_v14 ? v14 : x === glam_s_v10 ? v10 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 19
# arguments: ##frontier#0_alt#50 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_use_dense#54 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#58 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#68 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#78 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#88 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#3 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#14 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#16 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##frontier#0_alt#50, ##frontier#0_use_dense#54, #G_stored#58, #G_stored#68, #G_stored#78, #G_stored#88, #frontier#0, #frontier_alt#3, #unvisited_alt#14, #unvisited_in_dense#16, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Scalar{false, Bool}(false)
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Scalar{false, Bool}(false)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v12 = Finch.Scalar{0, Int64}(0)
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = 1
    Finch.@finch_kernel function kernel_7f5553e5d2854af5b8397998296cb5c0_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v14 .= false
        for v24 = 1:v15
            let v25 = v0[v24]
                if !isequal(v25,false)
                    v14[v24] <<Finch.initwrite(false)>>= v25
                end
            end
        end
        return v0,v1,v2,v3,v4,v5,v14,v6,v7,v8,v9,v10,v11,v12,v13
    end
end)

function kernel_7f5553e5d2854af5b8397998296cb5c0(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15)
    glam_s_v1 = Finch.Scalar{false, Bool}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v8 = Finch.Scalar{false, Bool}(glam_scalar_value(v8))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_results = kernel_7f5553e5d2854af5b8397998296cb5c0_scalars(v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, v7, glam_s_v8, v9, v10, v11, glam_s_v12, v13, v14, v15)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v12, glam_s_v12)
    return map(x -> x === glam_s_v12 ? v12 : x === glam_s_v8 ? v8 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 20
# arguments: #frontier_alt#3 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_alt#50 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_use_dense#54 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#58 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#68 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#78 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#88 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_alt#14 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#16 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##frontier#0_alt#50, ##frontier#0_use_dense#54, #G_stored#58, #G_stored#68, #G_stored#78, #G_stored#88, #frontier#0, #frontier_alt#3, #unvisited_alt#14, #unvisited_in_dense#16, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v4 = Finch.Scalar{false, Bool}(false)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Scalar{false, Bool}(false)
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = 1
        v17 = 1
    Finch.@finch_kernel function kernel_2a327a9ec4d64e5aaba7cec84b650996_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v17)
        v14 .= false
        for v24 = 1:v15
            let v25 = v0[v24]
                if !isequal(v25,false)
                    for v26 = 1:v17
                        let v27 = v2[v26]
                            let v28 = v1[v26,v24]
                                if !isequal(Finch.and(Finch.and(v25,v28),v27),false)
                                    v14[v26] |= Finch.and(Finch.and(v25,v28),v27)
                                end
                            end
                        end
                    end
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v14,v0,v9,v10,v1,v11,v12,v13,v2
    end
end)

function kernel_2a327a9ec4d64e5aaba7cec84b650996(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v17)
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v10 = Finch.Scalar{false, Bool}(glam_scalar_value(v10))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_results = kernel_2a327a9ec4d64e5aaba7cec84b650996_scalars(v0, v1, v2, v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, v9, glam_s_v10, v11, v12, glam_s_v13, v14, v15, v17)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v13, glam_s_v13)
    return map(x -> x === glam_s_v13 ? v13 : x === glam_s_v10 ? v10 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 21
# arguments: ##frontier#0_use_dense#54 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#0_alt#50 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_stored#58 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#68 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#78 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#88 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#3 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#14 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#16 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_in_dense#52 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#0_alt#50, ##frontier#0_in_dense#52, #G_stored#58, #G_stored#68, #G_stored#78, #G_stored#88, #frontier#0, #frontier_alt#3, #unvisited_alt#14, #unvisited_in_dense#16, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Scalar{false, Bool}(false)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Scalar{false, Bool}(false)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v15 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_d2e2dcd9a19440d0a998b90846e1429f_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v15 .= false
        v15[] <<Finch.initwrite(false)>>= v0[]
        return v1,v15,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14
    end
end)

function kernel_d2e2dcd9a19440d0a998b90846e1429f(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v9 = Finch.Scalar{false, Bool}(glam_scalar_value(v9))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_s_v15 = Finch.Scalar{false, Bool}(glam_scalar_value(v15))
    glam_results = kernel_d2e2dcd9a19440d0a998b90846e1429f_scalars(glam_s_v0, v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, v7, v8, glam_s_v9, v10, v11, v12, glam_s_v13, v14, glam_s_v15)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v15, glam_s_v15)
    return map(x -> x === glam_s_v15 ? v15 : x === glam_s_v13 ? v13 : x === glam_s_v9 ? v9 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 22
# arguments: ##frontier_alt#3_size#66 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_size#67 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#68 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##unvisited_alt#14_stored#69 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#0_alt#50_size#65 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#0_alt#50 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_stored#58 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#78 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#88 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#3 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#14 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#16 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_est#70 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#0_use_dense#64 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#0_alt#50, ##frontier#0_use_dense#64, #G_stored#58, #G_stored#68, #G_stored#78, #G_stored#88, #frontier#0, #frontier_alt#3, #unvisited_alt#14, #unvisited_in_dense#16, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Scalar{0, Int64}(0)
        v1 = Finch.Scalar{0, Int64}(0)
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0, Int64}(0)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = Finch.Scalar{false, Bool}(false)
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v16 = Finch.Scalar{0, Int64}(0)
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v18 = Finch.Scalar{0.0, Float64}(0.0)
        v19 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_3fbe09cb0c0f46ec93604bf2753151a7_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v18[] := min((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)),v4[])
        v19[] := (v18[] > (0.04 * v4[]))
        return v5,v19,v6,v2,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17
    end
end)

function kernel_3fbe09cb0c0f46ec93604bf2753151a7(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19)
    glam_s_v0 = Finch.Scalar{0, Int64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0, Int64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0, Int64}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v12 = Finch.Scalar{false, Bool}(glam_scalar_value(v12))
    glam_s_v16 = Finch.Scalar{0, Int64}(glam_scalar_value(v16))
    glam_s_v18 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v18))
    glam_s_v19 = Finch.Scalar{false, Bool}(glam_scalar_value(v19))
    glam_results = kernel_3fbe09cb0c0f46ec93604bf2753151a7_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, v5, glam_s_v6, glam_s_v7, glam_s_v8, v9, v10, v11, glam_s_v12, v13, v14, v15, glam_s_v16, v17, glam_s_v18, glam_s_v19)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v16, glam_s_v16)
    glam_scalar_store!(v18, glam_s_v18)
    glam_scalar_store!(v19, glam_s_v19)
    return map(x -> x === glam_s_v19 ? v19 : x === glam_s_v18 ? v18 : x === glam_s_v16 ? v16 : x === glam_s_v12 ? v12 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 23
# arguments: #frontier_alt#3 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#14 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_stored#58 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#68 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#78 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#88 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#16 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_alt#50 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ###frontier#0_alt#50_nnz_count#53 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##frontier#0_alt#50, #G_stored#58, #G_stored#68, #G_stored#78, #G_stored#88, #frontier#0, #frontier_alt#3, #unvisited_alt#14, #unvisited_in_dense#16, G, frontier, level, level_idx, unvisited, ###frontier#0_alt#50_nnz_count#53
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Scalar{false, Bool}(false)
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v11 = Finch.Scalar{0, Int64}(0)
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v14 = Finch.Scalar{0, Int64}(0)
        v15 = 1
        v17 = 1
    Finch.@finch_kernel function kernel_d3d34c1705f045cc9a915a3ec98c58df_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v17)
        v13 .= false
        for v24 = 1:v15
            let v25 = v0[v24]
                if !isequal(v25,false)
                    for v26 = 1:v17
                        v13[v26] |= Finch.and(Finch.and(v25,v1[v26,v24]),v2[Finch.follow(v26)])
                    end
                end
            end
        end
        v14 .= 0
        for v27 = 1:v17
            v14[] += !isequal(v13[v27],false)
        end
        return v13,v3,v4,v5,v6,v7,v0,v2,v8,v1,v9,v10,v11,v12,v14
    end
end)

function kernel_d3d34c1705f045cc9a915a3ec98c58df(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v17)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v8 = Finch.Scalar{false, Bool}(glam_scalar_value(v8))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_s_v14 = Finch.Scalar{0, Int64}(glam_scalar_value(v14))
    glam_results = kernel_d3d34c1705f045cc9a915a3ec98c58df_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, glam_s_v8, v9, v10, glam_s_v11, v12, v13, glam_s_v14, v15, v17)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v14, glam_s_v14)
    return map(x -> x === glam_s_v14 ? v14 : x === glam_s_v11 ? v11 : x === glam_s_v8 ? v8 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 24
# arguments: ###frontier#0_alt#50_stored#71 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#0_alt#50_size#72 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#0_alt#50 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_stored#58 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#68 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#78 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#88 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#3 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#14 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#16 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_use_dense#64 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#0_to_sparse#73 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#0_alt#50, ##frontier#0_to_sparse#73, ##frontier#0_use_dense#64, #G_stored#58, #G_stored#68, #G_stored#78, #G_stored#88, #frontier#0, #frontier_alt#3, #unvisited_alt#14, #unvisited_in_dense#16, G, frontier, level, level_idx, unvisited
# reuses kernel_76c57f3a91494ccbb14dcbe1fd255a6a

# block kernel 25
# arguments: ##frontier#0_alt#50 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_use_dense#64 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#58 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#68 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#78 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#88 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#3 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#14 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#16 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##frontier#0_alt#50, ##frontier#0_use_dense#64, #G_stored#58, #G_stored#68, #G_stored#78, #G_stored#88, #frontier#0, #frontier_alt#3, #unvisited_alt#14, #unvisited_in_dense#16, G, frontier, level, level_idx, unvisited
# reuses kernel_7f5553e5d2854af5b8397998296cb5c0

# block kernel 26
# arguments: #frontier_alt#3 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#14 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#0_alt#50 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_use_dense#64 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#58 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#68 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#78 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#88 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_in_dense#16 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##frontier#0_alt#50, ##frontier#0_use_dense#64, #G_stored#58, #G_stored#68, #G_stored#78, #G_stored#88, #frontier#0, #frontier_alt#3, #unvisited_alt#14, #unvisited_in_dense#16, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v4 = Finch.Scalar{false, Bool}(false)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{false, Bool}(false)
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v12 = Finch.Scalar{0, Int64}(0)
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = 1
        v17 = 1
    Finch.@finch_kernel function kernel_13fbdf504fbf47229f2352bc3fd7549a_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v17)
        v14 .= false
        for v24 = 1:v15
            let v25 = v0[v24]
                if !isequal(v25,false)
                    for v26 = 1:v17
                        let v27 = v2[Finch.follow(v26)]
                            let v28 = v1[v26,v24]
                                if !isequal(Finch.and(Finch.and(v25,v28),v27),false)
                                    v14[v26] |= Finch.and(Finch.and(v25,v28),v27)
                                end
                            end
                        end
                    end
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v14,v0,v2,v9,v1,v10,v11,v12,v13
    end
end)

function kernel_13fbdf504fbf47229f2352bc3fd7549a(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v17)
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{false, Bool}(glam_scalar_value(v9))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_results = kernel_13fbdf504fbf47229f2352bc3fd7549a_scalars(v0, v1, v2, v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, v10, v11, glam_s_v12, v13, v14, v15, v17)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v12, glam_s_v12)
    return map(x -> x === glam_s_v12 ? v12 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 27
# arguments: ##frontier#0_use_dense#64 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#0_alt#50 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_stored#58 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#68 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#78 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#88 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#3 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#14 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#16 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_in_dense#52 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#0_alt#50, ##frontier#0_in_dense#52, #G_stored#58, #G_stored#68, #G_stored#78, #G_stored#88, #frontier#0, #frontier_alt#3, #unvisited_alt#14, #unvisited_in_dense#16, G, frontier, level, level_idx, unvisited
# reuses kernel_d2e2dcd9a19440d0a998b90846e1429f

# block kernel 28
# arguments: level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#0_alt#50 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_stored#58 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#68 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#78 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#88 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#3 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#14 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#16 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##frontier#0_alt#50, #G_stored#58, #G_stored#68, #G_stored#78, #G_stored#88, #frontier#0, #frontier_alt#3, #unvisited_alt#14, #unvisited_in_dense#16, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Scalar{0, Int64}(0)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Scalar{false, Bool}(false)
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v14 = 1
    Finch.@finch_kernel function kernel_9971a029d7784964862168b525da9253_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        for v23 = 1:v14
            v0[v23] |= (v1[v23] * v2[])
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v1,v0,v2,v13
    end
end)

function kernel_9971a029d7784964862168b525da9253(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14)
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_results = kernel_9971a029d7784964862168b525da9253_scalars(v0, v1, glam_s_v2, v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, v9, v10, glam_s_v11, v12, v13, v14)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v11, glam_s_v11)
    return map(x -> x === glam_s_v11 ? v11 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 29
# arguments: #frontier_size#34 :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_stored#35 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#0_alt#50 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_stored#58 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#68 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#78 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#88 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#3 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#14 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_size#33 :: FiberTensorFType(ElementLevelFType(fv=0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_negated#36 :: FiberTensorFType(ElementLevelFType(fv=0.0))
# produces: ##frontier#0_alt#50, #G_stored#58, #G_stored#68, #G_stored#78, #G_stored#88, #frontier#0, #frontier_alt#3, #frontier_negated#36, #unvisited_alt#14, #unvisited_size#33, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Scalar{0, Int64}(0)
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v14 = Finch.Scalar{0, Int64}(0)
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v16 = Finch.Scalar{0.0, Float64}(0.0)
    Finch.@finch_kernel function kernel_9e2954eec7e74aacbfdeacd87d1bdc43_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v16[] := (v0[] - v1[])
        return v2,v3,v4,v5,v6,v7,v8,v16,v9,v10,v11,v12,v13,v14,v15
    end
end)

function kernel_9e2954eec7e74aacbfdeacd87d1bdc43(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16)
    glam_s_v0 = Finch.Scalar{0, Int64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v14 = Finch.Scalar{0, Int64}(glam_scalar_value(v14))
    glam_s_v16 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v16))
    glam_results = kernel_9e2954eec7e74aacbfdeacd87d1bdc43_scalars(glam_s_v0, glam_s_v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, v8, v9, glam_s_v10, v11, v12, v13, glam_s_v14, v15, glam_s_v16)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v16, glam_s_v16)
    return map(x -> x === glam_s_v16 ? v16 : x === glam_s_v14 ? v14 : x === glam_s_v10 ? v10 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 30
# arguments: #unvisited_stored#37 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_negated#36 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#33 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#0_alt#50 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_stored#58 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#68 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#78 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#88 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#3 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#14 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_est#38 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_use_dense#32 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#0_alt#50, #G_stored#58, #G_stored#68, #G_stored#78, #G_stored#88, #frontier#0, #frontier_alt#3, #unvisited_alt#14, #unvisited_use_dense#32, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Scalar{0, Int64}(0)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v14 = Finch.Scalar{0, Int64}(0)
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v16 = Finch.Scalar{0.0, Float64}(0.0)
        v17 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_9b91647364ba421e8fed5ec4b74bebee_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v16[] := min(min(v0[],max(v1[],1)),v2[])
        v17[] := (v16[] > (0.04 * v2[]))
        return v3,v4,v5,v6,v7,v8,v9,v10,v17,v11,v12,v13,v14,v15
    end
end)

function kernel_9b91647364ba421e8fed5ec4b74bebee(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v14 = Finch.Scalar{0, Int64}(glam_scalar_value(v14))
    glam_s_v16 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v16))
    glam_s_v17 = Finch.Scalar{false, Bool}(glam_scalar_value(v17))
    glam_results = kernel_9b91647364ba421e8fed5ec4b74bebee_scalars(glam_s_v0, glam_s_v1, glam_s_v2, v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, v9, v10, v11, v12, v13, glam_s_v14, v15, glam_s_v16, glam_s_v17)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v16, glam_s_v16)
    glam_scalar_store!(v17, glam_s_v17)
    return map(x -> x === glam_s_v17 ? v17 : x === glam_s_v16 ? v16 : x === glam_s_v14 ? v14 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 31
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#0_alt#50 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_stored#58 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#68 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#78 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#88 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#3 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#14 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_nnz_count#17 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_nnz_delta#1374 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##frontier#0_alt#50, #G_stored#58, #G_stored#68, #G_stored#78, #G_stored#88, #frontier#0, #frontier_alt#3, #unvisited_alt#14, G, frontier, level, level_idx, unvisited, #unvisited_nnz_count#17
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v12 = Finch.Scalar{0, Int64}(0)
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = Finch.Scalar{0, Int64}(0)
        v15 = 1
    Finch.@finch_kernel function kernel_c0cba07b51714688984a506552382868_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v14 .= 0
        for v24 = 1:v15
            v14[] += Finch.and(v0[v24],v1[v24])
        end
        v13[] += -(v14[])
        for v25 = 1:v15
            v0[v25] &= !(v1[v25])
        end
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v1,v11,v12,v0,v13
    end
end)

function kernel_c0cba07b51714688984a506552382868(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0, Int64}(glam_scalar_value(v14))
    glam_results = kernel_c0cba07b51714688984a506552382868_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, v8, v9, v10, v11, glam_s_v12, glam_s_v13, glam_s_v14, v15)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    return map(x -> x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 32
# arguments: #unvisited_stored#39 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#40 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#0_alt#50 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_stored#58 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#68 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#78 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#88 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#3 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#14 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_use_dense#32 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_to_sparse#41 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#0_alt#50, #G_stored#58, #G_stored#68, #G_stored#78, #G_stored#88, #frontier#0, #frontier_alt#3, #unvisited_alt#14, #unvisited_to_sparse#41, #unvisited_use_dense#32, G, frontier, level, level_idx, unvisited
# reuses kernel_06626c0a5d3d4b198a1cf912f0cf47e0

# block kernel 33
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_alt#50 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_stored#58 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#68 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#78 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#88 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#3 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_use_dense#32 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_alt#14 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##frontier#0_alt#50, #G_stored#58, #G_stored#68, #G_stored#78, #G_stored#88, #frontier#0, #frontier_alt#3, #unvisited_alt#14, #unvisited_use_dense#32, G, frontier, level, level_idx, unvisited
# reuses kernel_26867bf631cc44e39460c9c53f8eefd4

# block kernel 34
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#0_alt#50 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_stored#58 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#68 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#78 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#88 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#3 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_use_dense#32 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_alt#14 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##frontier#0_alt#50, #G_stored#58, #G_stored#68, #G_stored#78, #G_stored#88, #frontier#0, #frontier_alt#3, #unvisited_alt#14, #unvisited_use_dense#32, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v9 = Finch.Scalar{false, Bool}(false)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v12 = Finch.Scalar{0, Int64}(0)
        v13 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v14 = 1
    Finch.@finch_kernel function kernel_02e2f50b24b5484da3ba0fb7624a0769_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v13 .= false
        for v23 = 1:v14
            let v24 = v1[v23]
                let v25 = v0[v23]
                    if !isequal(Finch.and(v25,!(v24)),false)
                        v13[v23] <<Finch.initwrite(false)>>= Finch.and(v25,!(v24))
                    end
                end
            end
        end
        return v2,v3,v4,v5,v6,v7,v8,v13,v9,v10,v1,v11,v12,v0
    end
end)

function kernel_02e2f50b24b5484da3ba0fb7624a0769(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v9 = Finch.Scalar{false, Bool}(glam_scalar_value(v9))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_results = kernel_02e2f50b24b5484da3ba0fb7624a0769_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, v8, glam_s_v9, v10, v11, glam_s_v12, v13, v14)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v12, glam_s_v12)
    return map(x -> x === glam_s_v12 ? v12 : x === glam_s_v9 ? v9 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 35
# arguments: #frontier_size#34 :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_stored#35 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#0_alt#50 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_stored#58 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#68 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#78 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#88 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#3 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#14 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_size#42 :: FiberTensorFType(ElementLevelFType(fv=0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_negated#43 :: FiberTensorFType(ElementLevelFType(fv=0.0))
# produces: ##frontier#0_alt#50, #G_stored#58, #G_stored#68, #G_stored#78, #G_stored#88, #frontier#0, #frontier_alt#3, #frontier_negated#43, #unvisited_alt#14, #unvisited_size#42, G, frontier, level, level_idx, unvisited
# reuses kernel_9e2954eec7e74aacbfdeacd87d1bdc43

# block kernel 36
# arguments: ##unvisited_alt#14_stored#44 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_negated#43 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#42 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#0_alt#50 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_stored#58 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#68 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#78 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#88 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#3 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#14 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_est#45 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_use_dense#32 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#0_alt#50, #G_stored#58, #G_stored#68, #G_stored#78, #G_stored#88, #frontier#0, #frontier_alt#3, #unvisited_alt#14, #unvisited_use_dense#32, G, frontier, level, level_idx, unvisited
# reuses kernel_9b91647364ba421e8fed5ec4b74bebee

# block kernel 37
# arguments: #unvisited_alt#14 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#0_alt#50 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_stored#58 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#68 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#78 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#88 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#3 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_nnz_count#17 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##frontier#0_alt#50, #G_stored#58, #G_stored#68, #G_stored#78, #G_stored#88, #frontier#0, #frontier_alt#3, #unvisited_alt#14, G, frontier, level, level_idx, unvisited, #unvisited_nnz_count#17
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v11 = Finch.Scalar{0, Int64}(0)
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = 1
    Finch.@finch_kernel function kernel_7cb5f6b587ac4b848aa94b5abdcb0f36_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v12 .= false
        v13 .= 0
        for v23 = 1:v14
            let v24 = v1[v23]
                let v25 = v0[v23]
                    v12[v23] <<Finch.initwrite(false)>>= Finch.and(v25,!(v24))
                    v13[] += !isequal(Finch.and(v25,!(v24)),false)
                end
            end
        end
        return v2,v3,v4,v5,v6,v7,v8,v0,v9,v1,v10,v11,v12,v13
    end
end)

function kernel_7cb5f6b587ac4b848aa94b5abdcb0f36(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_results = kernel_7cb5f6b587ac4b848aa94b5abdcb0f36_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, v8, v9, v10, glam_s_v11, v12, glam_s_v13, v14)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v13, glam_s_v13)
    return map(x -> x === glam_s_v13 ? v13 : x === glam_s_v11 ? v11 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 38
# arguments: #unvisited_stored#46 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#47 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#0_alt#50 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_stored#58 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#68 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#78 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#88 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#3 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#14 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_use_dense#32 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_to_sparse#48 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#0_alt#50, #G_stored#58, #G_stored#68, #G_stored#78, #G_stored#88, #frontier#0, #frontier_alt#3, #unvisited_alt#14, #unvisited_to_sparse#48, #unvisited_use_dense#32, G, frontier, level, level_idx, unvisited
# reuses kernel_06626c0a5d3d4b198a1cf912f0cf47e0

# block kernel 39
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_alt#50 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_stored#58 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#68 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#78 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#88 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#3 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_use_dense#32 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_alt#14 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##frontier#0_alt#50, #G_stored#58, #G_stored#68, #G_stored#78, #G_stored#88, #frontier#0, #frontier_alt#3, #unvisited_alt#14, #unvisited_use_dense#32, G, frontier, level, level_idx, unvisited
# reuses kernel_26867bf631cc44e39460c9c53f8eefd4

# block kernel 40
# arguments: #unvisited_alt#14 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#0_alt#50 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_stored#58 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#68 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#78 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#88 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#3 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_use_dense#32 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##frontier#0_alt#50, #G_stored#58, #G_stored#68, #G_stored#78, #G_stored#88, #frontier#0, #frontier_alt#3, #unvisited_alt#14, #unvisited_use_dense#32, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v9 = Finch.Scalar{false, Bool}(false)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v12 = Finch.Scalar{0, Int64}(0)
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v14 = 1
    Finch.@finch_kernel function kernel_7394a9c3a927457b99061204e41a9fce_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        for v23 = 1:v14
            v0[v23] &= !(v1[v23])
        end
        return v2,v3,v4,v5,v6,v7,v8,v0,v9,v10,v1,v11,v12,v13
    end
end)

function kernel_7394a9c3a927457b99061204e41a9fce(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v9 = Finch.Scalar{false, Bool}(glam_scalar_value(v9))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_results = kernel_7394a9c3a927457b99061204e41a9fce_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, v8, glam_s_v9, v10, v11, glam_s_v12, v13, v14)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v12, glam_s_v12)
    return map(x -> x === glam_s_v12 ? v12 : x === glam_s_v9 ? v9 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 41
# arguments: #unvisited_use_dense#32 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#0_alt#50 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_stored#58 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#68 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#78 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#88 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#3 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#14 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#16 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#0_alt#50, #G_stored#58, #G_stored#68, #G_stored#78, #G_stored#88, #frontier#0, #frontier_alt#3, #unvisited_alt#14, #unvisited_in_dense#16, #unvisited_use_dense#32, G, frontier, level, level_idx, unvisited
# reuses kernel_a31b6695819d4eba9010631526f9a61c

# block kernel 42
# arguments: #frontier_stored#76 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_size#77 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#78 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#79 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#0_alt#50_size#75 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#0_alt#50 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_stored#58 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#68 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#88 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#3 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#14 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#16 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_est#80 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#0_use_dense#74 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#0_alt#50, ##frontier#0_use_dense#74, #G_stored#58, #G_stored#68, #G_stored#78, #G_stored#88, #frontier#0, #frontier_alt#3, #unvisited_alt#14, #unvisited_in_dense#16, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Scalar{0, Int64}(0)
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0, Int64}(0)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = Finch.Scalar{false, Bool}(false)
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v16 = Finch.Scalar{0, Int64}(0)
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v18 = Finch.Scalar{0.0, Float64}(0.0)
        v19 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_7d36c5ec684b431e812ca9d2eaee784c_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v18[] := min((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)),v4[])
        v19[] := (v18[] > (0.04 * v4[]))
        return v5,v19,v6,v7,v2,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17
    end
end)

function kernel_7d36c5ec684b431e812ca9d2eaee784c(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0, Int64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0, Int64}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v12 = Finch.Scalar{false, Bool}(glam_scalar_value(v12))
    glam_s_v16 = Finch.Scalar{0, Int64}(glam_scalar_value(v16))
    glam_s_v18 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v18))
    glam_s_v19 = Finch.Scalar{false, Bool}(glam_scalar_value(v19))
    glam_results = kernel_7d36c5ec684b431e812ca9d2eaee784c_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, v5, glam_s_v6, glam_s_v7, glam_s_v8, v9, v10, v11, glam_s_v12, v13, v14, v15, glam_s_v16, v17, glam_s_v18, glam_s_v19)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v16, glam_s_v16)
    glam_scalar_store!(v18, glam_s_v18)
    glam_scalar_store!(v19, glam_s_v19)
    return map(x -> x === glam_s_v19 ? v19 : x === glam_s_v18 ? v18 : x === glam_s_v16 ? v16 : x === glam_s_v12 ? v12 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 43
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_stored#58 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#68 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#78 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#88 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#3 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#14 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#16 :: FiberTensorFType(ElementLevelFType(fv=False)), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#0_alt#50 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ###frontier#0_alt#50_nnz_count#53 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##frontier#0_alt#50, #G_stored#58, #G_stored#68, #G_stored#78, #G_stored#88, #frontier#0, #frontier_alt#3, #unvisited_alt#14, #unvisited_in_dense#16, G, frontier, level, level_idx, unvisited, ###frontier#0_alt#50_nnz_count#53
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Scalar{false, Bool}(false)
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v12 = Finch.Scalar{0, Int64}(0)
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v14 = Finch.Scalar{0, Int64}(0)
        v15 = 1
        v17 = 1
    Finch.@finch_kernel function kernel_9c37ff37a69441f8a4b9d29b02a1ec8c_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v17)
        v13 .= false
        for v24 = 1:v15
            let v25 = v0[v24]
                if !isequal(v25,false)
                    for v26 = 1:v17
                        v13[v26] |= Finch.and(Finch.and(v25,v1[v26,v24]),v2[v26])
                    end
                end
            end
        end
        v14 .= 0
        for v27 = 1:v17
            v14[] += !isequal(v13[v27],false)
        end
        return v13,v3,v4,v5,v6,v7,v8,v9,v10,v1,v0,v11,v12,v2,v14
    end
end)

function kernel_9c37ff37a69441f8a4b9d29b02a1ec8c(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v17)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v10 = Finch.Scalar{false, Bool}(glam_scalar_value(v10))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_s_v14 = Finch.Scalar{0, Int64}(glam_scalar_value(v14))
    glam_results = kernel_9c37ff37a69441f8a4b9d29b02a1ec8c_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, v8, v9, glam_s_v10, v11, glam_s_v12, v13, glam_s_v14, v15, v17)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v14, glam_s_v14)
    return map(x -> x === glam_s_v14 ? v14 : x === glam_s_v12 ? v12 : x === glam_s_v10 ? v10 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 44
# arguments: ###frontier#0_alt#50_stored#81 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#0_alt#50_size#82 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#0_alt#50 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_stored#58 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#68 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#78 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#88 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#3 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#14 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#16 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_use_dense#74 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#0_to_sparse#83 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#0_alt#50, ##frontier#0_to_sparse#83, ##frontier#0_use_dense#74, #G_stored#58, #G_stored#68, #G_stored#78, #G_stored#88, #frontier#0, #frontier_alt#3, #unvisited_alt#14, #unvisited_in_dense#16, G, frontier, level, level_idx, unvisited
# reuses kernel_76c57f3a91494ccbb14dcbe1fd255a6a

# block kernel 45
# arguments: ##frontier#0_alt#50 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_use_dense#74 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#58 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#68 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#78 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#88 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#3 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#14 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#16 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##frontier#0_alt#50, ##frontier#0_use_dense#74, #G_stored#58, #G_stored#68, #G_stored#78, #G_stored#88, #frontier#0, #frontier_alt#3, #unvisited_alt#14, #unvisited_in_dense#16, G, frontier, level, level_idx, unvisited
# reuses kernel_7f5553e5d2854af5b8397998296cb5c0

# block kernel 46
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_alt#50 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_use_dense#74 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#58 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#68 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#78 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#88 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#3 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#14 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#16 :: FiberTensorFType(ElementLevelFType(fv=False)), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##frontier#0_alt#50, ##frontier#0_use_dense#74, #G_stored#58, #G_stored#68, #G_stored#78, #G_stored#88, #frontier#0, #frontier_alt#3, #unvisited_alt#14, #unvisited_in_dense#16, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v4 = Finch.Scalar{false, Bool}(false)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Scalar{false, Bool}(false)
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = 1
        v17 = 1
    Finch.@finch_kernel function kernel_e59c70a0377a4e0ca794a8bb5b23e0ee_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v17)
        v14 .= false
        for v24 = 1:v15
            let v25 = v0[v24]
                if !isequal(v25,false)
                    for v26 = 1:v17
                        let v27 = v2[v26]
                            let v28 = v1[v26,v24]
                                if !isequal(Finch.and(Finch.and(v25,v28),v27),false)
                                    v14[v26] |= Finch.and(Finch.and(v25,v28),v27)
                                end
                            end
                        end
                    end
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v14,v9,v10,v11,v1,v0,v12,v13,v2
    end
end)

function kernel_e59c70a0377a4e0ca794a8bb5b23e0ee(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v17)
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_results = kernel_e59c70a0377a4e0ca794a8bb5b23e0ee_scalars(v0, v1, v2, v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, v9, v10, glam_s_v11, v12, glam_s_v13, v14, v15, v17)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v13, glam_s_v13)
    return map(x -> x === glam_s_v13 ? v13 : x === glam_s_v11 ? v11 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 47
# arguments: ##frontier#0_use_dense#74 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#0_alt#50 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_stored#58 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#68 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#78 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#88 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#3 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#14 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#16 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_in_dense#52 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#0_alt#50, ##frontier#0_in_dense#52, #G_stored#58, #G_stored#68, #G_stored#78, #G_stored#88, #frontier#0, #frontier_alt#3, #unvisited_alt#14, #unvisited_in_dense#16, G, frontier, level, level_idx, unvisited
# reuses kernel_d2e2dcd9a19440d0a998b90846e1429f

# block kernel 48
# arguments: #frontier_stored#86 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_size#87 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#88 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##unvisited_alt#14_stored#89 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#0_alt#50_size#85 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#0_alt#50 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_stored#58 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#68 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#78 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#3 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#14 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#16 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_est#90 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#0_use_dense#84 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#0_alt#50, ##frontier#0_use_dense#84, #G_stored#58, #G_stored#68, #G_stored#78, #G_stored#88, #frontier#0, #frontier_alt#3, #unvisited_alt#14, #unvisited_in_dense#16, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Scalar{0, Int64}(0)
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0, Int64}(0)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = Finch.Scalar{false, Bool}(false)
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v16 = Finch.Scalar{0, Int64}(0)
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v18 = Finch.Scalar{0.0, Float64}(0.0)
        v19 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_4ab2f7df7a404ffda53c30ad11310c74_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v18[] := min((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)),v4[])
        v19[] := (v18[] > (0.04 * v4[]))
        return v5,v19,v6,v7,v8,v2,v9,v10,v11,v12,v13,v14,v15,v16,v17
    end
end)

function kernel_4ab2f7df7a404ffda53c30ad11310c74(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0, Int64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0, Int64}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v12 = Finch.Scalar{false, Bool}(glam_scalar_value(v12))
    glam_s_v16 = Finch.Scalar{0, Int64}(glam_scalar_value(v16))
    glam_s_v18 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v18))
    glam_s_v19 = Finch.Scalar{false, Bool}(glam_scalar_value(v19))
    glam_results = kernel_4ab2f7df7a404ffda53c30ad11310c74_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, v5, glam_s_v6, glam_s_v7, glam_s_v8, v9, v10, v11, glam_s_v12, v13, v14, v15, glam_s_v16, v17, glam_s_v18, glam_s_v19)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v16, glam_s_v16)
    glam_scalar_store!(v18, glam_s_v18)
    glam_scalar_store!(v19, glam_s_v19)
    return map(x -> x === glam_s_v19 ? v19 : x === glam_s_v18 ? v18 : x === glam_s_v16 ? v16 : x === glam_s_v12 ? v12 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 49
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#14 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_stored#58 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#68 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#78 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#88 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#3 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#16 :: FiberTensorFType(ElementLevelFType(fv=False)), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_alt#50 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ###frontier#0_alt#50_nnz_count#53 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##frontier#0_alt#50, #G_stored#58, #G_stored#68, #G_stored#78, #G_stored#88, #frontier#0, #frontier_alt#3, #unvisited_alt#14, #unvisited_in_dense#16, G, frontier, level, level_idx, unvisited, ###frontier#0_alt#50_nnz_count#53
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v9 = Finch.Scalar{false, Bool}(false)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v11 = Finch.Scalar{0, Int64}(0)
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v14 = Finch.Scalar{0, Int64}(0)
        v15 = 1
        v17 = 1
    Finch.@finch_kernel function kernel_23f51730e55442429eff9dd4b2f5e85e_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v17)
        v13 .= false
        for v24 = 1:v15
            let v25 = v0[v24]
                if !isequal(v25,false)
                    for v26 = 1:v17
                        v13[v26] |= Finch.and(Finch.and(v25,v1[v26,v24]),v2[Finch.follow(v26)])
                    end
                end
            end
        end
        v14 .= 0
        for v27 = 1:v17
            v14[] += !isequal(v13[v27],false)
        end
        return v13,v3,v4,v5,v6,v7,v8,v2,v9,v1,v0,v10,v11,v12,v14
    end
end)

function kernel_23f51730e55442429eff9dd4b2f5e85e(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v17)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v9 = Finch.Scalar{false, Bool}(glam_scalar_value(v9))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_s_v14 = Finch.Scalar{0, Int64}(glam_scalar_value(v14))
    glam_results = kernel_23f51730e55442429eff9dd4b2f5e85e_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, v8, glam_s_v9, v10, glam_s_v11, v12, v13, glam_s_v14, v15, v17)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v14, glam_s_v14)
    return map(x -> x === glam_s_v14 ? v14 : x === glam_s_v11 ? v11 : x === glam_s_v9 ? v9 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 50
# arguments: ###frontier#0_alt#50_stored#91 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#0_alt#50_size#92 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#0_alt#50 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_stored#58 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#68 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#78 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#88 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#3 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#14 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#16 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_use_dense#84 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#0_to_sparse#93 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#0_alt#50, ##frontier#0_to_sparse#93, ##frontier#0_use_dense#84, #G_stored#58, #G_stored#68, #G_stored#78, #G_stored#88, #frontier#0, #frontier_alt#3, #unvisited_alt#14, #unvisited_in_dense#16, G, frontier, level, level_idx, unvisited
# reuses kernel_76c57f3a91494ccbb14dcbe1fd255a6a

# block kernel 51
# arguments: ##frontier#0_alt#50 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_use_dense#84 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#58 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#68 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#78 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#88 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#3 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#14 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#16 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##frontier#0_alt#50, ##frontier#0_use_dense#84, #G_stored#58, #G_stored#68, #G_stored#78, #G_stored#88, #frontier#0, #frontier_alt#3, #unvisited_alt#14, #unvisited_in_dense#16, G, frontier, level, level_idx, unvisited
# reuses kernel_7f5553e5d2854af5b8397998296cb5c0

# block kernel 52
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#14 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#0_alt#50 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_use_dense#84 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#58 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#68 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#78 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#88 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#3 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#16 :: FiberTensorFType(ElementLevelFType(fv=False)), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##frontier#0_alt#50, ##frontier#0_use_dense#84, #G_stored#58, #G_stored#68, #G_stored#78, #G_stored#88, #frontier#0, #frontier_alt#3, #unvisited_alt#14, #unvisited_in_dense#16, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v4 = Finch.Scalar{false, Bool}(false)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Scalar{false, Bool}(false)
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v12 = Finch.Scalar{0, Int64}(0)
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = 1
        v17 = 1
    Finch.@finch_kernel function kernel_745aeec45ea14706a89272e0411116b8_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v17)
        v14 .= false
        for v24 = 1:v15
            let v25 = v0[v24]
                if !isequal(v25,false)
                    for v26 = 1:v17
                        let v27 = v2[Finch.follow(v26)]
                            let v28 = v1[v26,v24]
                                if !isequal(Finch.and(Finch.and(v25,v28),v27),false)
                                    v14[v26] |= Finch.and(Finch.and(v25,v28),v27)
                                end
                            end
                        end
                    end
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v14,v9,v2,v10,v1,v0,v11,v12,v13
    end
end)

function kernel_745aeec45ea14706a89272e0411116b8(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v17)
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v10 = Finch.Scalar{false, Bool}(glam_scalar_value(v10))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_results = kernel_745aeec45ea14706a89272e0411116b8_scalars(v0, v1, v2, v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, v9, glam_s_v10, v11, glam_s_v12, v13, v14, v15, v17)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v12, glam_s_v12)
    return map(x -> x === glam_s_v12 ? v12 : x === glam_s_v10 ? v10 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 53
# arguments: ##frontier#0_use_dense#84 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#0_alt#50 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_stored#58 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#68 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#78 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#88 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#3 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#14 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#16 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_in_dense#52 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#0_alt#50, ##frontier#0_in_dense#52, #G_stored#58, #G_stored#68, #G_stored#78, #G_stored#88, #frontier#0, #frontier_alt#3, #unvisited_alt#14, #unvisited_in_dense#16, G, frontier, level, level_idx, unvisited
# reuses kernel_d2e2dcd9a19440d0a998b90846e1429f

# block kernel 54
# arguments: ##frontier#0_stored#9 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#3_size#8 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#0_alt#50 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_in_dense#52 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#58 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#68 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#78 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#88 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#3 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#14 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#16 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_est#10 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_use_dense#7 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#0_alt#50, ##frontier#0_in_dense#52, #G_stored#58, #G_stored#68, #G_stored#78, #G_stored#88, #frontier#0, #frontier_alt#3, #frontier_use_dense#7, #unvisited_alt#14, #unvisited_in_dense#16, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Scalar{0, Int64}(0)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Scalar{false, Bool}(false)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Scalar{false, Bool}(false)
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v15 = Finch.Scalar{0, Int64}(0)
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v17 = Finch.Scalar{0.0, Float64}(0.0)
        v18 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_79bf9376f004458a80cadc9096116132_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v17[] := min(max(v0[],1),v1[])
        v18[] := (v17[] > (0.04 * v1[]))
        return v2,v3,v4,v5,v6,v7,v8,v9,v18,v10,v11,v12,v13,v14,v15,v16
    end
end)

function kernel_79bf9376f004458a80cadc9096116132(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0, Int64}(glam_scalar_value(v1))
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_s_v15 = Finch.Scalar{0, Int64}(glam_scalar_value(v15))
    glam_s_v17 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v17))
    glam_s_v18 = Finch.Scalar{false, Bool}(glam_scalar_value(v18))
    glam_results = kernel_79bf9376f004458a80cadc9096116132_scalars(glam_s_v0, glam_s_v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, v9, v10, glam_s_v11, v12, v13, v14, glam_s_v15, v16, glam_s_v17, glam_s_v18)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v17, glam_s_v17)
    glam_scalar_store!(v18, glam_s_v18)
    return map(x -> x === glam_s_v18 ? v18 : x === glam_s_v17 ? v17 : x === glam_s_v15 ? v15 : x === glam_s_v11 ? v11 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 55
# arguments: ##frontier#0_alt#50 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_in_dense#52 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#58 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#68 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#78 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#88 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#14 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#16 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_alt#3 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier_alt#3_nnz_count#6 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##frontier#0_alt#50, ##frontier#0_in_dense#52, #G_stored#58, #G_stored#68, #G_stored#78, #G_stored#88, #frontier#0, #frontier_alt#3, #unvisited_alt#14, #unvisited_in_dense#16, G, frontier, level, level_idx, unvisited, ##frontier_alt#3_nnz_count#6
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Scalar{false, Bool}(false)
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Scalar{false, Bool}(false)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v12 = Finch.Scalar{0, Int64}(0)
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v15 = Finch.Scalar{0, Int64}(0)
        v16 = 1
    Finch.@finch_kernel function kernel_532b9983e0914db9b21e7c9adc7e9d69_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v14 .= false
        v15 .= 0
        for v25 = 1:v16
            let v26 = v0[v25]
                v14[v25] <<Finch.initwrite(false)>>= v26
                v15[] += !isequal(v26,false)
            end
        end
        return v0,v1,v2,v3,v4,v5,v6,v14,v7,v8,v9,v10,v11,v12,v13,v15
    end
end)

function kernel_532b9983e0914db9b21e7c9adc7e9d69(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16)
    glam_s_v1 = Finch.Scalar{false, Bool}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v8 = Finch.Scalar{false, Bool}(glam_scalar_value(v8))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_s_v15 = Finch.Scalar{0, Int64}(glam_scalar_value(v15))
    glam_results = kernel_532b9983e0914db9b21e7c9adc7e9d69_scalars(v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, v7, glam_s_v8, v9, v10, v11, glam_s_v12, v13, v14, glam_s_v15, v16)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v15, glam_s_v15)
    return map(x -> x === glam_s_v15 ? v15 : x === glam_s_v12 ? v12 : x === glam_s_v8 ? v8 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 56
# arguments: ##frontier_alt#3_stored#11 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#3_size#12 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#0_alt#50 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_in_dense#52 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#58 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#68 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#78 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#88 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#3 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#14 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#16 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_use_dense#7 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_to_sparse#13 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#0_alt#50, ##frontier#0_in_dense#52, #G_stored#58, #G_stored#68, #G_stored#78, #G_stored#88, #frontier#0, #frontier_alt#3, #frontier_to_sparse#13, #frontier_use_dense#7, #unvisited_alt#14, #unvisited_in_dense#16, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Scalar{0, Int64}(0)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Scalar{false, Bool}(false)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Scalar{false, Bool}(false)
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v15 = Finch.Scalar{0, Int64}(0)
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v17 = Finch.Scalar{false, Bool}(false)
        v18 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_0ad51e8333854d509c556524ff84fc1c_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v17[] := (v0[] > (0.04 * v1[]))
        v18 .= false
        v18[] <<Finch.initwrite(false)>>= !(v17[])
        return v2,v3,v4,v5,v6,v7,v8,v9,v18,v17,v10,v11,v12,v13,v14,v15,v16
    end
end)

function kernel_0ad51e8333854d509c556524ff84fc1c(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0, Int64}(glam_scalar_value(v1))
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_s_v15 = Finch.Scalar{0, Int64}(glam_scalar_value(v15))
    glam_s_v17 = Finch.Scalar{false, Bool}(glam_scalar_value(v17))
    glam_s_v18 = Finch.Scalar{false, Bool}(glam_scalar_value(v18))
    glam_results = kernel_0ad51e8333854d509c556524ff84fc1c_scalars(glam_s_v0, glam_s_v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, v9, v10, glam_s_v11, v12, v13, v14, glam_s_v15, v16, glam_s_v17, glam_s_v18)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v17, glam_s_v17)
    glam_scalar_store!(v18, glam_s_v18)
    return map(x -> x === glam_s_v18 ? v18 : x === glam_s_v17 ? v17 : x === glam_s_v15 ? v15 : x === glam_s_v11 ? v11 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 57
# arguments: ##frontier#0_alt#50 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_in_dense#52 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#58 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#68 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#78 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#88 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#3 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_use_dense#7 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#14 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#16 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##frontier#0_alt#50, ##frontier#0_in_dense#52, #G_stored#58, #G_stored#68, #G_stored#78, #G_stored#88, #frontier#0, #frontier_alt#3, #frontier_use_dense#7, #unvisited_alt#14, #unvisited_in_dense#16, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Scalar{false, Bool}(false)
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v8 = Finch.Scalar{false, Bool}(false)
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Scalar{false, Bool}(false)
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v15 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v16 = 1
    Finch.@finch_kernel function kernel_89fb75cb94cd485494be2827bdb16917_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v15 .= false
        for v25 = 1:v16
            let v26 = v0[v25]
                if !isequal(v26,false)
                    v15[v25] <<Finch.initwrite(false)>>= v26
                end
            end
        end
        return v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v15,v12,v13,v14
    end
end)

function kernel_89fb75cb94cd485494be2827bdb16917(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16)
    glam_s_v1 = Finch.Scalar{false, Bool}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v8 = Finch.Scalar{false, Bool}(glam_scalar_value(v8))
    glam_s_v10 = Finch.Scalar{false, Bool}(glam_scalar_value(v10))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_results = kernel_89fb75cb94cd485494be2827bdb16917_scalars(v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, v7, glam_s_v8, v9, glam_s_v10, v11, v12, glam_s_v13, v14, v15, v16)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v13, glam_s_v13)
    return map(x -> x === glam_s_v13 ? v13 : x === glam_s_v10 ? v10 : x === glam_s_v8 ? v8 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 58
# arguments: ##frontier#0_alt#50 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_in_dense#52 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#58 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#68 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#78 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#88 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#3 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_use_dense#7 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#14 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#16 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##frontier#0_alt#50, ##frontier#0_in_dense#52, #G_stored#58, #G_stored#68, #G_stored#78, #G_stored#88, #frontier#0, #frontier_alt#3, #frontier_use_dense#7, #unvisited_alt#14, #unvisited_in_dense#16, G, frontier, level, level_idx, unvisited
# reuses kernel_89fb75cb94cd485494be2827bdb16917

# block kernel 59
# arguments: ##frontier#0_stored#9 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#3_size#8 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#0_alt#50 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_in_dense#52 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#58 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#68 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#78 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#88 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#3 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#14 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#16 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_est#10 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_use_dense#7 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#0_alt#50, ##frontier#0_in_dense#52, #G_stored#58, #G_stored#68, #G_stored#78, #G_stored#88, #frontier#0, #frontier_alt#3, #frontier_use_dense#7, #unvisited_alt#14, #unvisited_in_dense#16, G, frontier, level, level_idx, unvisited
# reuses kernel_79bf9376f004458a80cadc9096116132

# block kernel 60
# arguments: #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#0_alt#50 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_in_dense#52 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#58 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#68 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#78 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#88 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_alt#14 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#16 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_alt#3 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier_alt#3_nnz_count#6 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##frontier#0_alt#50, ##frontier#0_in_dense#52, #G_stored#58, #G_stored#68, #G_stored#78, #G_stored#88, #frontier#0, #frontier_alt#3, #unvisited_alt#14, #unvisited_in_dense#16, G, frontier, level, level_idx, unvisited, ##frontier_alt#3_nnz_count#6
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Scalar{false, Bool}(false)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Scalar{false, Bool}(false)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v12 = Finch.Scalar{0, Int64}(0)
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v15 = Finch.Scalar{0, Int64}(0)
        v16 = 1
    Finch.@finch_kernel function kernel_b6ff5b647a494d08b09d8fafe18fb699_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v14 .= false
        v15 .= 0
        for v25 = 1:v16
            let v26 = v0[v25]
                v14[v25] <<Finch.initwrite(false)>>= v26
                v15[] += !isequal(v26,false)
            end
        end
        return v1,v2,v3,v4,v5,v6,v0,v14,v7,v8,v9,v10,v11,v12,v13,v15
    end
end)

function kernel_b6ff5b647a494d08b09d8fafe18fb699(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v8 = Finch.Scalar{false, Bool}(glam_scalar_value(v8))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_s_v15 = Finch.Scalar{0, Int64}(glam_scalar_value(v15))
    glam_results = kernel_b6ff5b647a494d08b09d8fafe18fb699_scalars(v0, v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, glam_s_v8, v9, v10, v11, glam_s_v12, v13, v14, glam_s_v15, v16)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v15, glam_s_v15)
    return map(x -> x === glam_s_v15 ? v15 : x === glam_s_v12 ? v12 : x === glam_s_v8 ? v8 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 61
# arguments: ##frontier_alt#3_stored#11 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#3_size#12 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#0_alt#50 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_in_dense#52 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#58 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#68 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#78 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#88 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#3 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#14 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#16 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_use_dense#7 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_to_sparse#13 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#0_alt#50, ##frontier#0_in_dense#52, #G_stored#58, #G_stored#68, #G_stored#78, #G_stored#88, #frontier#0, #frontier_alt#3, #frontier_to_sparse#13, #frontier_use_dense#7, #unvisited_alt#14, #unvisited_in_dense#16, G, frontier, level, level_idx, unvisited
# reuses kernel_0ad51e8333854d509c556524ff84fc1c

# block kernel 62
# arguments: #frontier_alt#3 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_alt#50 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_in_dense#52 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#58 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#68 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#78 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#88 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_use_dense#7 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#14 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#16 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##frontier#0_alt#50, ##frontier#0_in_dense#52, #G_stored#58, #G_stored#68, #G_stored#78, #G_stored#88, #frontier#0, #frontier_alt#3, #frontier_use_dense#7, #unvisited_alt#14, #unvisited_in_dense#16, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Scalar{false, Bool}(false)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Scalar{false, Bool}(false)
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Scalar{false, Bool}(false)
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v15 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v16 = 1
    Finch.@finch_kernel function kernel_fa3f8e5b36034ef3974f211d725ce353_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v15 .= false
        for v25 = 1:v16
            let v26 = v0[v25]
                if !isequal(v26,false)
                    v15[v25] <<Finch.initwrite(false)>>= v26
                end
            end
        end
        return v1,v2,v3,v4,v5,v6,v7,v0,v8,v9,v10,v11,v15,v12,v13,v14
    end
end)

function kernel_fa3f8e5b36034ef3974f211d725ce353(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v8 = Finch.Scalar{false, Bool}(glam_scalar_value(v8))
    glam_s_v10 = Finch.Scalar{false, Bool}(glam_scalar_value(v10))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_results = kernel_fa3f8e5b36034ef3974f211d725ce353_scalars(v0, v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, glam_s_v8, v9, glam_s_v10, v11, v12, glam_s_v13, v14, v15, v16)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v13, glam_s_v13)
    return map(x -> x === glam_s_v13 ? v13 : x === glam_s_v10 ? v10 : x === glam_s_v8 ? v8 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 63
# arguments: #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#0_alt#50 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_in_dense#52 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#58 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#68 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#78 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#88 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#3 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_use_dense#7 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#14 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#16 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##frontier#0_alt#50, ##frontier#0_in_dense#52, #G_stored#58, #G_stored#68, #G_stored#78, #G_stored#88, #frontier#0, #frontier_alt#3, #frontier_use_dense#7, #unvisited_alt#14, #unvisited_in_dense#16, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Scalar{false, Bool}(false)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v8 = Finch.Scalar{false, Bool}(false)
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Scalar{false, Bool}(false)
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v15 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v16 = 1
    Finch.@finch_kernel function kernel_0afdd893df6a4f1cadfd3cc7fd0d7ac5_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v15 .= false
        for v25 = 1:v16
            let v26 = v0[v25]
                if !isequal(v26,false)
                    v15[v25] <<Finch.initwrite(false)>>= v26
                end
            end
        end
        return v1,v2,v3,v4,v5,v6,v0,v7,v8,v9,v10,v11,v15,v12,v13,v14
    end
end)

function kernel_0afdd893df6a4f1cadfd3cc7fd0d7ac5(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v8 = Finch.Scalar{false, Bool}(glam_scalar_value(v8))
    glam_s_v10 = Finch.Scalar{false, Bool}(glam_scalar_value(v10))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_results = kernel_0afdd893df6a4f1cadfd3cc7fd0d7ac5_scalars(v0, v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, glam_s_v8, v9, glam_s_v10, v11, v12, glam_s_v13, v14, v15, v16)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v13, glam_s_v13)
    return map(x -> x === glam_s_v13 ? v13 : x === glam_s_v10 ? v10 : x === glam_s_v8 ? v8 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 64
# arguments: #frontier_use_dense#7 :: FiberTensorFType(ElementLevelFType(fv=False)), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#0_alt#50 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_in_dense#52 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#58 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#68 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#78 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#88 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#3 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#14 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#16 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#5 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#0_alt#50, ##frontier#0_in_dense#52, #G_stored#58, #G_stored#68, #G_stored#78, #G_stored#88, #frontier#0, #frontier_alt#3, #frontier_in_dense#5, #frontier_use_dense#7, #unvisited_alt#14, #unvisited_in_dense#16, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Scalar{false, Bool}(false)
        v1 = Finch.Scalar{0, Int64}(0)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Scalar{false, Bool}(false)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Scalar{false, Bool}(false)
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v16 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_4766b897b00e4bada5cb09dc2da143be_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= v0[]
        v1[] += 1
        return v2,v3,v4,v5,v6,v7,v8,v9,v16,v0,v10,v11,v12,v13,v14,v1,v15
    end
end)

function kernel_4766b897b00e4bada5cb09dc2da143be(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0, Int64}(glam_scalar_value(v1))
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_s_v16 = Finch.Scalar{false, Bool}(glam_scalar_value(v16))
    glam_results = kernel_4766b897b00e4bada5cb09dc2da143be_scalars(glam_s_v0, glam_s_v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, v9, v10, glam_s_v11, v12, v13, v14, v15, glam_s_v16)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v16, glam_s_v16)
    return map(x -> x === glam_s_v16 ? v16 : x === glam_s_v11 ? v11 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 65
# arguments: ##frontier_alt#3_stored#94 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#0_alt#50 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_in_dense#52 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#58 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#68 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#78 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#88 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#3 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#5 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#14 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#16 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), nonempty :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#0_alt#50, ##frontier#0_in_dense#52, #G_stored#58, #G_stored#68, #G_stored#78, #G_stored#88, #frontier#0, #frontier_alt#3, #frontier_in_dense#5, #unvisited_alt#14, #unvisited_in_dense#16, G, frontier, level, level_idx, nonempty, unvisited
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Scalar{false, Bool}(false)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v9 = Finch.Scalar{false, Bool}(false)
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Scalar{false, Bool}(false)
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v15 = Finch.Scalar{0, Int64}(0)
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v17 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_b225823402bc4e2dbb4831364374914f_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v17 .= false
        v17[] <<Finch.initwrite(false)>>= (v0[] > 0.0)
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v17,v16
    end
end)

function kernel_b225823402bc4e2dbb4831364374914f(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v9 = Finch.Scalar{false, Bool}(glam_scalar_value(v9))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_s_v15 = Finch.Scalar{0, Int64}(glam_scalar_value(v15))
    glam_s_v17 = Finch.Scalar{false, Bool}(glam_scalar_value(v17))
    glam_results = kernel_b225823402bc4e2dbb4831364374914f_scalars(glam_s_v0, v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, v8, glam_s_v9, v10, glam_s_v11, v12, v13, v14, glam_s_v15, v16, glam_s_v17)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v17, glam_s_v17)
    return map(x -> x === glam_s_v17 ? v17 : x === glam_s_v15 ? v15 : x === glam_s_v11 ? v11 : x === glam_s_v9 ? v9 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 66
# arguments: #frontier_stored#95 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#0_alt#50 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#0_in_dense#52 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#58 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#68 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#78 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#88 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#0 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#3 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#5 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#14 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#16 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), nonempty :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#0_alt#50, ##frontier#0_in_dense#52, #G_stored#58, #G_stored#68, #G_stored#78, #G_stored#88, #frontier#0, #frontier_alt#3, #frontier_in_dense#5, #unvisited_alt#14, #unvisited_in_dense#16, G, frontier, level, level_idx, nonempty, unvisited
# reuses kernel_b225823402bc4e2dbb4831364374914f

# block kernel 67
# arguments: #unvisited_in_dense#16 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#0_in_dense#52 :: FiberTensorFType(ElementLevelFType(fv=False)), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #unvisited_in_alt#49 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#0_in_dense#52, #unvisited_in_alt#49, level
eval(let
        v0 = Finch.Scalar{false, Bool}(false)
        v1 = Finch.Scalar{false, Bool}(false)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v3 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_a5c12d29e2e946a39e2771328306dfda_scalars(v0,v1,v2,v3)
        v3 .= false
        v3[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v3,v2
    end
end)

function kernel_a5c12d29e2e946a39e2771328306dfda(v0, v1, v2, v3)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{false, Bool}(glam_scalar_value(v1))
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_results = kernel_a5c12d29e2e946a39e2771328306dfda_scalars(glam_s_v0, glam_s_v1, v2, glam_s_v3)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v3, glam_s_v3)
    return map(x -> x === glam_s_v3 ? v3 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

glam_alloc_1() = Finch.Tensor(Finch.ElementLevel(0, Vector{Int64}(undef, 1)))
const GLAM_POOL_1 = glam_pool(typeof(glam_alloc_1()))
glam_alloc_2() = Finch.Tensor(Finch.ElementLevel(false, Vector{Bool}(undef, 1)))
const GLAM_POOL_2 = glam_pool(typeof(glam_alloc_2()))
glam_alloc_3() = Finch.Tensor(Finch.ElementLevel(0.0, Vector{Float64}(undef, 1)))
const GLAM_POOL_3 = glam_pool(typeof(glam_alloc_3()))
glam_alloc_4(d1) = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), d1)), d1, Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, d1), Finch.PlusOneVector(Int64[])))
const GLAM_POOL_4 = glam_pool(typeof(glam_alloc_4(1)))
glam_alloc_5(d1) = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Vector{Bool}(undef, d1)), d1))
const GLAM_POOL_5 = glam_pool(typeof(glam_alloc_5(1)))

function bfs(G, source)
    local nG0, frontier, level, unvisited, _unvisited_nnz_count_17, level_idx, nonempty, _init_arg_1, _frontier_0, _init_arg_4, _frontier_alt_3, __frontier_alt_3_nnz_count_6, _frontier_in_dense_5, _init_arg_15, _unvisited_alt_14, _unvisited_in_dense_16, _init_arg_51, __frontier_0_alt_50, ___frontier_0_alt_50_nnz_count_53, __frontier_0_in_dense_52, _G_stored_58, _G_stored_68, _G_stored_78, _G_stored_88, __frontier_alt_3_size_20, _unvisited_size_19, _unvisited_stored_21, _unvisited_est_22, _unvisited_use_dense_18, _unvisited_nnz_delta_368, _unvisited_stored_23, _unvisited_size_24, _unvisited_to_sparse_25, _unvisited_size_26, __unvisited_alt_14_stored_27, _unvisited_est_28, _unvisited_stored_29, _unvisited_size_30, _unvisited_to_sparse_31, ___frontier_0_alt_50_size_55, __frontier_alt_3_size_56, _G_size_57, _unvisited_stored_59, __frontier_0_est_60, __frontier_0_use_dense_54, ___frontier_0_alt_50_stored_61, ___frontier_0_alt_50_size_62, __frontier_0_to_sparse_63, ___frontier_0_alt_50_size_65, __frontier_alt_3_size_66, _G_size_67, __unvisited_alt_14_stored_69, __frontier_0_est_70, __frontier_0_use_dense_64, ___frontier_0_alt_50_stored_71, ___frontier_0_alt_50_size_72, __frontier_0_to_sparse_73, _frontier_size_34, _frontier_stored_35, _unvisited_size_33, _frontier_negated_36, _unvisited_stored_37, _unvisited_est_38, _unvisited_use_dense_32, _unvisited_nnz_delta_1374, _unvisited_stored_39, _unvisited_size_40, _unvisited_to_sparse_41, _unvisited_size_42, _frontier_negated_43, __unvisited_alt_14_stored_44, _unvisited_est_45, _unvisited_stored_46, _unvisited_size_47, _unvisited_to_sparse_48, ___frontier_0_alt_50_size_75, _frontier_stored_76, _G_size_77, _unvisited_stored_79, __frontier_0_est_80, __frontier_0_use_dense_74, ___frontier_0_alt_50_stored_81, ___frontier_0_alt_50_size_82, __frontier_0_to_sparse_83, ___frontier_0_alt_50_size_85, _frontier_stored_86, _G_size_87, __unvisited_alt_14_stored_89, __frontier_0_est_90, __frontier_0_use_dense_84, ___frontier_0_alt_50_stored_91, ___frontier_0_alt_50_size_92, __frontier_0_to_sparse_93, __frontier_alt_3_size_8, __frontier_0_stored_9, _frontier_est_10, _frontier_use_dense_7, __frontier_alt_3_stored_11, __frontier_alt_3_size_12, _frontier_to_sparse_13, __frontier_alt_3_stored_94, _frontier_stored_95, _unvisited_in_alt_49
    glam_args = (G, source, )
    nG0 = glam_size(G, 0)
    frontier = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), Int(nG0[]))), Int(nG0[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(nG0[])), Finch.PlusOneVector(Int64[])))
    level = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, fill(Int64(0), Int(nG0[]))), Int(nG0[])))
    unvisited = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(nG0[]))), Int(nG0[])))
    nG0 = glam_release!(nG0, glam_args)
    _unvisited_nnz_count_17 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
    _unvisited_nnz_count_17 = glam_release!(_unvisited_nnz_count_17, glam_args)
    level_idx = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    nonempty = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    _unvisited_nnz_count_17 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (G, frontier, level, level_idx, nonempty, unvisited, _unvisited_nnz_count_17, ) = kernel_fa6a7b274ff04d0ea7e5ba8d670e7d66(frontier, source, unvisited, G, level, level_idx, nonempty, _unvisited_nnz_count_17, finch_size(unvisited, 0))
    _init_arg_1 = glam_size(frontier, 0)
    _frontier_0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_1[]))), Int(_init_arg_1[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_1[])), Finch.PlusOneVector(Int64[])))
    _init_arg_1 = glam_release!(_init_arg_1, glam_args)
    _init_arg_4 = glam_size(frontier, 0)
    _frontier_alt_3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_4[]))), Int(_init_arg_4[])))
    _init_arg_4 = glam_release!(_init_arg_4, glam_args)
    __frontier_alt_3_nnz_count_6 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
    _frontier_in_dense_5 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    (_frontier_0, _frontier_alt_3, _frontier_in_dense_5, G, frontier, level, level_idx, nonempty, unvisited, ) = kernel_d9eeec11ebe84ffbb439f69741bb015d(_frontier_0, _frontier_alt_3, G, frontier, level, level_idx, nonempty, unvisited, _frontier_in_dense_5)
    _init_arg_15 = glam_size(unvisited, 0)
    _unvisited_alt_14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_15[]))), Int(_init_arg_15[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_15[])), Finch.PlusOneVector(Int64[])))
    _init_arg_15 = glam_release!(_init_arg_15, glam_args)
    _unvisited_in_dense_16 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    (_frontier_0, _frontier_alt_3, _frontier_in_dense_5, _unvisited_alt_14, _unvisited_in_dense_16, G, frontier, level, level_idx, nonempty, unvisited, ) = kernel_227da12082ad477ba8343997f0430a4b(_frontier_0, _frontier_alt_3, _frontier_in_dense_5, _unvisited_alt_14, G, frontier, level, level_idx, nonempty, unvisited, _unvisited_in_dense_16)
    _init_arg_51 = glam_size(_frontier_0, 0)
    __frontier_0_alt_50 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_51[]))), Int(_init_arg_51[])))
    _init_arg_51 = glam_release!(_init_arg_51, glam_args)
    ___frontier_0_alt_50_nnz_count_53 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
    __frontier_0_in_dense_52 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    (__frontier_0_alt_50, __frontier_0_in_dense_52, _frontier_0, _frontier_alt_3, _frontier_in_dense_5, _unvisited_alt_14, _unvisited_in_dense_16, G, frontier, level, level_idx, nonempty, unvisited, ) = kernel_13a852d63d134f7bb72867068a6bdeea(__frontier_0_alt_50, _frontier_0, _frontier_alt_3, _frontier_in_dense_5, _unvisited_alt_14, _unvisited_in_dense_16, G, frontier, level, level_idx, nonempty, unvisited, __frontier_0_in_dense_52)
    _G_stored_58 = glam_dimension_size(G, 1)
    _G_stored_68 = glam_dimension_size(G, 1)
    _G_stored_78 = glam_dimension_size(G, 1)
    _G_stored_88 = glam_dimension_size(G, 1)
    while nonempty[]
        nonempty = glam_release!(nonempty, glam_args)
        __frontier_0_in_dense_52 = glam_release!(__frontier_0_in_dense_52, glam_args)
        if _frontier_in_dense_5[]
            _frontier_in_dense_5 = glam_release!(_frontier_in_dense_5, glam_args)
            (__frontier_0_alt_50, _G_stored_58, _G_stored_68, _G_stored_78, _G_stored_88, _frontier_0, _frontier_alt_3, _unvisited_alt_14, _unvisited_in_dense_16, G, frontier, level, level_idx, unvisited, ) = kernel_c75016ee81e048b7b0a57b3f0492f84b(level, _frontier_alt_3, level_idx, __frontier_0_alt_50, _G_stored_58, _G_stored_68, _G_stored_78, _G_stored_88, _frontier_0, _unvisited_alt_14, _unvisited_in_dense_16, G, frontier, unvisited, finch_size(level, 0))
            __frontier_alt_3_size_20 = glam_size(_frontier_alt_3, 0)
            if _unvisited_in_dense_16[]
                _unvisited_in_dense_16 = glam_release!(_unvisited_in_dense_16, glam_args)
                _unvisited_size_19 = glam_size(unvisited, 0)
                _unvisited_stored_21 = glam_nnz(unvisited, _unvisited_nnz_count_17, 0)
                _unvisited_est_22 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _unvisited_use_dense_18 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__frontier_0_alt_50, _G_stored_58, _G_stored_68, _G_stored_78, _G_stored_88, _frontier_0, _frontier_alt_3, _unvisited_alt_14, _unvisited_use_dense_18, G, frontier, level, level_idx, unvisited, ) = kernel_778a76bc7c6e4c5d82984737c9933943(_unvisited_stored_21, __frontier_alt_3_size_20, _unvisited_size_19, __frontier_0_alt_50, _G_stored_58, _G_stored_68, _G_stored_78, _G_stored_88, _frontier_0, _frontier_alt_3, _unvisited_alt_14, G, frontier, level, level_idx, unvisited, _unvisited_est_22, _unvisited_use_dense_18)
                __frontier_alt_3_size_20 = glam_release!(__frontier_alt_3_size_20, glam_args)
                _unvisited_est_22 = glam_release!(_unvisited_est_22, glam_args)
                _unvisited_size_19 = glam_release!(_unvisited_size_19, glam_args)
                _unvisited_stored_21 = glam_release!(_unvisited_stored_21, glam_args)
                if _unvisited_use_dense_18[]
                    _unvisited_nnz_delta_368 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    (__frontier_0_alt_50, _G_stored_58, _G_stored_68, _G_stored_78, _G_stored_88, _frontier_0, _frontier_alt_3, _unvisited_alt_14, G, frontier, level, level_idx, unvisited, _unvisited_nnz_count_17, ) = kernel_26a7e0746cd340e9a13000fef691c352(unvisited, _frontier_alt_3, __frontier_0_alt_50, _G_stored_58, _G_stored_68, _G_stored_78, _G_stored_88, _frontier_0, _unvisited_alt_14, G, frontier, level, level_idx, _unvisited_nnz_count_17, _unvisited_nnz_delta_368, finch_size(unvisited, 0))
                    _unvisited_nnz_delta_368 = glam_release!(_unvisited_nnz_delta_368, glam_args)
                    _unvisited_use_dense_18 = glam_release!(_unvisited_use_dense_18, glam_args)
                    _unvisited_stored_23 = glam_nnz(unvisited, _unvisited_nnz_count_17, 0)
                    _unvisited_size_24 = glam_size(unvisited, 0)
                    _unvisited_use_dense_18 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    _unvisited_to_sparse_25 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__frontier_0_alt_50, _G_stored_58, _G_stored_68, _G_stored_78, _G_stored_88, _frontier_0, _frontier_alt_3, _unvisited_alt_14, _unvisited_to_sparse_25, _unvisited_use_dense_18, G, frontier, level, level_idx, unvisited, ) = kernel_06626c0a5d3d4b198a1cf912f0cf47e0(_unvisited_stored_23, _unvisited_size_24, __frontier_0_alt_50, _G_stored_58, _G_stored_68, _G_stored_78, _G_stored_88, _frontier_0, _frontier_alt_3, _unvisited_alt_14, G, frontier, level, level_idx, unvisited, _unvisited_use_dense_18, _unvisited_to_sparse_25)
                    _unvisited_size_24 = glam_release!(_unvisited_size_24, glam_args)
                    _unvisited_stored_23 = glam_release!(_unvisited_stored_23, glam_args)
                    if _unvisited_to_sparse_25[]
                        _unvisited_to_sparse_25 = glam_release!(_unvisited_to_sparse_25, glam_args)
                        _unvisited_alt_14 = glam_release!(_unvisited_alt_14, glam_args)
                        _unvisited_alt_14 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(unvisited, 0), ))
                        (__frontier_0_alt_50, _G_stored_58, _G_stored_68, _G_stored_78, _G_stored_88, _frontier_0, _frontier_alt_3, _unvisited_alt_14, _unvisited_use_dense_18, G, frontier, level, level_idx, unvisited, ) = kernel_26867bf631cc44e39460c9c53f8eefd4(unvisited, __frontier_0_alt_50, _G_stored_58, _G_stored_68, _G_stored_78, _G_stored_88, _frontier_0, _frontier_alt_3, _unvisited_use_dense_18, G, frontier, level, level_idx, _unvisited_alt_14, finch_size(unvisited, 0))
                    else
                        _unvisited_to_sparse_25 = glam_release!(_unvisited_to_sparse_25, glam_args)
                    end
                else
                    _unvisited_alt_14 = glam_release!(_unvisited_alt_14, glam_args)
                    _unvisited_alt_14 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(unvisited, 0), ))
                    (__frontier_0_alt_50, _G_stored_58, _G_stored_68, _G_stored_78, _G_stored_88, _frontier_0, _frontier_alt_3, _unvisited_alt_14, _unvisited_use_dense_18, G, frontier, level, level_idx, unvisited, ) = kernel_93deb986e09e4f118744bb4398bd4f5a(unvisited, _frontier_alt_3, __frontier_0_alt_50, _G_stored_58, _G_stored_68, _G_stored_78, _G_stored_88, _frontier_0, _unvisited_use_dense_18, G, frontier, level, level_idx, _unvisited_alt_14, finch_size(unvisited, 0))
                end
            else
                _unvisited_in_dense_16 = glam_release!(_unvisited_in_dense_16, glam_args)
                _unvisited_size_26 = glam_size(unvisited, 0)
                __unvisited_alt_14_stored_27 = glam_dimension_size(_unvisited_alt_14, 0)
                _unvisited_est_28 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _unvisited_use_dense_18 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__frontier_0_alt_50, _G_stored_58, _G_stored_68, _G_stored_78, _G_stored_88, _frontier_0, _frontier_alt_3, _unvisited_alt_14, _unvisited_use_dense_18, G, frontier, level, level_idx, unvisited, ) = kernel_778a76bc7c6e4c5d82984737c9933943(__unvisited_alt_14_stored_27, __frontier_alt_3_size_20, _unvisited_size_26, __frontier_0_alt_50, _G_stored_58, _G_stored_68, _G_stored_78, _G_stored_88, _frontier_0, _frontier_alt_3, _unvisited_alt_14, G, frontier, level, level_idx, unvisited, _unvisited_est_28, _unvisited_use_dense_18)
                __frontier_alt_3_size_20 = glam_release!(__frontier_alt_3_size_20, glam_args)
                __unvisited_alt_14_stored_27 = glam_release!(__unvisited_alt_14_stored_27, glam_args)
                _unvisited_est_28 = glam_release!(_unvisited_est_28, glam_args)
                _unvisited_size_26 = glam_release!(_unvisited_size_26, glam_args)
                if _unvisited_use_dense_18[]
                    _unvisited_nnz_count_17 = glam_release!(_unvisited_nnz_count_17, glam_args)
                    unvisited = glam_release!(unvisited, glam_args)
                    unvisited = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_unvisited_alt_14, 0), ))
                    _unvisited_nnz_count_17 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    (__frontier_0_alt_50, _G_stored_58, _G_stored_68, _G_stored_78, _G_stored_88, _frontier_0, _frontier_alt_3, _unvisited_alt_14, G, frontier, level, level_idx, unvisited, _unvisited_nnz_count_17, ) = kernel_ff24a5657f5f4b6ca002843607b7cc39(_unvisited_alt_14, _frontier_alt_3, __frontier_0_alt_50, _G_stored_58, _G_stored_68, _G_stored_78, _G_stored_88, _frontier_0, G, frontier, level, level_idx, unvisited, _unvisited_nnz_count_17, finch_size(_unvisited_alt_14, 0))
                    _unvisited_use_dense_18 = glam_release!(_unvisited_use_dense_18, glam_args)
                    _unvisited_stored_29 = glam_nnz(unvisited, _unvisited_nnz_count_17, 0)
                    _unvisited_size_30 = glam_size(unvisited, 0)
                    _unvisited_use_dense_18 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    _unvisited_to_sparse_31 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__frontier_0_alt_50, _G_stored_58, _G_stored_68, _G_stored_78, _G_stored_88, _frontier_0, _frontier_alt_3, _unvisited_alt_14, _unvisited_to_sparse_31, _unvisited_use_dense_18, G, frontier, level, level_idx, unvisited, ) = kernel_06626c0a5d3d4b198a1cf912f0cf47e0(_unvisited_stored_29, _unvisited_size_30, __frontier_0_alt_50, _G_stored_58, _G_stored_68, _G_stored_78, _G_stored_88, _frontier_0, _frontier_alt_3, _unvisited_alt_14, G, frontier, level, level_idx, unvisited, _unvisited_use_dense_18, _unvisited_to_sparse_31)
                    _unvisited_size_30 = glam_release!(_unvisited_size_30, glam_args)
                    _unvisited_stored_29 = glam_release!(_unvisited_stored_29, glam_args)
                    if _unvisited_to_sparse_31[]
                        _unvisited_to_sparse_31 = glam_release!(_unvisited_to_sparse_31, glam_args)
                        _unvisited_alt_14 = glam_release!(_unvisited_alt_14, glam_args)
                        _unvisited_alt_14 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(unvisited, 0), ))
                        (__frontier_0_alt_50, _G_stored_58, _G_stored_68, _G_stored_78, _G_stored_88, _frontier_0, _frontier_alt_3, _unvisited_alt_14, _unvisited_use_dense_18, G, frontier, level, level_idx, unvisited, ) = kernel_26867bf631cc44e39460c9c53f8eefd4(unvisited, __frontier_0_alt_50, _G_stored_58, _G_stored_68, _G_stored_78, _G_stored_88, _frontier_0, _frontier_alt_3, _unvisited_use_dense_18, G, frontier, level, level_idx, _unvisited_alt_14, finch_size(unvisited, 0))
                    else
                        _unvisited_to_sparse_31 = glam_release!(_unvisited_to_sparse_31, glam_args)
                    end
                else
                    (__frontier_0_alt_50, _G_stored_58, _G_stored_68, _G_stored_78, _G_stored_88, _frontier_0, _frontier_alt_3, _unvisited_alt_14, _unvisited_use_dense_18, G, frontier, level, level_idx, unvisited, ) = kernel_ade46591b88b403caf20e28c135171e8(_unvisited_alt_14, _frontier_alt_3, __frontier_0_alt_50, _G_stored_58, _G_stored_68, _G_stored_78, _G_stored_88, _frontier_0, _unvisited_use_dense_18, G, frontier, level, level_idx, unvisited, finch_size(_unvisited_alt_14, 0))
                end
            end
            _unvisited_in_dense_16 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (__frontier_0_alt_50, _G_stored_58, _G_stored_68, _G_stored_78, _G_stored_88, _frontier_0, _frontier_alt_3, _unvisited_alt_14, _unvisited_in_dense_16, _unvisited_use_dense_18, G, frontier, level, level_idx, unvisited, ) = kernel_a31b6695819d4eba9010631526f9a61c(_unvisited_use_dense_18, __frontier_0_alt_50, _G_stored_58, _G_stored_68, _G_stored_78, _G_stored_88, _frontier_0, _frontier_alt_3, _unvisited_alt_14, G, frontier, level, level_idx, unvisited, _unvisited_in_dense_16)
            if _unvisited_use_dense_18[]
                _unvisited_use_dense_18 = glam_release!(_unvisited_use_dense_18, glam_args)
                ___frontier_0_alt_50_size_55 = glam_size(__frontier_0_alt_50, 0)
                __frontier_alt_3_size_56 = glam_size(_frontier_alt_3, 0)
                _G_size_57 = glam_size(G, 0)
                _unvisited_stored_59 = glam_nnz(unvisited, _unvisited_nnz_count_17, 0)
                __frontier_0_est_60 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                __frontier_0_use_dense_54 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__frontier_0_alt_50, __frontier_0_use_dense_54, _G_stored_58, _G_stored_68, _G_stored_78, _G_stored_88, _frontier_0, _frontier_alt_3, _unvisited_alt_14, _unvisited_in_dense_16, G, frontier, level, level_idx, unvisited, ) = kernel_dd71bbcfc1314d47bd2f1cd152d19ec5(__frontier_alt_3_size_56, _G_size_57, _G_stored_58, _unvisited_stored_59, ___frontier_0_alt_50_size_55, __frontier_0_alt_50, _G_stored_68, _G_stored_78, _G_stored_88, _frontier_0, _frontier_alt_3, _unvisited_alt_14, _unvisited_in_dense_16, G, frontier, level, level_idx, unvisited, __frontier_0_est_60, __frontier_0_use_dense_54)
                ___frontier_0_alt_50_size_55 = glam_release!(___frontier_0_alt_50_size_55, glam_args)
                __frontier_0_est_60 = glam_release!(__frontier_0_est_60, glam_args)
                __frontier_alt_3_size_56 = glam_release!(__frontier_alt_3_size_56, glam_args)
                _G_size_57 = glam_release!(_G_size_57, glam_args)
                _unvisited_stored_59 = glam_release!(_unvisited_stored_59, glam_args)
                if __frontier_0_use_dense_54[]
                    ___frontier_0_alt_50_nnz_count_53 = glam_release!(___frontier_0_alt_50_nnz_count_53, glam_args)
                    __frontier_0_alt_50 = glam_release!(__frontier_0_alt_50, glam_args)
                    __frontier_0_alt_50 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(G, 1), ))
                    ___frontier_0_alt_50_nnz_count_53 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    (__frontier_0_alt_50, _G_stored_58, _G_stored_68, _G_stored_78, _G_stored_88, _frontier_0, _frontier_alt_3, _unvisited_alt_14, _unvisited_in_dense_16, G, frontier, level, level_idx, unvisited, ___frontier_0_alt_50_nnz_count_53, ) = kernel_ceb06052698046578f110312debc000f(_frontier_alt_3, G, unvisited, _G_stored_58, _G_stored_68, _G_stored_78, _G_stored_88, _frontier_0, _unvisited_alt_14, _unvisited_in_dense_16, frontier, level, level_idx, __frontier_0_alt_50, ___frontier_0_alt_50_nnz_count_53, finch_size(_frontier_alt_3, 0), finch_size(G, 1))
                    __frontier_0_use_dense_54 = glam_release!(__frontier_0_use_dense_54, glam_args)
                    ___frontier_0_alt_50_stored_61 = glam_nnz(__frontier_0_alt_50, ___frontier_0_alt_50_nnz_count_53, 0)
                    ___frontier_0_alt_50_size_62 = glam_size(__frontier_0_alt_50, 0)
                    __frontier_0_use_dense_54 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    __frontier_0_to_sparse_63 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__frontier_0_alt_50, __frontier_0_to_sparse_63, __frontier_0_use_dense_54, _G_stored_58, _G_stored_68, _G_stored_78, _G_stored_88, _frontier_0, _frontier_alt_3, _unvisited_alt_14, _unvisited_in_dense_16, G, frontier, level, level_idx, unvisited, ) = kernel_76c57f3a91494ccbb14dcbe1fd255a6a(___frontier_0_alt_50_stored_61, ___frontier_0_alt_50_size_62, __frontier_0_alt_50, _G_stored_58, _G_stored_68, _G_stored_78, _G_stored_88, _frontier_0, _frontier_alt_3, _unvisited_alt_14, _unvisited_in_dense_16, G, frontier, level, level_idx, unvisited, __frontier_0_use_dense_54, __frontier_0_to_sparse_63)
                    ___frontier_0_alt_50_size_62 = glam_release!(___frontier_0_alt_50_size_62, glam_args)
                    ___frontier_0_alt_50_stored_61 = glam_release!(___frontier_0_alt_50_stored_61, glam_args)
                    if __frontier_0_to_sparse_63[]
                        __frontier_0_to_sparse_63 = glam_release!(__frontier_0_to_sparse_63, glam_args)
                        _frontier_0 = glam_release!(_frontier_0, glam_args)
                        _frontier_0 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(__frontier_0_alt_50, 0), ))
                        (__frontier_0_alt_50, __frontier_0_use_dense_54, _G_stored_58, _G_stored_68, _G_stored_78, _G_stored_88, _frontier_0, _frontier_alt_3, _unvisited_alt_14, _unvisited_in_dense_16, G, frontier, level, level_idx, unvisited, ) = kernel_7f5553e5d2854af5b8397998296cb5c0(__frontier_0_alt_50, __frontier_0_use_dense_54, _G_stored_58, _G_stored_68, _G_stored_78, _G_stored_88, _frontier_alt_3, _unvisited_alt_14, _unvisited_in_dense_16, G, frontier, level, level_idx, unvisited, _frontier_0, finch_size(__frontier_0_alt_50, 0))
                    else
                        __frontier_0_to_sparse_63 = glam_release!(__frontier_0_to_sparse_63, glam_args)
                    end
                else
                    _frontier_0 = glam_release!(_frontier_0, glam_args)
                    _frontier_0 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(G, 1), ))
                    (__frontier_0_alt_50, __frontier_0_use_dense_54, _G_stored_58, _G_stored_68, _G_stored_78, _G_stored_88, _frontier_0, _frontier_alt_3, _unvisited_alt_14, _unvisited_in_dense_16, G, frontier, level, level_idx, unvisited, ) = kernel_2a327a9ec4d64e5aaba7cec84b650996(_frontier_alt_3, G, unvisited, __frontier_0_alt_50, __frontier_0_use_dense_54, _G_stored_58, _G_stored_68, _G_stored_78, _G_stored_88, _unvisited_alt_14, _unvisited_in_dense_16, frontier, level, level_idx, _frontier_0, finch_size(_frontier_alt_3, 0), finch_size(G, 1))
                end
                __frontier_0_in_dense_52 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__frontier_0_alt_50, __frontier_0_in_dense_52, _G_stored_58, _G_stored_68, _G_stored_78, _G_stored_88, _frontier_0, _frontier_alt_3, _unvisited_alt_14, _unvisited_in_dense_16, G, frontier, level, level_idx, unvisited, ) = kernel_d2e2dcd9a19440d0a998b90846e1429f(__frontier_0_use_dense_54, __frontier_0_alt_50, _G_stored_58, _G_stored_68, _G_stored_78, _G_stored_88, _frontier_0, _frontier_alt_3, _unvisited_alt_14, _unvisited_in_dense_16, G, frontier, level, level_idx, unvisited, __frontier_0_in_dense_52)
                __frontier_0_use_dense_54 = glam_release!(__frontier_0_use_dense_54, glam_args)
            else
                _unvisited_use_dense_18 = glam_release!(_unvisited_use_dense_18, glam_args)
                ___frontier_0_alt_50_size_65 = glam_size(__frontier_0_alt_50, 0)
                __frontier_alt_3_size_66 = glam_size(_frontier_alt_3, 0)
                _G_size_67 = glam_size(G, 0)
                __unvisited_alt_14_stored_69 = glam_dimension_size(_unvisited_alt_14, 0)
                __frontier_0_est_70 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                __frontier_0_use_dense_64 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__frontier_0_alt_50, __frontier_0_use_dense_64, _G_stored_58, _G_stored_68, _G_stored_78, _G_stored_88, _frontier_0, _frontier_alt_3, _unvisited_alt_14, _unvisited_in_dense_16, G, frontier, level, level_idx, unvisited, ) = kernel_3fbe09cb0c0f46ec93604bf2753151a7(__frontier_alt_3_size_66, _G_size_67, _G_stored_68, __unvisited_alt_14_stored_69, ___frontier_0_alt_50_size_65, __frontier_0_alt_50, _G_stored_58, _G_stored_78, _G_stored_88, _frontier_0, _frontier_alt_3, _unvisited_alt_14, _unvisited_in_dense_16, G, frontier, level, level_idx, unvisited, __frontier_0_est_70, __frontier_0_use_dense_64)
                ___frontier_0_alt_50_size_65 = glam_release!(___frontier_0_alt_50_size_65, glam_args)
                __frontier_0_est_70 = glam_release!(__frontier_0_est_70, glam_args)
                __frontier_alt_3_size_66 = glam_release!(__frontier_alt_3_size_66, glam_args)
                __unvisited_alt_14_stored_69 = glam_release!(__unvisited_alt_14_stored_69, glam_args)
                _G_size_67 = glam_release!(_G_size_67, glam_args)
                if __frontier_0_use_dense_64[]
                    ___frontier_0_alt_50_nnz_count_53 = glam_release!(___frontier_0_alt_50_nnz_count_53, glam_args)
                    __frontier_0_alt_50 = glam_release!(__frontier_0_alt_50, glam_args)
                    __frontier_0_alt_50 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(G, 1), ))
                    ___frontier_0_alt_50_nnz_count_53 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    (__frontier_0_alt_50, _G_stored_58, _G_stored_68, _G_stored_78, _G_stored_88, _frontier_0, _frontier_alt_3, _unvisited_alt_14, _unvisited_in_dense_16, G, frontier, level, level_idx, unvisited, ___frontier_0_alt_50_nnz_count_53, ) = kernel_d3d34c1705f045cc9a915a3ec98c58df(_frontier_alt_3, G, _unvisited_alt_14, _G_stored_58, _G_stored_68, _G_stored_78, _G_stored_88, _frontier_0, _unvisited_in_dense_16, frontier, level, level_idx, unvisited, __frontier_0_alt_50, ___frontier_0_alt_50_nnz_count_53, finch_size(_frontier_alt_3, 0), finch_size(G, 1))
                    __frontier_0_use_dense_64 = glam_release!(__frontier_0_use_dense_64, glam_args)
                    ___frontier_0_alt_50_stored_71 = glam_nnz(__frontier_0_alt_50, ___frontier_0_alt_50_nnz_count_53, 0)
                    ___frontier_0_alt_50_size_72 = glam_size(__frontier_0_alt_50, 0)
                    __frontier_0_use_dense_64 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    __frontier_0_to_sparse_73 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__frontier_0_alt_50, __frontier_0_to_sparse_73, __frontier_0_use_dense_64, _G_stored_58, _G_stored_68, _G_stored_78, _G_stored_88, _frontier_0, _frontier_alt_3, _unvisited_alt_14, _unvisited_in_dense_16, G, frontier, level, level_idx, unvisited, ) = kernel_76c57f3a91494ccbb14dcbe1fd255a6a(___frontier_0_alt_50_stored_71, ___frontier_0_alt_50_size_72, __frontier_0_alt_50, _G_stored_58, _G_stored_68, _G_stored_78, _G_stored_88, _frontier_0, _frontier_alt_3, _unvisited_alt_14, _unvisited_in_dense_16, G, frontier, level, level_idx, unvisited, __frontier_0_use_dense_64, __frontier_0_to_sparse_73)
                    ___frontier_0_alt_50_size_72 = glam_release!(___frontier_0_alt_50_size_72, glam_args)
                    ___frontier_0_alt_50_stored_71 = glam_release!(___frontier_0_alt_50_stored_71, glam_args)
                    if __frontier_0_to_sparse_73[]
                        __frontier_0_to_sparse_73 = glam_release!(__frontier_0_to_sparse_73, glam_args)
                        _frontier_0 = glam_release!(_frontier_0, glam_args)
                        _frontier_0 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(__frontier_0_alt_50, 0), ))
                        (__frontier_0_alt_50, __frontier_0_use_dense_64, _G_stored_58, _G_stored_68, _G_stored_78, _G_stored_88, _frontier_0, _frontier_alt_3, _unvisited_alt_14, _unvisited_in_dense_16, G, frontier, level, level_idx, unvisited, ) = kernel_7f5553e5d2854af5b8397998296cb5c0(__frontier_0_alt_50, __frontier_0_use_dense_64, _G_stored_58, _G_stored_68, _G_stored_78, _G_stored_88, _frontier_alt_3, _unvisited_alt_14, _unvisited_in_dense_16, G, frontier, level, level_idx, unvisited, _frontier_0, finch_size(__frontier_0_alt_50, 0))
                    else
                        __frontier_0_to_sparse_73 = glam_release!(__frontier_0_to_sparse_73, glam_args)
                    end
                else
                    _frontier_0 = glam_release!(_frontier_0, glam_args)
                    _frontier_0 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(G, 1), ))
                    (__frontier_0_alt_50, __frontier_0_use_dense_64, _G_stored_58, _G_stored_68, _G_stored_78, _G_stored_88, _frontier_0, _frontier_alt_3, _unvisited_alt_14, _unvisited_in_dense_16, G, frontier, level, level_idx, unvisited, ) = kernel_13fbdf504fbf47229f2352bc3fd7549a(_frontier_alt_3, G, _unvisited_alt_14, __frontier_0_alt_50, __frontier_0_use_dense_64, _G_stored_58, _G_stored_68, _G_stored_78, _G_stored_88, _unvisited_in_dense_16, frontier, level, level_idx, unvisited, _frontier_0, finch_size(_frontier_alt_3, 0), finch_size(G, 1))
                end
                __frontier_0_in_dense_52 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__frontier_0_alt_50, __frontier_0_in_dense_52, _G_stored_58, _G_stored_68, _G_stored_78, _G_stored_88, _frontier_0, _frontier_alt_3, _unvisited_alt_14, _unvisited_in_dense_16, G, frontier, level, level_idx, unvisited, ) = kernel_d2e2dcd9a19440d0a998b90846e1429f(__frontier_0_use_dense_64, __frontier_0_alt_50, _G_stored_58, _G_stored_68, _G_stored_78, _G_stored_88, _frontier_0, _frontier_alt_3, _unvisited_alt_14, _unvisited_in_dense_16, G, frontier, level, level_idx, unvisited, __frontier_0_in_dense_52)
                __frontier_0_use_dense_64 = glam_release!(__frontier_0_use_dense_64, glam_args)
            end
        else
            _frontier_in_dense_5 = glam_release!(_frontier_in_dense_5, glam_args)
            (__frontier_0_alt_50, _G_stored_58, _G_stored_68, _G_stored_78, _G_stored_88, _frontier_0, _frontier_alt_3, _unvisited_alt_14, _unvisited_in_dense_16, G, frontier, level, level_idx, unvisited, ) = kernel_9971a029d7784964862168b525da9253(level, frontier, level_idx, __frontier_0_alt_50, _G_stored_58, _G_stored_68, _G_stored_78, _G_stored_88, _frontier_0, _frontier_alt_3, _unvisited_alt_14, _unvisited_in_dense_16, G, unvisited, finch_size(level, 0))
            _frontier_size_34 = glam_size(frontier, 0)
            _frontier_stored_35 = glam_dimension_size(frontier, 0)
            if _unvisited_in_dense_16[]
                _unvisited_in_dense_16 = glam_release!(_unvisited_in_dense_16, glam_args)
                _unvisited_size_33 = glam_size(unvisited, 0)
                _frontier_negated_36 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_0_alt_50, _G_stored_58, _G_stored_68, _G_stored_78, _G_stored_88, _frontier_0, _frontier_alt_3, _frontier_negated_36, _unvisited_alt_14, _unvisited_size_33, G, frontier, level, level_idx, unvisited, ) = kernel_9e2954eec7e74aacbfdeacd87d1bdc43(_frontier_size_34, _frontier_stored_35, __frontier_0_alt_50, _G_stored_58, _G_stored_68, _G_stored_78, _G_stored_88, _frontier_0, _frontier_alt_3, _unvisited_alt_14, _unvisited_size_33, G, frontier, level, level_idx, unvisited, _frontier_negated_36)
                _frontier_size_34 = glam_release!(_frontier_size_34, glam_args)
                _frontier_stored_35 = glam_release!(_frontier_stored_35, glam_args)
                _unvisited_stored_37 = glam_nnz(unvisited, _unvisited_nnz_count_17, 0)
                _unvisited_est_38 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _unvisited_use_dense_32 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__frontier_0_alt_50, _G_stored_58, _G_stored_68, _G_stored_78, _G_stored_88, _frontier_0, _frontier_alt_3, _unvisited_alt_14, _unvisited_use_dense_32, G, frontier, level, level_idx, unvisited, ) = kernel_9b91647364ba421e8fed5ec4b74bebee(_unvisited_stored_37, _frontier_negated_36, _unvisited_size_33, __frontier_0_alt_50, _G_stored_58, _G_stored_68, _G_stored_78, _G_stored_88, _frontier_0, _frontier_alt_3, _unvisited_alt_14, G, frontier, level, level_idx, unvisited, _unvisited_est_38, _unvisited_use_dense_32)
                _frontier_negated_36 = glam_release!(_frontier_negated_36, glam_args)
                _unvisited_est_38 = glam_release!(_unvisited_est_38, glam_args)
                _unvisited_size_33 = glam_release!(_unvisited_size_33, glam_args)
                _unvisited_stored_37 = glam_release!(_unvisited_stored_37, glam_args)
                if _unvisited_use_dense_32[]
                    _unvisited_nnz_delta_1374 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    (__frontier_0_alt_50, _G_stored_58, _G_stored_68, _G_stored_78, _G_stored_88, _frontier_0, _frontier_alt_3, _unvisited_alt_14, G, frontier, level, level_idx, unvisited, _unvisited_nnz_count_17, ) = kernel_c0cba07b51714688984a506552382868(unvisited, frontier, __frontier_0_alt_50, _G_stored_58, _G_stored_68, _G_stored_78, _G_stored_88, _frontier_0, _frontier_alt_3, _unvisited_alt_14, G, level, level_idx, _unvisited_nnz_count_17, _unvisited_nnz_delta_1374, finch_size(unvisited, 0))
                    _unvisited_nnz_delta_1374 = glam_release!(_unvisited_nnz_delta_1374, glam_args)
                    _unvisited_use_dense_32 = glam_release!(_unvisited_use_dense_32, glam_args)
                    _unvisited_stored_39 = glam_nnz(unvisited, _unvisited_nnz_count_17, 0)
                    _unvisited_size_40 = glam_size(unvisited, 0)
                    _unvisited_use_dense_32 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    _unvisited_to_sparse_41 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__frontier_0_alt_50, _G_stored_58, _G_stored_68, _G_stored_78, _G_stored_88, _frontier_0, _frontier_alt_3, _unvisited_alt_14, _unvisited_to_sparse_41, _unvisited_use_dense_32, G, frontier, level, level_idx, unvisited, ) = kernel_06626c0a5d3d4b198a1cf912f0cf47e0(_unvisited_stored_39, _unvisited_size_40, __frontier_0_alt_50, _G_stored_58, _G_stored_68, _G_stored_78, _G_stored_88, _frontier_0, _frontier_alt_3, _unvisited_alt_14, G, frontier, level, level_idx, unvisited, _unvisited_use_dense_32, _unvisited_to_sparse_41)
                    _unvisited_size_40 = glam_release!(_unvisited_size_40, glam_args)
                    _unvisited_stored_39 = glam_release!(_unvisited_stored_39, glam_args)
                    if _unvisited_to_sparse_41[]
                        _unvisited_to_sparse_41 = glam_release!(_unvisited_to_sparse_41, glam_args)
                        _unvisited_alt_14 = glam_release!(_unvisited_alt_14, glam_args)
                        _unvisited_alt_14 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(unvisited, 0), ))
                        (__frontier_0_alt_50, _G_stored_58, _G_stored_68, _G_stored_78, _G_stored_88, _frontier_0, _frontier_alt_3, _unvisited_alt_14, _unvisited_use_dense_32, G, frontier, level, level_idx, unvisited, ) = kernel_26867bf631cc44e39460c9c53f8eefd4(unvisited, __frontier_0_alt_50, _G_stored_58, _G_stored_68, _G_stored_78, _G_stored_88, _frontier_0, _frontier_alt_3, _unvisited_use_dense_32, G, frontier, level, level_idx, _unvisited_alt_14, finch_size(unvisited, 0))
                    else
                        _unvisited_to_sparse_41 = glam_release!(_unvisited_to_sparse_41, glam_args)
                    end
                else
                    _unvisited_alt_14 = glam_release!(_unvisited_alt_14, glam_args)
                    _unvisited_alt_14 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(unvisited, 0), ))
                    (__frontier_0_alt_50, _G_stored_58, _G_stored_68, _G_stored_78, _G_stored_88, _frontier_0, _frontier_alt_3, _unvisited_alt_14, _unvisited_use_dense_32, G, frontier, level, level_idx, unvisited, ) = kernel_02e2f50b24b5484da3ba0fb7624a0769(unvisited, frontier, __frontier_0_alt_50, _G_stored_58, _G_stored_68, _G_stored_78, _G_stored_88, _frontier_0, _frontier_alt_3, _unvisited_use_dense_32, G, level, level_idx, _unvisited_alt_14, finch_size(unvisited, 0))
                end
            else
                _unvisited_in_dense_16 = glam_release!(_unvisited_in_dense_16, glam_args)
                _unvisited_size_42 = glam_size(unvisited, 0)
                _frontier_negated_43 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_0_alt_50, _G_stored_58, _G_stored_68, _G_stored_78, _G_stored_88, _frontier_0, _frontier_alt_3, _frontier_negated_43, _unvisited_alt_14, _unvisited_size_42, G, frontier, level, level_idx, unvisited, ) = kernel_9e2954eec7e74aacbfdeacd87d1bdc43(_frontier_size_34, _frontier_stored_35, __frontier_0_alt_50, _G_stored_58, _G_stored_68, _G_stored_78, _G_stored_88, _frontier_0, _frontier_alt_3, _unvisited_alt_14, _unvisited_size_42, G, frontier, level, level_idx, unvisited, _frontier_negated_43)
                _frontier_size_34 = glam_release!(_frontier_size_34, glam_args)
                _frontier_stored_35 = glam_release!(_frontier_stored_35, glam_args)
                __unvisited_alt_14_stored_44 = glam_dimension_size(_unvisited_alt_14, 0)
                _unvisited_est_45 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _unvisited_use_dense_32 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__frontier_0_alt_50, _G_stored_58, _G_stored_68, _G_stored_78, _G_stored_88, _frontier_0, _frontier_alt_3, _unvisited_alt_14, _unvisited_use_dense_32, G, frontier, level, level_idx, unvisited, ) = kernel_9b91647364ba421e8fed5ec4b74bebee(__unvisited_alt_14_stored_44, _frontier_negated_43, _unvisited_size_42, __frontier_0_alt_50, _G_stored_58, _G_stored_68, _G_stored_78, _G_stored_88, _frontier_0, _frontier_alt_3, _unvisited_alt_14, G, frontier, level, level_idx, unvisited, _unvisited_est_45, _unvisited_use_dense_32)
                __unvisited_alt_14_stored_44 = glam_release!(__unvisited_alt_14_stored_44, glam_args)
                _frontier_negated_43 = glam_release!(_frontier_negated_43, glam_args)
                _unvisited_est_45 = glam_release!(_unvisited_est_45, glam_args)
                _unvisited_size_42 = glam_release!(_unvisited_size_42, glam_args)
                if _unvisited_use_dense_32[]
                    _unvisited_nnz_count_17 = glam_release!(_unvisited_nnz_count_17, glam_args)
                    unvisited = glam_release!(unvisited, glam_args)
                    unvisited = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_unvisited_alt_14, 0), ))
                    _unvisited_nnz_count_17 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    (__frontier_0_alt_50, _G_stored_58, _G_stored_68, _G_stored_78, _G_stored_88, _frontier_0, _frontier_alt_3, _unvisited_alt_14, G, frontier, level, level_idx, unvisited, _unvisited_nnz_count_17, ) = kernel_7cb5f6b587ac4b848aa94b5abdcb0f36(_unvisited_alt_14, frontier, __frontier_0_alt_50, _G_stored_58, _G_stored_68, _G_stored_78, _G_stored_88, _frontier_0, _frontier_alt_3, G, level, level_idx, unvisited, _unvisited_nnz_count_17, finch_size(_unvisited_alt_14, 0))
                    _unvisited_use_dense_32 = glam_release!(_unvisited_use_dense_32, glam_args)
                    _unvisited_stored_46 = glam_nnz(unvisited, _unvisited_nnz_count_17, 0)
                    _unvisited_size_47 = glam_size(unvisited, 0)
                    _unvisited_use_dense_32 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    _unvisited_to_sparse_48 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__frontier_0_alt_50, _G_stored_58, _G_stored_68, _G_stored_78, _G_stored_88, _frontier_0, _frontier_alt_3, _unvisited_alt_14, _unvisited_to_sparse_48, _unvisited_use_dense_32, G, frontier, level, level_idx, unvisited, ) = kernel_06626c0a5d3d4b198a1cf912f0cf47e0(_unvisited_stored_46, _unvisited_size_47, __frontier_0_alt_50, _G_stored_58, _G_stored_68, _G_stored_78, _G_stored_88, _frontier_0, _frontier_alt_3, _unvisited_alt_14, G, frontier, level, level_idx, unvisited, _unvisited_use_dense_32, _unvisited_to_sparse_48)
                    _unvisited_size_47 = glam_release!(_unvisited_size_47, glam_args)
                    _unvisited_stored_46 = glam_release!(_unvisited_stored_46, glam_args)
                    if _unvisited_to_sparse_48[]
                        _unvisited_to_sparse_48 = glam_release!(_unvisited_to_sparse_48, glam_args)
                        _unvisited_alt_14 = glam_release!(_unvisited_alt_14, glam_args)
                        _unvisited_alt_14 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(unvisited, 0), ))
                        (__frontier_0_alt_50, _G_stored_58, _G_stored_68, _G_stored_78, _G_stored_88, _frontier_0, _frontier_alt_3, _unvisited_alt_14, _unvisited_use_dense_32, G, frontier, level, level_idx, unvisited, ) = kernel_26867bf631cc44e39460c9c53f8eefd4(unvisited, __frontier_0_alt_50, _G_stored_58, _G_stored_68, _G_stored_78, _G_stored_88, _frontier_0, _frontier_alt_3, _unvisited_use_dense_32, G, frontier, level, level_idx, _unvisited_alt_14, finch_size(unvisited, 0))
                    else
                        _unvisited_to_sparse_48 = glam_release!(_unvisited_to_sparse_48, glam_args)
                    end
                else
                    (__frontier_0_alt_50, _G_stored_58, _G_stored_68, _G_stored_78, _G_stored_88, _frontier_0, _frontier_alt_3, _unvisited_alt_14, _unvisited_use_dense_32, G, frontier, level, level_idx, unvisited, ) = kernel_7394a9c3a927457b99061204e41a9fce(_unvisited_alt_14, frontier, __frontier_0_alt_50, _G_stored_58, _G_stored_68, _G_stored_78, _G_stored_88, _frontier_0, _frontier_alt_3, _unvisited_use_dense_32, G, level, level_idx, unvisited, finch_size(_unvisited_alt_14, 0))
                end
            end
            _unvisited_in_dense_16 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (__frontier_0_alt_50, _G_stored_58, _G_stored_68, _G_stored_78, _G_stored_88, _frontier_0, _frontier_alt_3, _unvisited_alt_14, _unvisited_in_dense_16, _unvisited_use_dense_32, G, frontier, level, level_idx, unvisited, ) = kernel_a31b6695819d4eba9010631526f9a61c(_unvisited_use_dense_32, __frontier_0_alt_50, _G_stored_58, _G_stored_68, _G_stored_78, _G_stored_88, _frontier_0, _frontier_alt_3, _unvisited_alt_14, G, frontier, level, level_idx, unvisited, _unvisited_in_dense_16)
            if _unvisited_use_dense_32[]
                _unvisited_use_dense_32 = glam_release!(_unvisited_use_dense_32, glam_args)
                ___frontier_0_alt_50_size_75 = glam_size(__frontier_0_alt_50, 0)
                _frontier_stored_76 = glam_dimension_size(frontier, 0)
                _G_size_77 = glam_size(G, 0)
                _unvisited_stored_79 = glam_nnz(unvisited, _unvisited_nnz_count_17, 0)
                __frontier_0_est_80 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                __frontier_0_use_dense_74 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__frontier_0_alt_50, __frontier_0_use_dense_74, _G_stored_58, _G_stored_68, _G_stored_78, _G_stored_88, _frontier_0, _frontier_alt_3, _unvisited_alt_14, _unvisited_in_dense_16, G, frontier, level, level_idx, unvisited, ) = kernel_7d36c5ec684b431e812ca9d2eaee784c(_frontier_stored_76, _G_size_77, _G_stored_78, _unvisited_stored_79, ___frontier_0_alt_50_size_75, __frontier_0_alt_50, _G_stored_58, _G_stored_68, _G_stored_88, _frontier_0, _frontier_alt_3, _unvisited_alt_14, _unvisited_in_dense_16, G, frontier, level, level_idx, unvisited, __frontier_0_est_80, __frontier_0_use_dense_74)
                ___frontier_0_alt_50_size_75 = glam_release!(___frontier_0_alt_50_size_75, glam_args)
                __frontier_0_est_80 = glam_release!(__frontier_0_est_80, glam_args)
                _G_size_77 = glam_release!(_G_size_77, glam_args)
                _frontier_stored_76 = glam_release!(_frontier_stored_76, glam_args)
                _unvisited_stored_79 = glam_release!(_unvisited_stored_79, glam_args)
                if __frontier_0_use_dense_74[]
                    ___frontier_0_alt_50_nnz_count_53 = glam_release!(___frontier_0_alt_50_nnz_count_53, glam_args)
                    __frontier_0_alt_50 = glam_release!(__frontier_0_alt_50, glam_args)
                    __frontier_0_alt_50 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(G, 1), ))
                    ___frontier_0_alt_50_nnz_count_53 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    (__frontier_0_alt_50, _G_stored_58, _G_stored_68, _G_stored_78, _G_stored_88, _frontier_0, _frontier_alt_3, _unvisited_alt_14, _unvisited_in_dense_16, G, frontier, level, level_idx, unvisited, ___frontier_0_alt_50_nnz_count_53, ) = kernel_9c37ff37a69441f8a4b9d29b02a1ec8c(frontier, G, unvisited, _G_stored_58, _G_stored_68, _G_stored_78, _G_stored_88, _frontier_0, _frontier_alt_3, _unvisited_alt_14, _unvisited_in_dense_16, level, level_idx, __frontier_0_alt_50, ___frontier_0_alt_50_nnz_count_53, finch_size(frontier, 0), finch_size(G, 1))
                    __frontier_0_use_dense_74 = glam_release!(__frontier_0_use_dense_74, glam_args)
                    ___frontier_0_alt_50_stored_81 = glam_nnz(__frontier_0_alt_50, ___frontier_0_alt_50_nnz_count_53, 0)
                    ___frontier_0_alt_50_size_82 = glam_size(__frontier_0_alt_50, 0)
                    __frontier_0_use_dense_74 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    __frontier_0_to_sparse_83 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__frontier_0_alt_50, __frontier_0_to_sparse_83, __frontier_0_use_dense_74, _G_stored_58, _G_stored_68, _G_stored_78, _G_stored_88, _frontier_0, _frontier_alt_3, _unvisited_alt_14, _unvisited_in_dense_16, G, frontier, level, level_idx, unvisited, ) = kernel_76c57f3a91494ccbb14dcbe1fd255a6a(___frontier_0_alt_50_stored_81, ___frontier_0_alt_50_size_82, __frontier_0_alt_50, _G_stored_58, _G_stored_68, _G_stored_78, _G_stored_88, _frontier_0, _frontier_alt_3, _unvisited_alt_14, _unvisited_in_dense_16, G, frontier, level, level_idx, unvisited, __frontier_0_use_dense_74, __frontier_0_to_sparse_83)
                    ___frontier_0_alt_50_size_82 = glam_release!(___frontier_0_alt_50_size_82, glam_args)
                    ___frontier_0_alt_50_stored_81 = glam_release!(___frontier_0_alt_50_stored_81, glam_args)
                    if __frontier_0_to_sparse_83[]
                        __frontier_0_to_sparse_83 = glam_release!(__frontier_0_to_sparse_83, glam_args)
                        _frontier_0 = glam_release!(_frontier_0, glam_args)
                        _frontier_0 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(__frontier_0_alt_50, 0), ))
                        (__frontier_0_alt_50, __frontier_0_use_dense_74, _G_stored_58, _G_stored_68, _G_stored_78, _G_stored_88, _frontier_0, _frontier_alt_3, _unvisited_alt_14, _unvisited_in_dense_16, G, frontier, level, level_idx, unvisited, ) = kernel_7f5553e5d2854af5b8397998296cb5c0(__frontier_0_alt_50, __frontier_0_use_dense_74, _G_stored_58, _G_stored_68, _G_stored_78, _G_stored_88, _frontier_alt_3, _unvisited_alt_14, _unvisited_in_dense_16, G, frontier, level, level_idx, unvisited, _frontier_0, finch_size(__frontier_0_alt_50, 0))
                    else
                        __frontier_0_to_sparse_83 = glam_release!(__frontier_0_to_sparse_83, glam_args)
                    end
                else
                    _frontier_0 = glam_release!(_frontier_0, glam_args)
                    _frontier_0 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(G, 1), ))
                    (__frontier_0_alt_50, __frontier_0_use_dense_74, _G_stored_58, _G_stored_68, _G_stored_78, _G_stored_88, _frontier_0, _frontier_alt_3, _unvisited_alt_14, _unvisited_in_dense_16, G, frontier, level, level_idx, unvisited, ) = kernel_e59c70a0377a4e0ca794a8bb5b23e0ee(frontier, G, unvisited, __frontier_0_alt_50, __frontier_0_use_dense_74, _G_stored_58, _G_stored_68, _G_stored_78, _G_stored_88, _frontier_alt_3, _unvisited_alt_14, _unvisited_in_dense_16, level, level_idx, _frontier_0, finch_size(frontier, 0), finch_size(G, 1))
                end
                __frontier_0_in_dense_52 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__frontier_0_alt_50, __frontier_0_in_dense_52, _G_stored_58, _G_stored_68, _G_stored_78, _G_stored_88, _frontier_0, _frontier_alt_3, _unvisited_alt_14, _unvisited_in_dense_16, G, frontier, level, level_idx, unvisited, ) = kernel_d2e2dcd9a19440d0a998b90846e1429f(__frontier_0_use_dense_74, __frontier_0_alt_50, _G_stored_58, _G_stored_68, _G_stored_78, _G_stored_88, _frontier_0, _frontier_alt_3, _unvisited_alt_14, _unvisited_in_dense_16, G, frontier, level, level_idx, unvisited, __frontier_0_in_dense_52)
                __frontier_0_use_dense_74 = glam_release!(__frontier_0_use_dense_74, glam_args)
            else
                _unvisited_use_dense_32 = glam_release!(_unvisited_use_dense_32, glam_args)
                ___frontier_0_alt_50_size_85 = glam_size(__frontier_0_alt_50, 0)
                _frontier_stored_86 = glam_dimension_size(frontier, 0)
                _G_size_87 = glam_size(G, 0)
                __unvisited_alt_14_stored_89 = glam_dimension_size(_unvisited_alt_14, 0)
                __frontier_0_est_90 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                __frontier_0_use_dense_84 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__frontier_0_alt_50, __frontier_0_use_dense_84, _G_stored_58, _G_stored_68, _G_stored_78, _G_stored_88, _frontier_0, _frontier_alt_3, _unvisited_alt_14, _unvisited_in_dense_16, G, frontier, level, level_idx, unvisited, ) = kernel_4ab2f7df7a404ffda53c30ad11310c74(_frontier_stored_86, _G_size_87, _G_stored_88, __unvisited_alt_14_stored_89, ___frontier_0_alt_50_size_85, __frontier_0_alt_50, _G_stored_58, _G_stored_68, _G_stored_78, _frontier_0, _frontier_alt_3, _unvisited_alt_14, _unvisited_in_dense_16, G, frontier, level, level_idx, unvisited, __frontier_0_est_90, __frontier_0_use_dense_84)
                ___frontier_0_alt_50_size_85 = glam_release!(___frontier_0_alt_50_size_85, glam_args)
                __frontier_0_est_90 = glam_release!(__frontier_0_est_90, glam_args)
                __unvisited_alt_14_stored_89 = glam_release!(__unvisited_alt_14_stored_89, glam_args)
                _G_size_87 = glam_release!(_G_size_87, glam_args)
                _frontier_stored_86 = glam_release!(_frontier_stored_86, glam_args)
                if __frontier_0_use_dense_84[]
                    ___frontier_0_alt_50_nnz_count_53 = glam_release!(___frontier_0_alt_50_nnz_count_53, glam_args)
                    __frontier_0_alt_50 = glam_release!(__frontier_0_alt_50, glam_args)
                    __frontier_0_alt_50 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(G, 1), ))
                    ___frontier_0_alt_50_nnz_count_53 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    (__frontier_0_alt_50, _G_stored_58, _G_stored_68, _G_stored_78, _G_stored_88, _frontier_0, _frontier_alt_3, _unvisited_alt_14, _unvisited_in_dense_16, G, frontier, level, level_idx, unvisited, ___frontier_0_alt_50_nnz_count_53, ) = kernel_23f51730e55442429eff9dd4b2f5e85e(frontier, G, _unvisited_alt_14, _G_stored_58, _G_stored_68, _G_stored_78, _G_stored_88, _frontier_0, _frontier_alt_3, _unvisited_in_dense_16, level, level_idx, unvisited, __frontier_0_alt_50, ___frontier_0_alt_50_nnz_count_53, finch_size(frontier, 0), finch_size(G, 1))
                    __frontier_0_use_dense_84 = glam_release!(__frontier_0_use_dense_84, glam_args)
                    ___frontier_0_alt_50_stored_91 = glam_nnz(__frontier_0_alt_50, ___frontier_0_alt_50_nnz_count_53, 0)
                    ___frontier_0_alt_50_size_92 = glam_size(__frontier_0_alt_50, 0)
                    __frontier_0_use_dense_84 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    __frontier_0_to_sparse_93 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__frontier_0_alt_50, __frontier_0_to_sparse_93, __frontier_0_use_dense_84, _G_stored_58, _G_stored_68, _G_stored_78, _G_stored_88, _frontier_0, _frontier_alt_3, _unvisited_alt_14, _unvisited_in_dense_16, G, frontier, level, level_idx, unvisited, ) = kernel_76c57f3a91494ccbb14dcbe1fd255a6a(___frontier_0_alt_50_stored_91, ___frontier_0_alt_50_size_92, __frontier_0_alt_50, _G_stored_58, _G_stored_68, _G_stored_78, _G_stored_88, _frontier_0, _frontier_alt_3, _unvisited_alt_14, _unvisited_in_dense_16, G, frontier, level, level_idx, unvisited, __frontier_0_use_dense_84, __frontier_0_to_sparse_93)
                    ___frontier_0_alt_50_size_92 = glam_release!(___frontier_0_alt_50_size_92, glam_args)
                    ___frontier_0_alt_50_stored_91 = glam_release!(___frontier_0_alt_50_stored_91, glam_args)
                    if __frontier_0_to_sparse_93[]
                        __frontier_0_to_sparse_93 = glam_release!(__frontier_0_to_sparse_93, glam_args)
                        _frontier_0 = glam_release!(_frontier_0, glam_args)
                        _frontier_0 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(__frontier_0_alt_50, 0), ))
                        (__frontier_0_alt_50, __frontier_0_use_dense_84, _G_stored_58, _G_stored_68, _G_stored_78, _G_stored_88, _frontier_0, _frontier_alt_3, _unvisited_alt_14, _unvisited_in_dense_16, G, frontier, level, level_idx, unvisited, ) = kernel_7f5553e5d2854af5b8397998296cb5c0(__frontier_0_alt_50, __frontier_0_use_dense_84, _G_stored_58, _G_stored_68, _G_stored_78, _G_stored_88, _frontier_alt_3, _unvisited_alt_14, _unvisited_in_dense_16, G, frontier, level, level_idx, unvisited, _frontier_0, finch_size(__frontier_0_alt_50, 0))
                    else
                        __frontier_0_to_sparse_93 = glam_release!(__frontier_0_to_sparse_93, glam_args)
                    end
                else
                    _frontier_0 = glam_release!(_frontier_0, glam_args)
                    _frontier_0 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(G, 1), ))
                    (__frontier_0_alt_50, __frontier_0_use_dense_84, _G_stored_58, _G_stored_68, _G_stored_78, _G_stored_88, _frontier_0, _frontier_alt_3, _unvisited_alt_14, _unvisited_in_dense_16, G, frontier, level, level_idx, unvisited, ) = kernel_745aeec45ea14706a89272e0411116b8(frontier, G, _unvisited_alt_14, __frontier_0_alt_50, __frontier_0_use_dense_84, _G_stored_58, _G_stored_68, _G_stored_78, _G_stored_88, _frontier_alt_3, _unvisited_in_dense_16, level, level_idx, unvisited, _frontier_0, finch_size(frontier, 0), finch_size(G, 1))
                end
                __frontier_0_in_dense_52 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__frontier_0_alt_50, __frontier_0_in_dense_52, _G_stored_58, _G_stored_68, _G_stored_78, _G_stored_88, _frontier_0, _frontier_alt_3, _unvisited_alt_14, _unvisited_in_dense_16, G, frontier, level, level_idx, unvisited, ) = kernel_d2e2dcd9a19440d0a998b90846e1429f(__frontier_0_use_dense_84, __frontier_0_alt_50, _G_stored_58, _G_stored_68, _G_stored_78, _G_stored_88, _frontier_0, _frontier_alt_3, _unvisited_alt_14, _unvisited_in_dense_16, G, frontier, level, level_idx, unvisited, __frontier_0_in_dense_52)
                __frontier_0_use_dense_84 = glam_release!(__frontier_0_use_dense_84, glam_args)
            end
        end
        __frontier_alt_3_size_8 = glam_size(_frontier_alt_3, 0)
        if __frontier_0_in_dense_52[]
            __frontier_0_stored_9 = glam_nnz(__frontier_0_alt_50, ___frontier_0_alt_50_nnz_count_53, 0)
            _frontier_est_10 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            _frontier_use_dense_7 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (__frontier_0_alt_50, __frontier_0_in_dense_52, _G_stored_58, _G_stored_68, _G_stored_78, _G_stored_88, _frontier_0, _frontier_alt_3, _frontier_use_dense_7, _unvisited_alt_14, _unvisited_in_dense_16, G, frontier, level, level_idx, unvisited, ) = kernel_79bf9376f004458a80cadc9096116132(__frontier_0_stored_9, __frontier_alt_3_size_8, __frontier_0_alt_50, __frontier_0_in_dense_52, _G_stored_58, _G_stored_68, _G_stored_78, _G_stored_88, _frontier_0, _frontier_alt_3, _unvisited_alt_14, _unvisited_in_dense_16, G, frontier, level, level_idx, unvisited, _frontier_est_10, _frontier_use_dense_7)
            __frontier_0_stored_9 = glam_release!(__frontier_0_stored_9, glam_args)
            __frontier_alt_3_size_8 = glam_release!(__frontier_alt_3_size_8, glam_args)
            _frontier_est_10 = glam_release!(_frontier_est_10, glam_args)
            if _frontier_use_dense_7[]
                __frontier_alt_3_nnz_count_6 = glam_release!(__frontier_alt_3_nnz_count_6, glam_args)
                _frontier_alt_3 = glam_release!(_frontier_alt_3, glam_args)
                _frontier_alt_3 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(__frontier_0_alt_50, 0), ))
                __frontier_alt_3_nnz_count_6 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                (__frontier_0_alt_50, __frontier_0_in_dense_52, _G_stored_58, _G_stored_68, _G_stored_78, _G_stored_88, _frontier_0, _frontier_alt_3, _unvisited_alt_14, _unvisited_in_dense_16, G, frontier, level, level_idx, unvisited, __frontier_alt_3_nnz_count_6, ) = kernel_532b9983e0914db9b21e7c9adc7e9d69(__frontier_0_alt_50, __frontier_0_in_dense_52, _G_stored_58, _G_stored_68, _G_stored_78, _G_stored_88, _frontier_0, _unvisited_alt_14, _unvisited_in_dense_16, G, frontier, level, level_idx, unvisited, _frontier_alt_3, __frontier_alt_3_nnz_count_6, finch_size(__frontier_0_alt_50, 0))
                _frontier_use_dense_7 = glam_release!(_frontier_use_dense_7, glam_args)
                __frontier_alt_3_stored_11 = glam_nnz(_frontier_alt_3, __frontier_alt_3_nnz_count_6, 0)
                __frontier_alt_3_size_12 = glam_size(_frontier_alt_3, 0)
                _frontier_use_dense_7 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                _frontier_to_sparse_13 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__frontier_0_alt_50, __frontier_0_in_dense_52, _G_stored_58, _G_stored_68, _G_stored_78, _G_stored_88, _frontier_0, _frontier_alt_3, _frontier_to_sparse_13, _frontier_use_dense_7, _unvisited_alt_14, _unvisited_in_dense_16, G, frontier, level, level_idx, unvisited, ) = kernel_0ad51e8333854d509c556524ff84fc1c(__frontier_alt_3_stored_11, __frontier_alt_3_size_12, __frontier_0_alt_50, __frontier_0_in_dense_52, _G_stored_58, _G_stored_68, _G_stored_78, _G_stored_88, _frontier_0, _frontier_alt_3, _unvisited_alt_14, _unvisited_in_dense_16, G, frontier, level, level_idx, unvisited, _frontier_use_dense_7, _frontier_to_sparse_13)
                __frontier_alt_3_size_12 = glam_release!(__frontier_alt_3_size_12, glam_args)
                __frontier_alt_3_stored_11 = glam_release!(__frontier_alt_3_stored_11, glam_args)
                if _frontier_to_sparse_13[]
                    _frontier_to_sparse_13 = glam_release!(_frontier_to_sparse_13, glam_args)
                    frontier = glam_release!(frontier, glam_args)
                    frontier = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(__frontier_0_alt_50, 0), ))
                    (__frontier_0_alt_50, __frontier_0_in_dense_52, _G_stored_58, _G_stored_68, _G_stored_78, _G_stored_88, _frontier_0, _frontier_alt_3, _frontier_use_dense_7, _unvisited_alt_14, _unvisited_in_dense_16, G, frontier, level, level_idx, unvisited, ) = kernel_89fb75cb94cd485494be2827bdb16917(__frontier_0_alt_50, __frontier_0_in_dense_52, _G_stored_58, _G_stored_68, _G_stored_78, _G_stored_88, _frontier_0, _frontier_alt_3, _frontier_use_dense_7, _unvisited_alt_14, _unvisited_in_dense_16, G, level, level_idx, unvisited, frontier, finch_size(__frontier_0_alt_50, 0))
                else
                    _frontier_to_sparse_13 = glam_release!(_frontier_to_sparse_13, glam_args)
                end
            else
                frontier = glam_release!(frontier, glam_args)
                frontier = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(__frontier_0_alt_50, 0), ))
                (__frontier_0_alt_50, __frontier_0_in_dense_52, _G_stored_58, _G_stored_68, _G_stored_78, _G_stored_88, _frontier_0, _frontier_alt_3, _frontier_use_dense_7, _unvisited_alt_14, _unvisited_in_dense_16, G, frontier, level, level_idx, unvisited, ) = kernel_89fb75cb94cd485494be2827bdb16917(__frontier_0_alt_50, __frontier_0_in_dense_52, _G_stored_58, _G_stored_68, _G_stored_78, _G_stored_88, _frontier_0, _frontier_alt_3, _frontier_use_dense_7, _unvisited_alt_14, _unvisited_in_dense_16, G, level, level_idx, unvisited, frontier, finch_size(__frontier_0_alt_50, 0))
            end
        else
            __frontier_0_stored_9 = glam_dimension_size(_frontier_0, 0)
            _frontier_est_10 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            _frontier_use_dense_7 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (__frontier_0_alt_50, __frontier_0_in_dense_52, _G_stored_58, _G_stored_68, _G_stored_78, _G_stored_88, _frontier_0, _frontier_alt_3, _frontier_use_dense_7, _unvisited_alt_14, _unvisited_in_dense_16, G, frontier, level, level_idx, unvisited, ) = kernel_79bf9376f004458a80cadc9096116132(__frontier_0_stored_9, __frontier_alt_3_size_8, __frontier_0_alt_50, __frontier_0_in_dense_52, _G_stored_58, _G_stored_68, _G_stored_78, _G_stored_88, _frontier_0, _frontier_alt_3, _unvisited_alt_14, _unvisited_in_dense_16, G, frontier, level, level_idx, unvisited, _frontier_est_10, _frontier_use_dense_7)
            __frontier_0_stored_9 = glam_release!(__frontier_0_stored_9, glam_args)
            __frontier_alt_3_size_8 = glam_release!(__frontier_alt_3_size_8, glam_args)
            _frontier_est_10 = glam_release!(_frontier_est_10, glam_args)
            if _frontier_use_dense_7[]
                __frontier_alt_3_nnz_count_6 = glam_release!(__frontier_alt_3_nnz_count_6, glam_args)
                _frontier_alt_3 = glam_release!(_frontier_alt_3, glam_args)
                _frontier_alt_3 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_frontier_0, 0), ))
                __frontier_alt_3_nnz_count_6 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                (__frontier_0_alt_50, __frontier_0_in_dense_52, _G_stored_58, _G_stored_68, _G_stored_78, _G_stored_88, _frontier_0, _frontier_alt_3, _unvisited_alt_14, _unvisited_in_dense_16, G, frontier, level, level_idx, unvisited, __frontier_alt_3_nnz_count_6, ) = kernel_b6ff5b647a494d08b09d8fafe18fb699(_frontier_0, __frontier_0_alt_50, __frontier_0_in_dense_52, _G_stored_58, _G_stored_68, _G_stored_78, _G_stored_88, _unvisited_alt_14, _unvisited_in_dense_16, G, frontier, level, level_idx, unvisited, _frontier_alt_3, __frontier_alt_3_nnz_count_6, finch_size(_frontier_0, 0))
                _frontier_use_dense_7 = glam_release!(_frontier_use_dense_7, glam_args)
                __frontier_alt_3_stored_11 = glam_nnz(_frontier_alt_3, __frontier_alt_3_nnz_count_6, 0)
                __frontier_alt_3_size_12 = glam_size(_frontier_alt_3, 0)
                _frontier_use_dense_7 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                _frontier_to_sparse_13 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__frontier_0_alt_50, __frontier_0_in_dense_52, _G_stored_58, _G_stored_68, _G_stored_78, _G_stored_88, _frontier_0, _frontier_alt_3, _frontier_to_sparse_13, _frontier_use_dense_7, _unvisited_alt_14, _unvisited_in_dense_16, G, frontier, level, level_idx, unvisited, ) = kernel_0ad51e8333854d509c556524ff84fc1c(__frontier_alt_3_stored_11, __frontier_alt_3_size_12, __frontier_0_alt_50, __frontier_0_in_dense_52, _G_stored_58, _G_stored_68, _G_stored_78, _G_stored_88, _frontier_0, _frontier_alt_3, _unvisited_alt_14, _unvisited_in_dense_16, G, frontier, level, level_idx, unvisited, _frontier_use_dense_7, _frontier_to_sparse_13)
                __frontier_alt_3_size_12 = glam_release!(__frontier_alt_3_size_12, glam_args)
                __frontier_alt_3_stored_11 = glam_release!(__frontier_alt_3_stored_11, glam_args)
                if _frontier_to_sparse_13[]
                    _frontier_to_sparse_13 = glam_release!(_frontier_to_sparse_13, glam_args)
                    frontier = glam_release!(frontier, glam_args)
                    frontier = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_frontier_alt_3, 0), ))
                    (__frontier_0_alt_50, __frontier_0_in_dense_52, _G_stored_58, _G_stored_68, _G_stored_78, _G_stored_88, _frontier_0, _frontier_alt_3, _frontier_use_dense_7, _unvisited_alt_14, _unvisited_in_dense_16, G, frontier, level, level_idx, unvisited, ) = kernel_fa3f8e5b36034ef3974f211d725ce353(_frontier_alt_3, __frontier_0_alt_50, __frontier_0_in_dense_52, _G_stored_58, _G_stored_68, _G_stored_78, _G_stored_88, _frontier_0, _frontier_use_dense_7, _unvisited_alt_14, _unvisited_in_dense_16, G, level, level_idx, unvisited, frontier, finch_size(_frontier_alt_3, 0))
                else
                    _frontier_to_sparse_13 = glam_release!(_frontier_to_sparse_13, glam_args)
                end
            else
                frontier = glam_release!(frontier, glam_args)
                frontier = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_frontier_0, 0), ))
                (__frontier_0_alt_50, __frontier_0_in_dense_52, _G_stored_58, _G_stored_68, _G_stored_78, _G_stored_88, _frontier_0, _frontier_alt_3, _frontier_use_dense_7, _unvisited_alt_14, _unvisited_in_dense_16, G, frontier, level, level_idx, unvisited, ) = kernel_0afdd893df6a4f1cadfd3cc7fd0d7ac5(_frontier_0, __frontier_0_alt_50, __frontier_0_in_dense_52, _G_stored_58, _G_stored_68, _G_stored_78, _G_stored_88, _frontier_alt_3, _frontier_use_dense_7, _unvisited_alt_14, _unvisited_in_dense_16, G, level, level_idx, unvisited, frontier, finch_size(_frontier_0, 0))
            end
        end
        _frontier_in_dense_5 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        (__frontier_0_alt_50, __frontier_0_in_dense_52, _G_stored_58, _G_stored_68, _G_stored_78, _G_stored_88, _frontier_0, _frontier_alt_3, _frontier_in_dense_5, _frontier_use_dense_7, _unvisited_alt_14, _unvisited_in_dense_16, G, frontier, level, level_idx, unvisited, ) = kernel_4766b897b00e4bada5cb09dc2da143be(_frontier_use_dense_7, level_idx, __frontier_0_alt_50, __frontier_0_in_dense_52, _G_stored_58, _G_stored_68, _G_stored_78, _G_stored_88, _frontier_0, _frontier_alt_3, _unvisited_alt_14, _unvisited_in_dense_16, G, frontier, level, unvisited, _frontier_in_dense_5)
        if _frontier_use_dense_7[]
            _frontier_use_dense_7 = glam_release!(_frontier_use_dense_7, glam_args)
            __frontier_alt_3_stored_94 = glam_nnz(_frontier_alt_3, __frontier_alt_3_nnz_count_6, 0)
            nonempty = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (__frontier_0_alt_50, __frontier_0_in_dense_52, _G_stored_58, _G_stored_68, _G_stored_78, _G_stored_88, _frontier_0, _frontier_alt_3, _frontier_in_dense_5, _unvisited_alt_14, _unvisited_in_dense_16, G, frontier, level, level_idx, nonempty, unvisited, ) = kernel_b225823402bc4e2dbb4831364374914f(__frontier_alt_3_stored_94, __frontier_0_alt_50, __frontier_0_in_dense_52, _G_stored_58, _G_stored_68, _G_stored_78, _G_stored_88, _frontier_0, _frontier_alt_3, _frontier_in_dense_5, _unvisited_alt_14, _unvisited_in_dense_16, G, frontier, level, level_idx, unvisited, nonempty)
            __frontier_alt_3_stored_94 = glam_release!(__frontier_alt_3_stored_94, glam_args)
        else
            _frontier_use_dense_7 = glam_release!(_frontier_use_dense_7, glam_args)
            _frontier_stored_95 = glam_dimension_size(frontier, 0)
            nonempty = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (__frontier_0_alt_50, __frontier_0_in_dense_52, _G_stored_58, _G_stored_68, _G_stored_78, _G_stored_88, _frontier_0, _frontier_alt_3, _frontier_in_dense_5, _unvisited_alt_14, _unvisited_in_dense_16, G, frontier, level, level_idx, nonempty, unvisited, ) = kernel_b225823402bc4e2dbb4831364374914f(_frontier_stored_95, __frontier_0_alt_50, __frontier_0_in_dense_52, _G_stored_58, _G_stored_68, _G_stored_78, _G_stored_88, _frontier_0, _frontier_alt_3, _frontier_in_dense_5, _unvisited_alt_14, _unvisited_in_dense_16, G, frontier, level, level_idx, unvisited, nonempty)
            _frontier_stored_95 = glam_release!(_frontier_stored_95, glam_args)
        end
    end
    nonempty = glam_release!(nonempty, glam_args)
    ___frontier_0_alt_50_nnz_count_53 = glam_release!(___frontier_0_alt_50_nnz_count_53, glam_args)
    __frontier_0_alt_50 = glam_release!(__frontier_0_alt_50, glam_args)
    __frontier_alt_3_nnz_count_6 = glam_release!(__frontier_alt_3_nnz_count_6, glam_args)
    _G_stored_58 = glam_release!(_G_stored_58, glam_args)
    _G_stored_68 = glam_release!(_G_stored_68, glam_args)
    _G_stored_78 = glam_release!(_G_stored_78, glam_args)
    _G_stored_88 = glam_release!(_G_stored_88, glam_args)
    _frontier_0 = glam_release!(_frontier_0, glam_args)
    _frontier_alt_3 = glam_release!(_frontier_alt_3, glam_args)
    _unvisited_alt_14 = glam_release!(_unvisited_alt_14, glam_args)
    _unvisited_nnz_count_17 = glam_release!(_unvisited_nnz_count_17, glam_args)
    frontier = glam_release!(frontier, glam_args)
    level_idx = glam_release!(level_idx, glam_args)
    unvisited = glam_release!(unvisited, glam_args)
    if _frontier_in_dense_5[]
        _frontier_in_dense_5 = glam_release!(_frontier_in_dense_5, glam_args)
    else
        _frontier_in_dense_5 = glam_release!(_frontier_in_dense_5, glam_args)
    end
    _unvisited_in_alt_49 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    (__frontier_0_in_dense_52, _unvisited_in_alt_49, level, ) = kernel_a5c12d29e2e946a39e2771328306dfda(_unvisited_in_dense_16, __frontier_0_in_dense_52, level, _unvisited_in_alt_49)
    _unvisited_in_dense_16 = glam_release!(_unvisited_in_dense_16, glam_args)
    if _unvisited_in_alt_49[]
        _unvisited_in_alt_49 = glam_release!(_unvisited_in_alt_49, glam_args)
    else
        _unvisited_in_alt_49 = glam_release!(_unvisited_in_alt_49, glam_args)
    end
    if __frontier_0_in_dense_52[]
        __frontier_0_in_dense_52 = glam_release!(__frontier_0_in_dense_52, glam_args)
    else
        __frontier_0_in_dense_52 = glam_release!(__frontier_0_in_dense_52, glam_args)
    end
    return (level, )
end

function glam_call(sources, perms, targets, args...)
    empty!(GLAM_TRANSPOSES)
    empty!(GLAM_PROVIDED)
    glam_register_transposes!(sources, perms, targets)
    results = bfs(args...)
    empty!(GLAM_TRANSPOSES)
    empty!(GLAM_PROVIDED)
    return results
end

end
