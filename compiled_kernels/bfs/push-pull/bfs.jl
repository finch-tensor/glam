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
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), source :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#2749 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#2749, G, source
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Scalar{0, Int64}(0)
        v2 = Finch.Scalar{0, Int64}(0)
    Finch.@finch_kernel function kernel_120202c746524024abfccba8d5ce31fe_scalars(v0,v1,v2)
        v2[] := finch_size(v0,0)
        return v2,v0,v1
    end
end)

function kernel_120202c746524024abfccba8d5ce31fe(v0, v1, v2)
    glam_s_v1 = Finch.Scalar{0, Int64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_results = kernel_120202c746524024abfccba8d5ce31fe_scalars(v0, glam_s_v1, glam_s_v2)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    return map(x -> x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 1
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), source :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#2750 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#2750, G, frontier, source
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Scalar{0, Int64}(0)
        v3 = Finch.Scalar{0, Int64}(0)
    Finch.@finch_kernel function kernel_5ac26a1cce664bcc9c6d2e595f11b4a0_scalars(v0,v1,v2,v3)
        v3[] := finch_size(v0,0)
        return v3,v0,v1,v2
    end
end)

function kernel_5ac26a1cce664bcc9c6d2e595f11b4a0(v0, v1, v2, v3)
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0, Int64}(glam_scalar_value(v3))
    glam_results = kernel_5ac26a1cce664bcc9c6d2e595f11b4a0_scalars(v0, v1, glam_s_v2, glam_s_v3)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    return map(x -> x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 2
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), source :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#2751 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#2751, G, frontier, level, source
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v3 = Finch.Scalar{0, Int64}(0)
        v4 = Finch.Scalar{0, Int64}(0)
    Finch.@finch_kernel function kernel_dfc0a6db314349dbaccf63a005308dbb_scalars(v0,v1,v2,v3,v4)
        v4[] := finch_size(v0,0)
        return v4,v0,v1,v2,v3
    end
end)

function kernel_dfc0a6db314349dbaccf63a005308dbb(v0, v1, v2, v3, v4)
    glam_s_v3 = Finch.Scalar{0, Int64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0, Int64}(glam_scalar_value(v4))
    glam_results = kernel_dfc0a6db314349dbaccf63a005308dbb_scalars(v0, v1, v2, glam_s_v3, glam_s_v4)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    return map(x -> x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 3
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), source :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#2752 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_nnz_count#2776 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#2752, G, frontier, level, level_idx, nonempty, unvisited, #unvisited_nnz_count#2776
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Scalar{0, Int64}(0)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v5 = Finch.Scalar{0, Int64}(0)
        v6 = Finch.Scalar{false, Bool}(false)
        v7 = Finch.Scalar{0, Int64}(0)
        v8 = Finch.Scalar{0, Int64}(0)
        v10 = 1
    Finch.@finch_kernel function kernel_d4bb6b7e6f6b43749242571927913f11_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v10)
        if !isequal(true,false)
            v0[identity(v1[] + 1)] <<Finch.initwrite(false)>>= true
        end
        v8 .= 0
        for v14 = 1:v10
            v2[v14] := true
            v8[] += !isequal(true,false)
        end
        v5[] := 1
        v6[] := true
        v7[] := finch_size(v0,0)
        return v7,v3,v0,v4,v5,v6,v2,v8
    end
end)

function kernel_d4bb6b7e6f6b43749242571927913f11(v0, v1, v2, v3, v4, v5, v6, v7, v8, v10)
    glam_s_v1 = Finch.Scalar{0, Int64}(glam_scalar_value(v1))
    glam_s_v5 = Finch.Scalar{0, Int64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0, Int64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_results = kernel_d4bb6b7e6f6b43749242571927913f11_scalars(v0, glam_s_v1, v2, v3, v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, v10)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    return map(x -> x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 4
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#2756_stored#2760 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#2756 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2758 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2748 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #init_arg#2765 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#2756_stored#2760, #G_T#2756, #G_stored#2758, #frontier#2748, #init_arg#2765, G, frontier, level, level_idx, nonempty, unvisited
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v7 = Finch.Scalar{0, Int64}(0)
        v8 = Finch.Scalar{false, Bool}(false)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Scalar{0, Int64}(0)
    Finch.@finch_kernel function kernel_824001e2aef946d3a65dc5238de2cb30_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v10[] := finch_size(v0,0)
        return v1,v2,v3,v4,v10,v5,v0,v6,v7,v8,v9
    end
end)

function kernel_824001e2aef946d3a65dc5238de2cb30(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10)
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v7 = Finch.Scalar{0, Int64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{false, Bool}(glam_scalar_value(v8))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_results = kernel_824001e2aef946d3a65dc5238de2cb30_scalars(v0, glam_s_v1, v2, glam_s_v3, v4, v5, v6, glam_s_v7, glam_s_v8, v9, glam_s_v10)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v10, glam_s_v10)
    return map(x -> x === glam_s_v10 ? v10 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v3 ? v3 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 5
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2756_stored#2760 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#2756 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2758 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2748 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2764 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_in_dense#2766 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#2774 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#2756_stored#2760, #G_T#2756, #G_stored#2758, #frontier#2748, #frontier_alt#2764, #frontier_in_dense#2766, #init_arg#2774, G, frontier, level, level_idx, nonempty, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = Finch.Scalar{false, Bool}(false)
        v11 = Finch.Scalar{false, Bool}(false)
        v12 = Finch.Scalar{0, Int64}(0)
    Finch.@finch_kernel function kernel_3ad5d103b2d24794b44bd12b0323ba24_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v11[] := false
        v12[] := finch_size(v0,0)
        return v1,v2,v3,v4,v5,v11,v12,v6,v7,v8,v9,v10,v0
    end
end)

function kernel_3ad5d103b2d24794b44bd12b0323ba24(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12)
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{false, Bool}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_results = kernel_3ad5d103b2d24794b44bd12b0323ba24_scalars(v0, glam_s_v1, v2, glam_s_v3, v4, v5, v6, v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    return map(x -> x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v3 ? v3 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 6
# arguments: #frontier#2748 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#2756_stored#2760 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#2756 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2758 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#2764 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#2766 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#2773 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2775 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#2797 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#2756_stored#2760, #G_T#2756, #G_stored#2758, #frontier#2748, #frontier_alt#2764, #frontier_in_dense#2766, #init_arg#2797, #unvisited_alt#2773, #unvisited_in_dense#2775, G, frontier, level, level_idx, nonempty, unvisited
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v5 = Finch.Scalar{false, Bool}(false)
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = Finch.Scalar{false, Bool}(false)
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v13 = Finch.Scalar{false, Bool}(false)
        v14 = Finch.Scalar{0, Int64}(0)
    Finch.@finch_kernel function kernel_f20a570eee8f4b029f572c4b0fe5ee4c_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v13[] := true
        v14[] := finch_size(v0,0)
        return v1,v2,v3,v0,v4,v5,v14,v6,v13,v7,v8,v9,v10,v11,v12
    end
end)

function kernel_f20a570eee8f4b029f572c4b0fe5ee4c(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14)
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_s_v13 = Finch.Scalar{false, Bool}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0, Int64}(glam_scalar_value(v14))
    glam_results = kernel_f20a570eee8f4b029f572c4b0fe5ee4c_scalars(v0, glam_s_v1, v2, glam_s_v3, v4, glam_s_v5, v6, v7, v8, v9, glam_s_v10, glam_s_v11, v12, glam_s_v13, glam_s_v14)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    return map(x -> x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v5 ? v5 : x === glam_s_v3 ? v3 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 7
# arguments: ##G_T#2756_stored#2760 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2748_alt#2796 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2756 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2758 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2748 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2764 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#2766 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#2773 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2775 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2748_in_dense#2798 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2756_stored#2760, ##frontier#2748_alt#2796, ##frontier#2748_in_dense#2798, #G_T#2756, #G_stored#2758, #frontier#2748, #frontier_alt#2764, #frontier_in_dense#2766, #unvisited_alt#2773, #unvisited_in_dense#2775, G, frontier, level, level_idx, nonempty, unvisited
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v6 = Finch.Scalar{false, Bool}(false)
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Scalar{false, Bool}(false)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v12 = Finch.Scalar{0, Int64}(0)
        v13 = Finch.Scalar{false, Bool}(false)
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v15 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_3ade012a01d0495280fbe4558ebf2e8a_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v15[] := false
        return v0,v1,v15,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14
    end
end)

function kernel_3ade012a01d0495280fbe4558ebf2e8a(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v8 = Finch.Scalar{false, Bool}(glam_scalar_value(v8))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{false, Bool}(glam_scalar_value(v13))
    glam_s_v15 = Finch.Scalar{false, Bool}(glam_scalar_value(v15))
    glam_results = kernel_3ade012a01d0495280fbe4558ebf2e8a_scalars(glam_s_v0, v1, v2, glam_s_v3, v4, v5, glam_s_v6, v7, glam_s_v8, v9, v10, v11, glam_s_v12, glam_s_v13, v14, glam_s_v15)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v15, glam_s_v15)
    return map(x -> x === glam_s_v15 ? v15 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v8 ? v8 : x === glam_s_v6 ? v6 : x === glam_s_v3 ? v3 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 8
# arguments: #unvisited_stored#2778 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#2764 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2756_stored#2760 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2820 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2848 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2748_alt#2796 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2756 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2758 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2801 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2840 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2748 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2773 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_est#2779 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_use_dense#2777 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2756_stored#2760, ##G_T#2756_stored#2808, ##G_T#2756_stored#2820, ##G_T#2756_stored#2834, ##G_T#2756_stored#2848, ##frontier#2748_alt#2796, #G_T#2756, #G_stored#2758, #G_stored#2801, #G_stored#2813, #G_stored#2826, #G_stored#2840, #frontier#2748, #frontier_alt#2764, #unvisited_alt#2773, #unvisited_use_dense#2777, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v20 = Finch.Scalar{0, Int64}(0)
        v21 = Finch.Scalar{0.0, Float64}(0.0)
        v22 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_413592553d704f7b8759dac9f7772d61_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        v21[] := min(min(v0[],max(finch_size(v1,0),1)),finch_size(v2,0))
        v22[] := (v21[] > (0.04 * finch_size(v2,0)))
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v1,v16,v22,v17,v18,v19,v20,v2
    end
end)

function kernel_413592553d704f7b8759dac9f7772d61(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v20 = Finch.Scalar{0, Int64}(glam_scalar_value(v20))
    glam_s_v21 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v21))
    glam_s_v22 = Finch.Scalar{false, Bool}(glam_scalar_value(v22))
    glam_results = kernel_413592553d704f7b8759dac9f7772d61_scalars(glam_s_v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, v16, v17, v18, v19, glam_s_v20, glam_s_v21, glam_s_v22)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v20, glam_s_v20)
    glam_scalar_store!(v21, glam_s_v21)
    glam_scalar_store!(v22, glam_s_v22)
    return map(x -> x === glam_s_v22 ? v22 : x === glam_s_v21 ? v21 : x === glam_s_v20 ? v20 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 9
# arguments: level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #frontier_alt#2764 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2756_stored#2760 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2820 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2848 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2748_alt#2796 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2756 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2758 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2801 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2840 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2748 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2773 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_nnz_count#2776 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_nnz_delta#3172 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#2756_stored#2760, ##G_T#2756_stored#2808, ##G_T#2756_stored#2820, ##G_T#2756_stored#2834, ##G_T#2756_stored#2848, ##frontier#2748_alt#2796, #G_T#2756, #G_stored#2758, #G_stored#2801, #G_stored#2813, #G_stored#2826, #G_stored#2840, #frontier#2748, #frontier_alt#2764, #unvisited_alt#2773, G, frontier, level, level_idx, unvisited, #unvisited_nnz_count#2776
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Scalar{0, Int64}(0)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Scalar{0.0, Float64}(0.0)
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v20 = Finch.Scalar{0, Int64}(0)
        v21 = Finch.Scalar{0, Int64}(0)
        v22 = 1
    Finch.@finch_kernel function kernel_08b2d767f7fe42f3b3680f04e4c08ddf_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        v21 .= 0
        for v33 = 1:v22
            let v34 = v1[v33]
                v0[v33] |= (v34 * v2[])
                v21[] += Finch.and(v3[v33],v34)
            end
        end
        v20[] += -(v21[])
        for v35 = 1:v22
            v3[v35] &= !(v1[v35])
        end
        return v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v1,v17,v18,v19,v0,v2,v3,v20
    end
end)

function kernel_08b2d767f7fe42f3b3680f04e4c08ddf(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22)
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v15))
    glam_s_v20 = Finch.Scalar{0, Int64}(glam_scalar_value(v20))
    glam_s_v21 = Finch.Scalar{0, Int64}(glam_scalar_value(v21))
    glam_results = kernel_08b2d767f7fe42f3b3680f04e4c08ddf_scalars(v0, v1, glam_s_v2, v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, v9, v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, v16, v17, v18, v19, glam_s_v20, glam_s_v21, v22)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v20, glam_s_v20)
    glam_scalar_store!(v21, glam_s_v21)
    return map(x -> x === glam_s_v21 ? v21 : x === glam_s_v20 ? v20 : x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 10
# arguments: #unvisited_stored#2780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2756_stored#2760 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2820 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2848 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2748_alt#2796 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2756 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2758 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2801 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2840 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2748 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2764 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2773 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_use_dense#2777 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_to_sparse#2781 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2756_stored#2760, ##G_T#2756_stored#2808, ##G_T#2756_stored#2820, ##G_T#2756_stored#2834, ##G_T#2756_stored#2848, ##frontier#2748_alt#2796, #G_T#2756, #G_stored#2758, #G_stored#2801, #G_stored#2813, #G_stored#2826, #G_stored#2840, #frontier#2748, #frontier_alt#2764, #unvisited_alt#2773, #unvisited_to_sparse#2781, #unvisited_use_dense#2777, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v20 = Finch.Scalar{0, Int64}(0)
        v21 = Finch.Scalar{false, Bool}(false)
        v22 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_a0c036ad82574f29876c56561ad1c0fa_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        v21[] := (v0[] > (0.04 * finch_size(v1,0)))
        v22 .= false
        v22[] <<Finch.initwrite(false)>>= !(v21[])
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v22,v21,v17,v18,v19,v20,v1
    end
end)

function kernel_a0c036ad82574f29876c56561ad1c0fa(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v20 = Finch.Scalar{0, Int64}(glam_scalar_value(v20))
    glam_s_v21 = Finch.Scalar{false, Bool}(glam_scalar_value(v21))
    glam_s_v22 = Finch.Scalar{false, Bool}(glam_scalar_value(v22))
    glam_results = kernel_a0c036ad82574f29876c56561ad1c0fa_scalars(glam_s_v0, v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, v15, v16, v17, v18, v19, glam_s_v20, glam_s_v21, glam_s_v22)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v20, glam_s_v20)
    glam_scalar_store!(v21, glam_s_v21)
    glam_scalar_store!(v22, glam_s_v22)
    return map(x -> x === glam_s_v22 ? v22 : x === glam_s_v21 ? v21 : x === glam_s_v20 ? v20 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 11
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2756_stored#2760 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2820 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2848 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2748_alt#2796 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2756 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2758 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2801 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2840 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2748 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2764 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_use_dense#2777 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_alt#2773 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2756_stored#2760, ##G_T#2756_stored#2808, ##G_T#2756_stored#2820, ##G_T#2756_stored#2834, ##G_T#2756_stored#2848, ##frontier#2748_alt#2796, #G_T#2756, #G_stored#2758, #G_stored#2801, #G_stored#2813, #G_stored#2826, #G_stored#2840, #frontier#2748, #frontier_alt#2764, #unvisited_alt#2773, #unvisited_use_dense#2777, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v15 = Finch.Scalar{false, Bool}(false)
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v19 = Finch.Scalar{0, Int64}(0)
        v20 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v21 = 1
    Finch.@finch_kernel function kernel_5be20b66a93344faa511fc44eb1fd8e7_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        v20 .= false
        for v32 = 1:v21
            let v33 = v0[v32]
                if !isequal(v33,false)
                    v20[v32] <<Finch.initwrite(false)>>= v33
                end
            end
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v20,v15,v16,v17,v18,v19,v0
    end
end)

function kernel_5be20b66a93344faa511fc44eb1fd8e7(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21)
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v15 = Finch.Scalar{false, Bool}(glam_scalar_value(v15))
    glam_s_v19 = Finch.Scalar{0, Int64}(glam_scalar_value(v19))
    glam_results = kernel_5be20b66a93344faa511fc44eb1fd8e7_scalars(v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, glam_s_v15, v16, v17, v18, glam_s_v19, v20, v21)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v19, glam_s_v19)
    return map(x -> x === glam_s_v19 ? v19 : x === glam_s_v15 ? v15 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 12
# arguments: level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #frontier_alt#2764 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2756_stored#2760 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2820 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2848 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2748_alt#2796 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2756 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2758 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2801 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2840 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2748 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_use_dense#2777 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2773 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2756_stored#2760, ##G_T#2756_stored#2808, ##G_T#2756_stored#2820, ##G_T#2756_stored#2834, ##G_T#2756_stored#2848, ##frontier#2748_alt#2796, #G_T#2756, #G_stored#2758, #G_stored#2801, #G_stored#2813, #G_stored#2826, #G_stored#2840, #frontier#2748, #frontier_alt#2764, #unvisited_alt#2773, #unvisited_use_dense#2777, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Scalar{0, Int64}(0)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Scalar{0.0, Float64}(0.0)
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = Finch.Scalar{false, Bool}(false)
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v20 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v21 = 1
    Finch.@finch_kernel function kernel_894dba947d41453591e728126a7d3633_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        v20 .= false
        for v32 = 1:v21
            let v33 = v3[v32]
                let v34 = v1[v32]
                    v0[v32] |= (v34 * v2[])
                    if !isequal(Finch.and(v33,!(v34)),false)
                        v20[v32] <<Finch.initwrite(false)>>= Finch.and(v33,!(v34))
                    end
                end
            end
        end
        return v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v1,v20,v17,v18,v19,v0,v2,v3
    end
end)

function kernel_894dba947d41453591e728126a7d3633(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21)
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v15))
    glam_s_v17 = Finch.Scalar{false, Bool}(glam_scalar_value(v17))
    glam_results = kernel_894dba947d41453591e728126a7d3633_scalars(v0, v1, glam_s_v2, v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, v9, v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, v16, glam_s_v17, v18, v19, v20, v21)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v17, glam_s_v17)
    return map(x -> x === glam_s_v17 ? v17 : x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 13
# arguments: ##unvisited_alt#2773_stored#2782 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#2764 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2756_stored#2760 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2820 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2848 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2748_alt#2796 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2756 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2758 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2801 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2840 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2748 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2773 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_est#2783 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_use_dense#2777 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2756_stored#2760, ##G_T#2756_stored#2808, ##G_T#2756_stored#2820, ##G_T#2756_stored#2834, ##G_T#2756_stored#2848, ##frontier#2748_alt#2796, #G_T#2756, #G_stored#2758, #G_stored#2801, #G_stored#2813, #G_stored#2826, #G_stored#2840, #frontier#2748, #frontier_alt#2764, #unvisited_alt#2773, #unvisited_use_dense#2777, G, frontier, level, level_idx, unvisited
# reuses kernel_413592553d704f7b8759dac9f7772d61

# block kernel 14
# arguments: level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #frontier_alt#2764 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_alt#2773 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#2756_stored#2760 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2820 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2848 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2748_alt#2796 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2756 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2758 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2801 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2840 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2748 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_nnz_count#2776 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#2756_stored#2760, ##G_T#2756_stored#2808, ##G_T#2756_stored#2820, ##G_T#2756_stored#2834, ##G_T#2756_stored#2848, ##frontier#2748_alt#2796, #G_T#2756, #G_stored#2758, #G_stored#2801, #G_stored#2813, #G_stored#2826, #G_stored#2840, #frontier#2748, #frontier_alt#2764, #unvisited_alt#2773, G, frontier, level, level_idx, unvisited, #unvisited_nnz_count#2776
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Scalar{0, Int64}(0)
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Scalar{0.0, Float64}(0.0)
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v20 = Finch.Scalar{0, Int64}(0)
        v21 = 1
    Finch.@finch_kernel function kernel_f8079a991e8a472cb17f56439191bdc7_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        v19 .= false
        v20 .= 0
        for v32 = 1:v21
            let v33 = v3[v32]
                let v34 = v1[v32]
                    v0[v32] |= (v34 * v2[])
                    v19[v32] <<Finch.initwrite(false)>>= Finch.and(v33,!(v34))
                    v20[] += !isequal(Finch.and(v33,!(v34)),false)
                end
            end
        end
        return v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v1,v3,v17,v18,v0,v2,v19,v20
    end
end)

function kernel_f8079a991e8a472cb17f56439191bdc7(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21)
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v15))
    glam_s_v20 = Finch.Scalar{0, Int64}(glam_scalar_value(v20))
    glam_results = kernel_f8079a991e8a472cb17f56439191bdc7_scalars(v0, v1, glam_s_v2, v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, v9, v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, v16, v17, v18, v19, glam_s_v20, v21)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v20, glam_s_v20)
    return map(x -> x === glam_s_v20 ? v20 : x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 15
# arguments: #unvisited_stored#2784 :: FiberTensorFType(ElementLevelFType(fv=0.0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2756_stored#2760 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2820 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2848 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2748_alt#2796 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2756 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2758 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2801 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2840 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2748 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2764 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2773 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_use_dense#2777 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_to_sparse#2785 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2756_stored#2760, ##G_T#2756_stored#2808, ##G_T#2756_stored#2820, ##G_T#2756_stored#2834, ##G_T#2756_stored#2848, ##frontier#2748_alt#2796, #G_T#2756, #G_stored#2758, #G_stored#2801, #G_stored#2813, #G_stored#2826, #G_stored#2840, #frontier#2748, #frontier_alt#2764, #unvisited_alt#2773, #unvisited_to_sparse#2785, #unvisited_use_dense#2777, G, frontier, level, level_idx, unvisited
# reuses kernel_a0c036ad82574f29876c56561ad1c0fa

# block kernel 16
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2756_stored#2760 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2820 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2848 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2748_alt#2796 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2756 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2758 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2801 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2840 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2748 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2764 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_use_dense#2777 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_alt#2773 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2756_stored#2760, ##G_T#2756_stored#2808, ##G_T#2756_stored#2820, ##G_T#2756_stored#2834, ##G_T#2756_stored#2848, ##frontier#2748_alt#2796, #G_T#2756, #G_stored#2758, #G_stored#2801, #G_stored#2813, #G_stored#2826, #G_stored#2840, #frontier#2748, #frontier_alt#2764, #unvisited_alt#2773, #unvisited_use_dense#2777, G, frontier, level, level_idx, unvisited
# reuses kernel_5be20b66a93344faa511fc44eb1fd8e7

# block kernel 17
# arguments: level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #frontier_alt#2764 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_alt#2773 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#2756_stored#2760 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2820 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2848 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2748_alt#2796 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2756 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2758 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2801 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2840 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2748 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_use_dense#2777 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2756_stored#2760, ##G_T#2756_stored#2808, ##G_T#2756_stored#2820, ##G_T#2756_stored#2834, ##G_T#2756_stored#2848, ##frontier#2748_alt#2796, #G_T#2756, #G_stored#2758, #G_stored#2801, #G_stored#2813, #G_stored#2826, #G_stored#2840, #frontier#2748, #frontier_alt#2764, #unvisited_alt#2773, #unvisited_use_dense#2777, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Scalar{0, Int64}(0)
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Scalar{0.0, Float64}(0.0)
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = Finch.Scalar{false, Bool}(false)
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v21 = 1
    Finch.@finch_kernel function kernel_4142854fbe9346d1bfa87e8344210ccc_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        for v32 = 1:v21
            let v33 = v1[v32]
                v0[v32] |= (v33 * v2[])
                v3[v32] &= !(v33)
            end
        end
        return v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v1,v3,v17,v18,v19,v0,v2,v20
    end
end)

function kernel_4142854fbe9346d1bfa87e8344210ccc(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21)
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v15))
    glam_s_v17 = Finch.Scalar{false, Bool}(glam_scalar_value(v17))
    glam_results = kernel_4142854fbe9346d1bfa87e8344210ccc_scalars(v0, v1, glam_s_v2, v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, v9, v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, v16, glam_s_v17, v18, v19, v20, v21)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v17, glam_s_v17)
    return map(x -> x === glam_s_v17 ? v17 : x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 18
# arguments: #unvisited_use_dense#2777 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#2756_stored#2760 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2820 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2848 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2748_alt#2796 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2756 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2758 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2801 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2840 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2748 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2764 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2773 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2775 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2756_stored#2760, ##G_T#2756_stored#2808, ##G_T#2756_stored#2820, ##G_T#2756_stored#2834, ##G_T#2756_stored#2848, ##frontier#2748_alt#2796, #G_T#2756, #G_stored#2758, #G_stored#2801, #G_stored#2813, #G_stored#2826, #G_stored#2840, #frontier#2748, #frontier_alt#2764, #unvisited_alt#2773, #unvisited_in_dense#2775, #unvisited_use_dense#2777, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Scalar{false, Bool}(false)
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v15 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v19 = Finch.Scalar{0, Int64}(0)
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v21 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_be39f1833bf04210ba037c399506a53d_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        v21 .= false
        v21[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v21,v0,v16,v17,v18,v19,v20
    end
end)

function kernel_be39f1833bf04210ba037c399506a53d(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v19 = Finch.Scalar{0, Int64}(glam_scalar_value(v19))
    glam_s_v21 = Finch.Scalar{false, Bool}(glam_scalar_value(v21))
    glam_results = kernel_be39f1833bf04210ba037c399506a53d_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, v15, v16, v17, v18, glam_s_v19, v20, glam_s_v21)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v19, glam_s_v19)
    glam_scalar_store!(v21, glam_s_v21)
    return map(x -> x === glam_s_v21 ? v21 : x === glam_s_v19 ? v19 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 19
# arguments: #frontier_stored#2757 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2758 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#2759 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#2756 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_T#2756_stored#2760 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#2764 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2756_stored#2808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2820 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2848 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2748_alt#2796 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_stored#2801 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2840 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2748 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2773 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2775 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #push_pull_cost#2761 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#2762 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#2763 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2756_stored#2760, ##G_T#2756_stored#2808, ##G_T#2756_stored#2820, ##G_T#2756_stored#2834, ##G_T#2756_stored#2848, ##frontier#2748_alt#2796, #G_T#2756, #G_stored#2758, #G_stored#2801, #G_stored#2813, #G_stored#2826, #G_stored#2840, #frontier#2748, #frontier_alt#2764, #push_pull_condition#2763, #unvisited_alt#2773, #unvisited_in_dense#2775, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Scalar{0.0, Float64}(0.0)
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v18 = Finch.Scalar{false, Bool}(false)
        v19 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v21 = Finch.Scalar{0, Int64}(0)
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v23 = Finch.Scalar{0.0, Float64}(0.0)
        v24 = Finch.Scalar{0.0, Float64}(0.0)
        v25 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_6113a0d7713243abb8adb7647a2bff9b_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25)
        v23[] := (max(min(v0[],finch_size(v1,0)),1) * max(min(v2[],v3[]),1))
        v24[] := (max(min(finch_size(v4,0),v3[]),1) * max(min(min(v0[],v5[]),(finch_size(v6,0) / max(max(v0[],v5[]),1))),1))
        v25[] := (v23[] <= v24[])
        return v5,v7,v8,v9,v10,v11,v4,v2,v12,v13,v14,v15,v16,v6,v25,v17,v18,v1,v19,v20,v21,v22
    end
end)

function kernel_6113a0d7713243abb8adb7647a2bff9b(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v15))
    glam_s_v18 = Finch.Scalar{false, Bool}(glam_scalar_value(v18))
    glam_s_v21 = Finch.Scalar{0, Int64}(glam_scalar_value(v21))
    glam_s_v23 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v23))
    glam_s_v24 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v24))
    glam_s_v25 = Finch.Scalar{false, Bool}(glam_scalar_value(v25))
    glam_results = kernel_6113a0d7713243abb8adb7647a2bff9b_scalars(glam_s_v0, v1, glam_s_v2, glam_s_v3, v4, glam_s_v5, v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10, v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, v16, v17, glam_s_v18, v19, v20, glam_s_v21, v22, glam_s_v23, glam_s_v24, glam_s_v25)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v18, glam_s_v18)
    glam_scalar_store!(v21, glam_s_v21)
    glam_scalar_store!(v23, glam_s_v23)
    glam_scalar_store!(v24, glam_s_v24)
    glam_scalar_store!(v25, glam_s_v25)
    return map(x -> x === glam_s_v25 ? v25 : x === glam_s_v24 ? v24 : x === glam_s_v23 ? v23 : x === glam_s_v21 ? v21 : x === glam_s_v18 ? v18 : x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v5 ? v5 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 20
# arguments: #frontier_alt#2764 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2801 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#2802 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2748_alt#2796 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2756_stored#2760 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2820 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2848 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#2756 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2758 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2840 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2748 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2773 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2775 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2748_est#2803 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2748_use_dense#2800 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2756_stored#2760, ##G_T#2756_stored#2808, ##G_T#2756_stored#2820, ##G_T#2756_stored#2834, ##G_T#2756_stored#2848, ##frontier#2748_alt#2796, ##frontier#2748_use_dense#2800, #G_T#2756, #G_stored#2758, #G_stored#2801, #G_stored#2813, #G_stored#2826, #G_stored#2840, #frontier#2748, #frontier_alt#2764, #unvisited_alt#2773, #unvisited_in_dense#2775, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = Finch.Scalar{false, Bool}(false)
        v18 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v20 = Finch.Scalar{0, Int64}(0)
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v22 = Finch.Scalar{0.0, Float64}(0.0)
        v23 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_d853ad57eb9a410fad064440781082c0_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
        v22[] := min((max(min(finch_size(v0,0),finch_size(v1,0)),1) * max(min(v2[],v3[]),1)),finch_size(v4,0))
        v23[] := (v22[] > (0.04 * finch_size(v4,0)))
        return v5,v6,v7,v8,v9,v4,v23,v10,v11,v2,v12,v13,v14,v15,v0,v16,v17,v1,v18,v19,v20,v21
    end
end)

function kernel_d853ad57eb9a410fad064440781082c0(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23)
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v17 = Finch.Scalar{false, Bool}(glam_scalar_value(v17))
    glam_s_v20 = Finch.Scalar{0, Int64}(glam_scalar_value(v20))
    glam_s_v22 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v22))
    glam_s_v23 = Finch.Scalar{false, Bool}(glam_scalar_value(v23))
    glam_results = kernel_d853ad57eb9a410fad064440781082c0_scalars(v0, v1, glam_s_v2, glam_s_v3, v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, v16, glam_s_v17, v18, v19, glam_s_v20, v21, glam_s_v22, glam_s_v23)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v17, glam_s_v17)
    glam_scalar_store!(v20, glam_s_v20)
    glam_scalar_store!(v22, glam_s_v22)
    glam_scalar_store!(v23, glam_s_v23)
    return map(x -> x === glam_s_v23 ? v23 : x === glam_s_v22 ? v22 : x === glam_s_v20 ? v20 : x === glam_s_v17 ? v17 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 21
# arguments: #frontier_alt#2764 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2756_stored#2760 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2820 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2848 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#2756 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2758 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2801 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2840 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2748 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2773 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2775 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#2748_alt#2796 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ###frontier#2748_alt#2796_nnz_count#2799 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#2756_stored#2760, ##G_T#2756_stored#2808, ##G_T#2756_stored#2820, ##G_T#2756_stored#2834, ##G_T#2756_stored#2848, ##frontier#2748_alt#2796, #G_T#2756, #G_stored#2758, #G_stored#2801, #G_stored#2813, #G_stored#2826, #G_stored#2840, #frontier#2748, #frontier_alt#2764, #unvisited_alt#2773, #unvisited_in_dense#2775, G, frontier, level, level_idx, unvisited, ###frontier#2748_alt#2796_nnz_count#2799
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v16 = Finch.Scalar{false, Bool}(false)
        v17 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v19 = Finch.Scalar{0, Int64}(0)
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v21 = Finch.Scalar{0, Int64}(0)
        v22 = 1
        v24 = 1
    Finch.@finch_kernel function kernel_25e6e930e76048bbb1dba6e6cf278fcc_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v24)
        v20 .= false
        for v33 = 1:v22
            let v34 = v0[v33]
                if !isequal(v34,false)
                    for v35 = 1:v24
                        v20[v35] |= Finch.and(Finch.and(v34,v1[v35,v33]),v2[v35])
                    end
                end
            end
        end
        v21 .= 0
        for v36 = 1:v24
            v21[] += !isequal(v20[v36],false)
        end
        return v3,v4,v5,v6,v7,v20,v8,v9,v10,v11,v12,v13,v14,v0,v15,v16,v1,v17,v18,v19,v2,v21
    end
end)

function kernel_25e6e930e76048bbb1dba6e6cf278fcc(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v24)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v16 = Finch.Scalar{false, Bool}(glam_scalar_value(v16))
    glam_s_v19 = Finch.Scalar{0, Int64}(glam_scalar_value(v19))
    glam_s_v21 = Finch.Scalar{0, Int64}(glam_scalar_value(v21))
    glam_results = kernel_25e6e930e76048bbb1dba6e6cf278fcc_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, v15, glam_s_v16, v17, v18, glam_s_v19, v20, glam_s_v21, v22, v24)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v16, glam_s_v16)
    glam_scalar_store!(v19, glam_s_v19)
    glam_scalar_store!(v21, glam_s_v21)
    return map(x -> x === glam_s_v21 ? v21 : x === glam_s_v19 ? v19 : x === glam_s_v16 ? v16 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 22
# arguments: ###frontier#2748_alt#2796_stored#2804 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2748_alt#2796 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2756_stored#2760 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2820 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2848 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#2756 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2758 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2801 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2840 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2748 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2764 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2773 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2775 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2748_use_dense#2800 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#2748_to_sparse#2805 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2756_stored#2760, ##G_T#2756_stored#2808, ##G_T#2756_stored#2820, ##G_T#2756_stored#2834, ##G_T#2756_stored#2848, ##frontier#2748_alt#2796, ##frontier#2748_to_sparse#2805, ##frontier#2748_use_dense#2800, #G_T#2756, #G_stored#2758, #G_stored#2801, #G_stored#2813, #G_stored#2826, #G_stored#2840, #frontier#2748, #frontier_alt#2764, #unvisited_alt#2773, #unvisited_in_dense#2775, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v15 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v16 = Finch.Scalar{false, Bool}(false)
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v20 = Finch.Scalar{0, Int64}(0)
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v22 = Finch.Scalar{false, Bool}(false)
        v23 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_cc6234475c1c416e80d725f70c03bfef_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
        v22[] := (v0[] > (0.04 * finch_size(v1,0)))
        v23 .= false
        v23[] <<Finch.initwrite(false)>>= !(v22[])
        return v2,v3,v4,v5,v6,v1,v23,v22,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21
    end
end)

function kernel_cc6234475c1c416e80d725f70c03bfef(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v16 = Finch.Scalar{false, Bool}(glam_scalar_value(v16))
    glam_s_v20 = Finch.Scalar{0, Int64}(glam_scalar_value(v20))
    glam_s_v22 = Finch.Scalar{false, Bool}(glam_scalar_value(v22))
    glam_s_v23 = Finch.Scalar{false, Bool}(glam_scalar_value(v23))
    glam_results = kernel_cc6234475c1c416e80d725f70c03bfef_scalars(glam_s_v0, v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, v15, glam_s_v16, v17, v18, v19, glam_s_v20, v21, glam_s_v22, glam_s_v23)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v16, glam_s_v16)
    glam_scalar_store!(v20, glam_s_v20)
    glam_scalar_store!(v22, glam_s_v22)
    glam_scalar_store!(v23, glam_s_v23)
    return map(x -> x === glam_s_v23 ? v23 : x === glam_s_v22 ? v22 : x === glam_s_v20 ? v20 : x === glam_s_v16 ? v16 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 23
# arguments: ##frontier#2748_alt#2796 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2756_stored#2760 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2820 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2848 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2748_use_dense#2800 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2756 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2758 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2801 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2840 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#2764 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2773 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2775 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier#2748 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2756_stored#2760, ##G_T#2756_stored#2808, ##G_T#2756_stored#2820, ##G_T#2756_stored#2834, ##G_T#2756_stored#2848, ##frontier#2748_alt#2796, ##frontier#2748_use_dense#2800, #G_T#2756, #G_stored#2758, #G_stored#2801, #G_stored#2813, #G_stored#2826, #G_stored#2840, #frontier#2748, #frontier_alt#2764, #unvisited_alt#2773, #unvisited_in_dense#2775, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{false, Bool}(false)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = Finch.Scalar{false, Bool}(false)
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v19 = Finch.Scalar{0, Int64}(0)
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v21 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v22 = 1
    Finch.@finch_kernel function kernel_7cbf224e23264ea4b6767040a91b7746_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        v21 .= false
        for v33 = 1:v22
            let v34 = v0[v33]
                if !isequal(v34,false)
                    v21[v33] <<Finch.initwrite(false)>>= v34
                end
            end
        end
        return v1,v2,v3,v4,v5,v0,v6,v7,v8,v9,v10,v11,v12,v21,v13,v14,v15,v16,v17,v18,v19,v20
    end
end)

function kernel_7cbf224e23264ea4b6767040a91b7746(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22)
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v15 = Finch.Scalar{false, Bool}(glam_scalar_value(v15))
    glam_s_v19 = Finch.Scalar{0, Int64}(glam_scalar_value(v19))
    glam_results = kernel_7cbf224e23264ea4b6767040a91b7746_scalars(v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, glam_s_v15, v16, v17, v18, glam_s_v19, v20, v21, v22)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v19, glam_s_v19)
    return map(x -> x === glam_s_v19 ? v19 : x === glam_s_v15 ? v15 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 24
# arguments: #frontier_alt#2764 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2756_stored#2760 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2820 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2848 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2748_alt#2796 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2748_use_dense#2800 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2756 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2758 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2801 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2840 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_alt#2773 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2775 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier#2748 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2756_stored#2760, ##G_T#2756_stored#2808, ##G_T#2756_stored#2820, ##G_T#2756_stored#2834, ##G_T#2756_stored#2848, ##frontier#2748_alt#2796, ##frontier#2748_use_dense#2800, #G_T#2756, #G_stored#2758, #G_stored#2801, #G_stored#2813, #G_stored#2826, #G_stored#2840, #frontier#2748, #frontier_alt#2764, #unvisited_alt#2773, #unvisited_in_dense#2775, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v9 = Finch.Scalar{false, Bool}(false)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Scalar{0.0, Float64}(0.0)
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = Finch.Scalar{false, Bool}(false)
        v18 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v20 = Finch.Scalar{0, Int64}(0)
        v21 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v22 = 1
        v24 = 1
    Finch.@finch_kernel function kernel_14e36136bafd4ad0ae2f519003eb8846_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v24)
        v21 .= false
        for v33 = 1:v22
            let v34 = v0[v33]
                if !isequal(v34,false)
                    for v35 = 1:v24
                        let v36 = v2[v35]
                            let v37 = v1[v35,v33]
                                if !isequal(Finch.and(Finch.and(v34,v37),v36),false)
                                    v21[v35] |= Finch.and(Finch.and(v34,v37),v36)
                                end
                            end
                        end
                    end
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v21,v0,v16,v17,v1,v18,v19,v20,v2
    end
end)

function kernel_14e36136bafd4ad0ae2f519003eb8846(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v24)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v9 = Finch.Scalar{false, Bool}(glam_scalar_value(v9))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v15))
    glam_s_v17 = Finch.Scalar{false, Bool}(glam_scalar_value(v17))
    glam_s_v20 = Finch.Scalar{0, Int64}(glam_scalar_value(v20))
    glam_results = kernel_14e36136bafd4ad0ae2f519003eb8846_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, v16, glam_s_v17, v18, v19, glam_s_v20, v21, v22, v24)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v17, glam_s_v17)
    glam_scalar_store!(v20, glam_s_v20)
    return map(x -> x === glam_s_v20 ? v20 : x === glam_s_v17 ? v17 : x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v9 ? v9 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 25
# arguments: ##frontier#2748_use_dense#2800 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#2756_stored#2760 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2820 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2848 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2748_alt#2796 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2756 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2758 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2801 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2840 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2748 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2764 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2773 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2775 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2748_in_dense#2798 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2756_stored#2760, ##G_T#2756_stored#2808, ##G_T#2756_stored#2820, ##G_T#2756_stored#2834, ##G_T#2756_stored#2848, ##frontier#2748_alt#2796, ##frontier#2748_in_dense#2798, #G_T#2756, #G_stored#2758, #G_stored#2801, #G_stored#2813, #G_stored#2826, #G_stored#2840, #frontier#2748, #frontier_alt#2764, #unvisited_alt#2773, #unvisited_in_dense#2775, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Scalar{false, Bool}(false)
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v15 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v16 = Finch.Scalar{false, Bool}(false)
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v20 = Finch.Scalar{0, Int64}(0)
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v22 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_5b08e45faf2b457bb4eb27fa88280a22_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        v22 .= false
        v22[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v5,v6,v22,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21
    end
end)

function kernel_5b08e45faf2b457bb4eb27fa88280a22(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v16 = Finch.Scalar{false, Bool}(glam_scalar_value(v16))
    glam_s_v20 = Finch.Scalar{0, Int64}(glam_scalar_value(v20))
    glam_s_v22 = Finch.Scalar{false, Bool}(glam_scalar_value(v22))
    glam_results = kernel_5b08e45faf2b457bb4eb27fa88280a22_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, v15, glam_s_v16, v17, v18, v19, glam_s_v20, v21, glam_s_v22)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v16, glam_s_v16)
    glam_scalar_store!(v20, glam_s_v20)
    glam_scalar_store!(v22, glam_s_v22)
    return map(x -> x === glam_s_v22 ? v22 : x === glam_s_v20 ? v20 : x === glam_s_v16 ? v16 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 26
# arguments: #G_T#2756 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_stored#2807 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#2764 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2756_stored#2808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2748_alt#2796 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2756_stored#2760 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2820 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2848 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2758 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2801 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2840 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2748 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2773 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2775 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2748_est#2809 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2748_use_dense#2806 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2756_stored#2760, ##G_T#2756_stored#2808, ##G_T#2756_stored#2820, ##G_T#2756_stored#2834, ##G_T#2756_stored#2848, ##frontier#2748_alt#2796, ##frontier#2748_use_dense#2806, #G_T#2756, #G_stored#2758, #G_stored#2801, #G_stored#2813, #G_stored#2826, #G_stored#2840, #frontier#2748, #frontier_alt#2764, #unvisited_alt#2773, #unvisited_in_dense#2775, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v16 = Finch.Scalar{false, Bool}(false)
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v20 = Finch.Scalar{0, Int64}(0)
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v22 = Finch.Scalar{0.0, Float64}(0.0)
        v23 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_e3e83929e0ec478e887712559b5836ff_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
        v22[] := min((max(min(finch_size(v0,0),v1[]),1) * max(min(min(finch_size(v2,0),v3[]),(finch_size(v2,0) / max(max(finch_size(v2,0),v3[]),1))),1)),finch_size(v4,0))
        v23[] := (v22[] > (0.04 * finch_size(v4,0)))
        return v5,v3,v6,v7,v8,v4,v23,v0,v9,v10,v11,v12,v13,v14,v2,v15,v16,v17,v18,v19,v20,v21
    end
end)

function kernel_e3e83929e0ec478e887712559b5836ff(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23)
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v16 = Finch.Scalar{false, Bool}(glam_scalar_value(v16))
    glam_s_v20 = Finch.Scalar{0, Int64}(glam_scalar_value(v20))
    glam_s_v22 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v22))
    glam_s_v23 = Finch.Scalar{false, Bool}(glam_scalar_value(v23))
    glam_results = kernel_e3e83929e0ec478e887712559b5836ff_scalars(v0, glam_s_v1, v2, glam_s_v3, v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, v15, glam_s_v16, v17, v18, v19, glam_s_v20, v21, glam_s_v22, glam_s_v23)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v16, glam_s_v16)
    glam_scalar_store!(v20, glam_s_v20)
    glam_scalar_store!(v22, glam_s_v22)
    glam_scalar_store!(v23, glam_s_v23)
    return map(x -> x === glam_s_v23 ? v23 : x === glam_s_v22 ? v22 : x === glam_s_v20 ? v20 : x === glam_s_v16 ? v16 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v3 ? v3 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 27
# arguments: #frontier_alt#2764 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2756 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2756_stored#2760 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2820 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2848 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2758 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2801 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2840 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2748 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2773 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2775 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#2748_alt#2796 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ###frontier#2748_alt#2796_nnz_count#2799 :: FiberTensorFType(ElementLevelFType(fv=0)), #short_circuit#4143 :: ShortCircuitScalarFType(_fill_value=StaticFill(False), _element_type=finch.bool)
# produces: ##G_T#2756_stored#2760, ##G_T#2756_stored#2808, ##G_T#2756_stored#2820, ##G_T#2756_stored#2834, ##G_T#2756_stored#2848, ##frontier#2748_alt#2796, #G_T#2756, #G_stored#2758, #G_stored#2801, #G_stored#2813, #G_stored#2826, #G_stored#2840, #frontier#2748, #frontier_alt#2764, #unvisited_alt#2773, #unvisited_in_dense#2775, G, frontier, level, level_idx, unvisited, ###frontier#2748_alt#2796_nnz_count#2799
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = Finch.Scalar{false, Bool}(false)
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v19 = Finch.Scalar{0, Int64}(0)
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v21 = Finch.Scalar{0, Int64}(0)
        v22 = Finch.ShortCircuitScalar{false, Bool}()
        v23 = 1
        v24 = 1
    Finch.@finch_kernel function kernel_35841567990b4d318208fa8349f5762b_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
        v20 .= false
        v21 .= 0
        for v34 = 1:v24
            let v35 = v2[v34]
                if !isequal(v35,false)
                    v22 .= false
                    for v36 = 1:v23
                        v22[] |= Finch.and(Finch.and(v0[v36],v1[v36,v34]),v35)
                    end
                    v20[v34] |= v22[]
                    v21[] += !isequal(v22[],false)
                end
            end
        end
        return v3,v4,v5,v6,v7,v20,v1,v8,v9,v10,v11,v12,v13,v0,v14,v15,v16,v17,v18,v19,v2,v21
    end
end)

function kernel_35841567990b4d318208fa8349f5762b(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v15 = Finch.Scalar{false, Bool}(glam_scalar_value(v15))
    glam_s_v19 = Finch.Scalar{0, Int64}(glam_scalar_value(v19))
    glam_s_v21 = Finch.Scalar{0, Int64}(glam_scalar_value(v21))
    glam_results = kernel_35841567990b4d318208fa8349f5762b_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, glam_s_v15, v16, v17, v18, glam_s_v19, v20, glam_s_v21, v22, v23, v24)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v19, glam_s_v19)
    glam_scalar_store!(v21, glam_s_v21)
    return map(x -> x === glam_s_v21 ? v21 : x === glam_s_v19 ? v19 : x === glam_s_v15 ? v15 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 28
# arguments: ###frontier#2748_alt#2796_stored#2810 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2748_alt#2796 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2756_stored#2760 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2820 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2848 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#2756 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2758 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2801 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2840 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2748 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2764 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2773 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2775 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2748_use_dense#2806 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#2748_to_sparse#2811 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2756_stored#2760, ##G_T#2756_stored#2808, ##G_T#2756_stored#2820, ##G_T#2756_stored#2834, ##G_T#2756_stored#2848, ##frontier#2748_alt#2796, ##frontier#2748_to_sparse#2811, ##frontier#2748_use_dense#2806, #G_T#2756, #G_stored#2758, #G_stored#2801, #G_stored#2813, #G_stored#2826, #G_stored#2840, #frontier#2748, #frontier_alt#2764, #unvisited_alt#2773, #unvisited_in_dense#2775, G, frontier, level, level_idx, unvisited
# reuses kernel_cc6234475c1c416e80d725f70c03bfef

# block kernel 29
# arguments: ##frontier#2748_alt#2796 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2756_stored#2760 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2820 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2848 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2748_use_dense#2806 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2756 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2758 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2801 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2840 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#2764 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2773 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2775 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier#2748 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2756_stored#2760, ##G_T#2756_stored#2808, ##G_T#2756_stored#2820, ##G_T#2756_stored#2834, ##G_T#2756_stored#2848, ##frontier#2748_alt#2796, ##frontier#2748_use_dense#2806, #G_T#2756, #G_stored#2758, #G_stored#2801, #G_stored#2813, #G_stored#2826, #G_stored#2840, #frontier#2748, #frontier_alt#2764, #unvisited_alt#2773, #unvisited_in_dense#2775, G, frontier, level, level_idx, unvisited
# reuses kernel_7cbf224e23264ea4b6767040a91b7746

# block kernel 30
# arguments: #frontier_alt#2764 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2756 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2756_stored#2760 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2820 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2848 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2748_alt#2796 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2748_use_dense#2806 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#2758 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2801 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2840 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_alt#2773 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2775 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier#2748 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #short_circuit#4203 :: ShortCircuitScalarFType(_fill_value=StaticFill(False), _element_type=finch.bool)
# produces: ##G_T#2756_stored#2760, ##G_T#2756_stored#2808, ##G_T#2756_stored#2820, ##G_T#2756_stored#2834, ##G_T#2756_stored#2848, ##frontier#2748_alt#2796, ##frontier#2748_use_dense#2806, #G_T#2756, #G_stored#2758, #G_stored#2801, #G_stored#2813, #G_stored#2826, #G_stored#2840, #frontier#2748, #frontier_alt#2764, #unvisited_alt#2773, #unvisited_in_dense#2775, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v9 = Finch.Scalar{false, Bool}(false)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v16 = Finch.Scalar{false, Bool}(false)
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v20 = Finch.Scalar{0, Int64}(0)
        v21 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v22 = Finch.ShortCircuitScalar{false, Bool}()
        v23 = 1
        v24 = 1
    Finch.@finch_kernel function kernel_b7cbd52391354056a242a0e01ab8a640_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
        v21 .= false
        for v34 = 1:v24
            let v35 = v2[v34]
                if !isequal(v35,false)
                    v22 .= false
                    for v36 = 1:v23
                        v22[] |= Finch.and(Finch.and(v0[v36],v1[v36,v34]),v35)
                    end
                    if !isequal(v22[],false)
                        v21[v34] |= v22[]
                    end
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v1,v10,v11,v12,v13,v14,v21,v0,v15,v16,v17,v18,v19,v20,v2
    end
end)

function kernel_b7cbd52391354056a242a0e01ab8a640(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v9 = Finch.Scalar{false, Bool}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v16 = Finch.Scalar{false, Bool}(glam_scalar_value(v16))
    glam_s_v20 = Finch.Scalar{0, Int64}(glam_scalar_value(v20))
    glam_results = kernel_b7cbd52391354056a242a0e01ab8a640_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, glam_s_v16, v17, v18, v19, glam_s_v20, v21, v22, v23, v24)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v16, glam_s_v16)
    glam_scalar_store!(v20, glam_s_v20)
    return map(x -> x === glam_s_v20 ? v20 : x === glam_s_v16 ? v16 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 31
# arguments: ##frontier#2748_use_dense#2806 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#2756_stored#2760 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2820 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2848 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2748_alt#2796 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2756 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2758 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2801 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2840 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2748 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2764 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2773 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2775 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2748_in_dense#2798 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2756_stored#2760, ##G_T#2756_stored#2808, ##G_T#2756_stored#2820, ##G_T#2756_stored#2834, ##G_T#2756_stored#2848, ##frontier#2748_alt#2796, ##frontier#2748_in_dense#2798, #G_T#2756, #G_stored#2758, #G_stored#2801, #G_stored#2813, #G_stored#2826, #G_stored#2840, #frontier#2748, #frontier_alt#2764, #unvisited_alt#2773, #unvisited_in_dense#2775, G, frontier, level, level_idx, unvisited
# reuses kernel_5b08e45faf2b457bb4eb27fa88280a22

# block kernel 32
# arguments: #frontier_stored#2757 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2758 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#2759 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#2756 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_T#2756_stored#2760 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#2764 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2756_stored#2808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2820 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2848 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2748_alt#2796 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_stored#2801 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2840 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2748 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2773 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2775 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #push_pull_cost#2761 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#2762 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#2763 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2756_stored#2760, ##G_T#2756_stored#2808, ##G_T#2756_stored#2820, ##G_T#2756_stored#2834, ##G_T#2756_stored#2848, ##frontier#2748_alt#2796, #G_T#2756, #G_stored#2758, #G_stored#2801, #G_stored#2813, #G_stored#2826, #G_stored#2840, #frontier#2748, #frontier_alt#2764, #push_pull_condition#2763, #unvisited_alt#2773, #unvisited_in_dense#2775, G, frontier, level, level_idx, unvisited
# reuses kernel_6113a0d7713243abb8adb7647a2bff9b

# block kernel 33
# arguments: #frontier_alt#2764 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##unvisited_alt#2773_stored#2814 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2748_alt#2796 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2756_stored#2760 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2820 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2848 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#2756 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2758 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2801 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2840 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2748 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2773 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2775 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2748_est#2815 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2748_use_dense#2812 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2756_stored#2760, ##G_T#2756_stored#2808, ##G_T#2756_stored#2820, ##G_T#2756_stored#2834, ##G_T#2756_stored#2848, ##frontier#2748_alt#2796, ##frontier#2748_use_dense#2812, #G_T#2756, #G_stored#2758, #G_stored#2801, #G_stored#2813, #G_stored#2826, #G_stored#2840, #frontier#2748, #frontier_alt#2764, #unvisited_alt#2773, #unvisited_in_dense#2775, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = Finch.Scalar{false, Bool}(false)
        v18 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v20 = Finch.Scalar{0, Int64}(0)
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v22 = Finch.Scalar{0.0, Float64}(0.0)
        v23 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_6c884fa6379b4285ae103fce603e8a68_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
        v22[] := min((max(min(finch_size(v0,0),finch_size(v1,0)),1) * max(min(v2[],v3[]),1)),finch_size(v4,0))
        v23[] := (v22[] > (0.04 * finch_size(v4,0)))
        return v5,v6,v7,v8,v9,v4,v23,v10,v11,v12,v2,v13,v14,v15,v0,v16,v17,v1,v18,v19,v20,v21
    end
end)

function kernel_6c884fa6379b4285ae103fce603e8a68(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23)
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v17 = Finch.Scalar{false, Bool}(glam_scalar_value(v17))
    glam_s_v20 = Finch.Scalar{0, Int64}(glam_scalar_value(v20))
    glam_s_v22 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v22))
    glam_s_v23 = Finch.Scalar{false, Bool}(glam_scalar_value(v23))
    glam_results = kernel_6c884fa6379b4285ae103fce603e8a68_scalars(v0, v1, glam_s_v2, glam_s_v3, v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, v16, glam_s_v17, v18, v19, glam_s_v20, v21, glam_s_v22, glam_s_v23)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v17, glam_s_v17)
    glam_scalar_store!(v20, glam_s_v20)
    glam_scalar_store!(v22, glam_s_v22)
    glam_scalar_store!(v23, glam_s_v23)
    return map(x -> x === glam_s_v23 ? v23 : x === glam_s_v22 ? v22 : x === glam_s_v20 ? v20 : x === glam_s_v17 ? v17 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 34
# arguments: #frontier_alt#2764 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#2773 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#2756_stored#2760 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2820 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2848 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#2756 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2758 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2801 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2840 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2748 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2775 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2748_alt#2796 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ###frontier#2748_alt#2796_nnz_count#2799 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#2756_stored#2760, ##G_T#2756_stored#2808, ##G_T#2756_stored#2820, ##G_T#2756_stored#2834, ##G_T#2756_stored#2848, ##frontier#2748_alt#2796, #G_T#2756, #G_stored#2758, #G_stored#2801, #G_stored#2813, #G_stored#2826, #G_stored#2840, #frontier#2748, #frontier_alt#2764, #unvisited_alt#2773, #unvisited_in_dense#2775, G, frontier, level, level_idx, unvisited, ###frontier#2748_alt#2796_nnz_count#2799
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = Finch.Scalar{false, Bool}(false)
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v18 = Finch.Scalar{0, Int64}(0)
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v21 = Finch.Scalar{0, Int64}(0)
        v22 = 1
        v24 = 1
    Finch.@finch_kernel function kernel_e216ac514a4c4d9fa9be1d51a2dc5cac_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v24)
        v20 .= false
        for v33 = 1:v22
            let v34 = v0[v33]
                if !isequal(v34,false)
                    for v35 = 1:v24
                        v20[v35] |= Finch.and(Finch.and(v34,v1[v35,v33]),v2[Finch.follow(v35)])
                    end
                end
            end
        end
        v21 .= 0
        for v36 = 1:v24
            v21[] += !isequal(v20[v36],false)
        end
        return v3,v4,v5,v6,v7,v20,v8,v9,v10,v11,v12,v13,v14,v0,v2,v15,v1,v16,v17,v18,v19,v21
    end
end)

function kernel_e216ac514a4c4d9fa9be1d51a2dc5cac(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v24)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v15 = Finch.Scalar{false, Bool}(glam_scalar_value(v15))
    glam_s_v18 = Finch.Scalar{0, Int64}(glam_scalar_value(v18))
    glam_s_v21 = Finch.Scalar{0, Int64}(glam_scalar_value(v21))
    glam_results = kernel_e216ac514a4c4d9fa9be1d51a2dc5cac_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, glam_s_v15, v16, v17, glam_s_v18, v19, v20, glam_s_v21, v22, v24)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v18, glam_s_v18)
    glam_scalar_store!(v21, glam_s_v21)
    return map(x -> x === glam_s_v21 ? v21 : x === glam_s_v18 ? v18 : x === glam_s_v15 ? v15 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 35
# arguments: ###frontier#2748_alt#2796_stored#2816 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2748_alt#2796 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2756_stored#2760 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2820 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2848 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#2756 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2758 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2801 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2840 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2748 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2764 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2773 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2775 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2748_use_dense#2812 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#2748_to_sparse#2817 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2756_stored#2760, ##G_T#2756_stored#2808, ##G_T#2756_stored#2820, ##G_T#2756_stored#2834, ##G_T#2756_stored#2848, ##frontier#2748_alt#2796, ##frontier#2748_to_sparse#2817, ##frontier#2748_use_dense#2812, #G_T#2756, #G_stored#2758, #G_stored#2801, #G_stored#2813, #G_stored#2826, #G_stored#2840, #frontier#2748, #frontier_alt#2764, #unvisited_alt#2773, #unvisited_in_dense#2775, G, frontier, level, level_idx, unvisited
# reuses kernel_cc6234475c1c416e80d725f70c03bfef

# block kernel 36
# arguments: ##frontier#2748_alt#2796 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2756_stored#2760 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2820 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2848 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2748_use_dense#2812 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2756 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2758 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2801 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2840 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#2764 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2773 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2775 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier#2748 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2756_stored#2760, ##G_T#2756_stored#2808, ##G_T#2756_stored#2820, ##G_T#2756_stored#2834, ##G_T#2756_stored#2848, ##frontier#2748_alt#2796, ##frontier#2748_use_dense#2812, #G_T#2756, #G_stored#2758, #G_stored#2801, #G_stored#2813, #G_stored#2826, #G_stored#2840, #frontier#2748, #frontier_alt#2764, #unvisited_alt#2773, #unvisited_in_dense#2775, G, frontier, level, level_idx, unvisited
# reuses kernel_7cbf224e23264ea4b6767040a91b7746

# block kernel 37
# arguments: #frontier_alt#2764 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#2773 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#2756_stored#2760 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2820 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2848 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2748_alt#2796 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2748_use_dense#2812 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2756 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2758 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2801 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2840 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_in_dense#2775 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier#2748 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2756_stored#2760, ##G_T#2756_stored#2808, ##G_T#2756_stored#2820, ##G_T#2756_stored#2834, ##G_T#2756_stored#2848, ##frontier#2748_alt#2796, ##frontier#2748_use_dense#2812, #G_T#2756, #G_stored#2758, #G_stored#2801, #G_stored#2813, #G_stored#2826, #G_stored#2840, #frontier#2748, #frontier_alt#2764, #unvisited_alt#2773, #unvisited_in_dense#2775, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v9 = Finch.Scalar{false, Bool}(false)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Scalar{0.0, Float64}(0.0)
        v16 = Finch.Scalar{false, Bool}(false)
        v17 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v19 = Finch.Scalar{0, Int64}(0)
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v21 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v22 = 1
        v24 = 1
    Finch.@finch_kernel function kernel_7bdf0ffa4d60400daa83bd6f0e09bf46_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v24)
        v21 .= false
        for v33 = 1:v22
            let v34 = v0[v33]
                if !isequal(v34,false)
                    for v35 = 1:v24
                        let v36 = v2[Finch.follow(v35)]
                            let v37 = v1[v35,v33]
                                if !isequal(Finch.and(Finch.and(v34,v37),v36),false)
                                    v21[v35] |= Finch.and(Finch.and(v34,v37),v36)
                                end
                            end
                        end
                    end
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v21,v0,v2,v16,v1,v17,v18,v19,v20
    end
end)

function kernel_7bdf0ffa4d60400daa83bd6f0e09bf46(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v24)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v9 = Finch.Scalar{false, Bool}(glam_scalar_value(v9))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v15))
    glam_s_v16 = Finch.Scalar{false, Bool}(glam_scalar_value(v16))
    glam_s_v19 = Finch.Scalar{0, Int64}(glam_scalar_value(v19))
    glam_results = kernel_7bdf0ffa4d60400daa83bd6f0e09bf46_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, glam_s_v16, v17, v18, glam_s_v19, v20, v21, v22, v24)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v16, glam_s_v16)
    glam_scalar_store!(v19, glam_s_v19)
    return map(x -> x === glam_s_v19 ? v19 : x === glam_s_v16 ? v16 : x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v9 ? v9 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 38
# arguments: ##frontier#2748_use_dense#2812 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#2756_stored#2760 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2820 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2848 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2748_alt#2796 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2756 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2758 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2801 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2840 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2748 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2764 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2773 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2775 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2748_in_dense#2798 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2756_stored#2760, ##G_T#2756_stored#2808, ##G_T#2756_stored#2820, ##G_T#2756_stored#2834, ##G_T#2756_stored#2848, ##frontier#2748_alt#2796, ##frontier#2748_in_dense#2798, #G_T#2756, #G_stored#2758, #G_stored#2801, #G_stored#2813, #G_stored#2826, #G_stored#2840, #frontier#2748, #frontier_alt#2764, #unvisited_alt#2773, #unvisited_in_dense#2775, G, frontier, level, level_idx, unvisited
# reuses kernel_5b08e45faf2b457bb4eb27fa88280a22

# block kernel 39
# arguments: #G_T#2756 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##unvisited_alt#2773_stored#2819 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#2764 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2756_stored#2820 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2748_alt#2796 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2756_stored#2760 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2848 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2758 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2801 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2840 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2748 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2773 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2775 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2748_est#2821 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2748_use_dense#2818 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2756_stored#2760, ##G_T#2756_stored#2808, ##G_T#2756_stored#2820, ##G_T#2756_stored#2834, ##G_T#2756_stored#2848, ##frontier#2748_alt#2796, ##frontier#2748_use_dense#2818, #G_T#2756, #G_stored#2758, #G_stored#2801, #G_stored#2813, #G_stored#2826, #G_stored#2840, #frontier#2748, #frontier_alt#2764, #unvisited_alt#2773, #unvisited_in_dense#2775, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v16 = Finch.Scalar{false, Bool}(false)
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v20 = Finch.Scalar{0, Int64}(0)
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v22 = Finch.Scalar{0.0, Float64}(0.0)
        v23 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_79170365e24748d3841faa2080dc211e_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
        v22[] := min((max(min(finch_size(v0,0),v1[]),1) * max(min(min(finch_size(v2,0),v3[]),(finch_size(v2,0) / max(max(finch_size(v2,0),v3[]),1))),1)),finch_size(v4,0))
        v23[] := (v22[] > (0.04 * finch_size(v4,0)))
        return v5,v6,v3,v7,v8,v4,v23,v0,v9,v10,v11,v12,v13,v14,v2,v15,v16,v17,v18,v19,v20,v21
    end
end)

function kernel_79170365e24748d3841faa2080dc211e(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23)
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v16 = Finch.Scalar{false, Bool}(glam_scalar_value(v16))
    glam_s_v20 = Finch.Scalar{0, Int64}(glam_scalar_value(v20))
    glam_s_v22 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v22))
    glam_s_v23 = Finch.Scalar{false, Bool}(glam_scalar_value(v23))
    glam_results = kernel_79170365e24748d3841faa2080dc211e_scalars(v0, glam_s_v1, v2, glam_s_v3, v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, v15, glam_s_v16, v17, v18, v19, glam_s_v20, v21, glam_s_v22, glam_s_v23)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v16, glam_s_v16)
    glam_scalar_store!(v20, glam_s_v20)
    glam_scalar_store!(v22, glam_s_v22)
    glam_scalar_store!(v23, glam_s_v23)
    return map(x -> x === glam_s_v23 ? v23 : x === glam_s_v22 ? v22 : x === glam_s_v20 ? v20 : x === glam_s_v16 ? v16 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v3 ? v3 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 40
# arguments: #frontier_alt#2764 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2756 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#2773 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#2756_stored#2760 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2820 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2848 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2758 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2801 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2840 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2748 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2775 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2748_alt#2796 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ###frontier#2748_alt#2796_nnz_count#2799 :: FiberTensorFType(ElementLevelFType(fv=0)), #short_circuit#4903 :: ShortCircuitScalarFType(_fill_value=StaticFill(False), _element_type=finch.bool)
# produces: ##G_T#2756_stored#2760, ##G_T#2756_stored#2808, ##G_T#2756_stored#2820, ##G_T#2756_stored#2834, ##G_T#2756_stored#2848, ##frontier#2748_alt#2796, #G_T#2756, #G_stored#2758, #G_stored#2801, #G_stored#2813, #G_stored#2826, #G_stored#2840, #frontier#2748, #frontier_alt#2764, #unvisited_alt#2773, #unvisited_in_dense#2775, G, frontier, level, level_idx, unvisited, ###frontier#2748_alt#2796_nnz_count#2799
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v14 = Finch.Scalar{false, Bool}(false)
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v18 = Finch.Scalar{0, Int64}(0)
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v21 = Finch.Scalar{0, Int64}(0)
        v22 = Finch.ShortCircuitScalar{false, Bool}()
        v23 = 1
        v24 = 1
    Finch.@finch_kernel function kernel_a8fbc736b74d4681a4c03914f539638c_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
        v20 .= false
        v21 .= 0
        for v34 = 1:v24
            let v35 = v2[v34]
                if !isequal(v35,false)
                    v22 .= false
                    for v36 = 1:v23
                        v22[] |= Finch.and(Finch.and(v0[v36],v1[v36,v34]),v35)
                    end
                    v20[v34] |= v22[]
                    v21[] += !isequal(v22[],false)
                end
            end
        end
        return v3,v4,v5,v6,v7,v20,v1,v8,v9,v10,v11,v12,v13,v0,v2,v14,v15,v16,v17,v18,v19,v21
    end
end)

function kernel_a8fbc736b74d4681a4c03914f539638c(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v14 = Finch.Scalar{false, Bool}(glam_scalar_value(v14))
    glam_s_v18 = Finch.Scalar{0, Int64}(glam_scalar_value(v18))
    glam_s_v21 = Finch.Scalar{0, Int64}(glam_scalar_value(v21))
    glam_results = kernel_a8fbc736b74d4681a4c03914f539638c_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, glam_s_v14, v15, v16, v17, glam_s_v18, v19, v20, glam_s_v21, v22, v23, v24)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v18, glam_s_v18)
    glam_scalar_store!(v21, glam_s_v21)
    return map(x -> x === glam_s_v21 ? v21 : x === glam_s_v18 ? v18 : x === glam_s_v14 ? v14 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 41
# arguments: ###frontier#2748_alt#2796_stored#2822 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2748_alt#2796 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2756_stored#2760 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2820 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2848 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#2756 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2758 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2801 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2840 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2748 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2764 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2773 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2775 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2748_use_dense#2818 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#2748_to_sparse#2823 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2756_stored#2760, ##G_T#2756_stored#2808, ##G_T#2756_stored#2820, ##G_T#2756_stored#2834, ##G_T#2756_stored#2848, ##frontier#2748_alt#2796, ##frontier#2748_to_sparse#2823, ##frontier#2748_use_dense#2818, #G_T#2756, #G_stored#2758, #G_stored#2801, #G_stored#2813, #G_stored#2826, #G_stored#2840, #frontier#2748, #frontier_alt#2764, #unvisited_alt#2773, #unvisited_in_dense#2775, G, frontier, level, level_idx, unvisited
# reuses kernel_cc6234475c1c416e80d725f70c03bfef

# block kernel 42
# arguments: ##frontier#2748_alt#2796 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2756_stored#2760 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2820 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2848 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2748_use_dense#2818 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2756 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2758 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2801 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2840 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#2764 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2773 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2775 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier#2748 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2756_stored#2760, ##G_T#2756_stored#2808, ##G_T#2756_stored#2820, ##G_T#2756_stored#2834, ##G_T#2756_stored#2848, ##frontier#2748_alt#2796, ##frontier#2748_use_dense#2818, #G_T#2756, #G_stored#2758, #G_stored#2801, #G_stored#2813, #G_stored#2826, #G_stored#2840, #frontier#2748, #frontier_alt#2764, #unvisited_alt#2773, #unvisited_in_dense#2775, G, frontier, level, level_idx, unvisited
# reuses kernel_7cbf224e23264ea4b6767040a91b7746

# block kernel 43
# arguments: #frontier_alt#2764 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2756 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#2773 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#2756_stored#2760 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2820 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2848 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2748_alt#2796 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2748_use_dense#2818 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#2758 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2801 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2840 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_in_dense#2775 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier#2748 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #short_circuit#4963 :: ShortCircuitScalarFType(_fill_value=StaticFill(False), _element_type=finch.bool)
# produces: ##G_T#2756_stored#2760, ##G_T#2756_stored#2808, ##G_T#2756_stored#2820, ##G_T#2756_stored#2834, ##G_T#2756_stored#2848, ##frontier#2748_alt#2796, ##frontier#2748_use_dense#2818, #G_T#2756, #G_stored#2758, #G_stored#2801, #G_stored#2813, #G_stored#2826, #G_stored#2840, #frontier#2748, #frontier_alt#2764, #unvisited_alt#2773, #unvisited_in_dense#2775, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v9 = Finch.Scalar{false, Bool}(false)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Scalar{false, Bool}(false)
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v19 = Finch.Scalar{0, Int64}(0)
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v21 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v22 = Finch.ShortCircuitScalar{false, Bool}()
        v23 = 1
        v24 = 1
    Finch.@finch_kernel function kernel_8bfd1edb93a34076a426e77efd26d230_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
        v21 .= false
        for v34 = 1:v24
            let v35 = v2[v34]
                if !isequal(v35,false)
                    v22 .= false
                    for v36 = 1:v23
                        v22[] |= Finch.and(Finch.and(v0[v36],v1[v36,v34]),v35)
                    end
                    if !isequal(v22[],false)
                        v21[v34] |= v22[]
                    end
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v1,v10,v11,v12,v13,v14,v21,v0,v2,v15,v16,v17,v18,v19,v20
    end
end)

function kernel_8bfd1edb93a34076a426e77efd26d230(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v9 = Finch.Scalar{false, Bool}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{false, Bool}(glam_scalar_value(v15))
    glam_s_v19 = Finch.Scalar{0, Int64}(glam_scalar_value(v19))
    glam_results = kernel_8bfd1edb93a34076a426e77efd26d230_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, v16, v17, v18, glam_s_v19, v20, v21, v22, v23, v24)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v19, glam_s_v19)
    return map(x -> x === glam_s_v19 ? v19 : x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 44
# arguments: ##frontier#2748_use_dense#2818 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#2756_stored#2760 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2820 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2848 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2748_alt#2796 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2756 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2758 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2801 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2840 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2748 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2764 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2773 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2775 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2748_in_dense#2798 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2756_stored#2760, ##G_T#2756_stored#2808, ##G_T#2756_stored#2820, ##G_T#2756_stored#2834, ##G_T#2756_stored#2848, ##frontier#2748_alt#2796, ##frontier#2748_in_dense#2798, #G_T#2756, #G_stored#2758, #G_stored#2801, #G_stored#2813, #G_stored#2826, #G_stored#2840, #frontier#2748, #frontier_alt#2764, #unvisited_alt#2773, #unvisited_in_dense#2775, G, frontier, level, level_idx, unvisited
# reuses kernel_5b08e45faf2b457bb4eb27fa88280a22

# block kernel 45
# arguments: #unvisited_stored#2787 :: FiberTensorFType(ElementLevelFType(fv=0.0)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_stored#2852 :: FiberTensorFType(ElementLevelFType(fv=0.0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2756_stored#2760 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2820 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2848 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2748_alt#2796 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2756 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2758 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2801 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2840 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2748 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2764 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2773 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_est#2788 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_use_dense#2786 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2756_stored#2760, ##G_T#2756_stored#2808, ##G_T#2756_stored#2820, ##G_T#2756_stored#2834, ##G_T#2756_stored#2848, ##frontier#2748_alt#2796, #G_T#2756, #G_stored#2758, #G_stored#2801, #G_stored#2813, #G_stored#2826, #G_stored#2840, #frontier#2748, #frontier_alt#2764, #unvisited_alt#2773, #unvisited_use_dense#2786, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Scalar{0.0, Float64}(0.0)
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v18 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v21 = Finch.Scalar{0, Int64}(0)
        v22 = Finch.Scalar{0.0, Float64}(0.0)
        v23 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_36146a15ed084e8faa4661d880207c46_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
        v22[] := min(min(v0[],max((finch_size(v1,0) - v2[]),1)),finch_size(v3,0))
        v23[] := (v22[] > (0.04 * finch_size(v3,0)))
        return v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v23,v19,v1,v20,v21,v3
    end
end)

function kernel_36146a15ed084e8faa4661d880207c46(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v15))
    glam_s_v21 = Finch.Scalar{0, Int64}(glam_scalar_value(v21))
    glam_s_v22 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v22))
    glam_s_v23 = Finch.Scalar{false, Bool}(glam_scalar_value(v23))
    glam_results = kernel_36146a15ed084e8faa4661d880207c46_scalars(glam_s_v0, v1, glam_s_v2, v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, v9, v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, v16, v17, v18, v19, v20, glam_s_v21, glam_s_v22, glam_s_v23)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v21, glam_s_v21)
    glam_scalar_store!(v22, glam_s_v22)
    glam_scalar_store!(v23, glam_s_v23)
    return map(x -> x === glam_s_v23 ? v23 : x === glam_s_v22 ? v22 : x === glam_s_v21 ? v21 : x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v2 ? v2 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 46
# arguments: level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2756_stored#2760 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2820 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2848 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2748_alt#2796 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2756 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2758 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2801 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2840 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2748 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2764 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2773 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_nnz_count#2776 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_nnz_delta#5309 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#2756_stored#2760, ##G_T#2756_stored#2808, ##G_T#2756_stored#2820, ##G_T#2756_stored#2834, ##G_T#2756_stored#2848, ##frontier#2748_alt#2796, #G_T#2756, #G_stored#2758, #G_stored#2801, #G_stored#2813, #G_stored#2826, #G_stored#2840, #frontier#2748, #frontier_alt#2764, #unvisited_alt#2773, G, frontier, level, level_idx, unvisited, #unvisited_nnz_count#2776
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Scalar{0, Int64}(0)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Scalar{0.0, Float64}(0.0)
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v18 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v20 = Finch.Scalar{0, Int64}(0)
        v21 = Finch.Scalar{0, Int64}(0)
        v22 = 1
    Finch.@finch_kernel function kernel_452e601893c84eddae62d5117ce8ede6_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        v21 .= 0
        for v33 = 1:v22
            let v34 = v1[v33]
                v0[v33] |= (v34 * v2[])
                v21[] += Finch.and(v3[v33],v34)
            end
        end
        v20[] += -(v21[])
        for v35 = 1:v22
            v3[v35] &= !(v1[v35])
        end
        return v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v1,v0,v2,v3,v20
    end
end)

function kernel_452e601893c84eddae62d5117ce8ede6(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22)
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v15))
    glam_s_v20 = Finch.Scalar{0, Int64}(glam_scalar_value(v20))
    glam_s_v21 = Finch.Scalar{0, Int64}(glam_scalar_value(v21))
    glam_results = kernel_452e601893c84eddae62d5117ce8ede6_scalars(v0, v1, glam_s_v2, v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, v9, v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, v16, v17, v18, v19, glam_s_v20, glam_s_v21, v22)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v20, glam_s_v20)
    glam_scalar_store!(v21, glam_s_v21)
    return map(x -> x === glam_s_v21 ? v21 : x === glam_s_v20 ? v20 : x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 47
# arguments: #unvisited_stored#2789 :: FiberTensorFType(ElementLevelFType(fv=0.0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2756_stored#2760 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2820 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2848 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2748_alt#2796 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2756 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2758 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2801 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2840 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2748 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2764 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2773 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_use_dense#2786 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_to_sparse#2790 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2756_stored#2760, ##G_T#2756_stored#2808, ##G_T#2756_stored#2820, ##G_T#2756_stored#2834, ##G_T#2756_stored#2848, ##frontier#2748_alt#2796, #G_T#2756, #G_stored#2758, #G_stored#2801, #G_stored#2813, #G_stored#2826, #G_stored#2840, #frontier#2748, #frontier_alt#2764, #unvisited_alt#2773, #unvisited_to_sparse#2790, #unvisited_use_dense#2786, G, frontier, level, level_idx, unvisited
# reuses kernel_a0c036ad82574f29876c56561ad1c0fa

# block kernel 48
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2756_stored#2760 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2820 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2848 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2748_alt#2796 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2756 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2758 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2801 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2840 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2748 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2764 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_use_dense#2786 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_alt#2773 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2756_stored#2760, ##G_T#2756_stored#2808, ##G_T#2756_stored#2820, ##G_T#2756_stored#2834, ##G_T#2756_stored#2848, ##frontier#2748_alt#2796, #G_T#2756, #G_stored#2758, #G_stored#2801, #G_stored#2813, #G_stored#2826, #G_stored#2840, #frontier#2748, #frontier_alt#2764, #unvisited_alt#2773, #unvisited_use_dense#2786, G, frontier, level, level_idx, unvisited
# reuses kernel_5be20b66a93344faa511fc44eb1fd8e7

# block kernel 49
# arguments: level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2756_stored#2760 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2820 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2848 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2748_alt#2796 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2756 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2758 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2801 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2840 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2748 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2764 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_use_dense#2786 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#2773 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2756_stored#2760, ##G_T#2756_stored#2808, ##G_T#2756_stored#2820, ##G_T#2756_stored#2834, ##G_T#2756_stored#2848, ##frontier#2748_alt#2796, #G_T#2756, #G_stored#2758, #G_stored#2801, #G_stored#2813, #G_stored#2826, #G_stored#2840, #frontier#2748, #frontier_alt#2764, #unvisited_alt#2773, #unvisited_use_dense#2786, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Scalar{0, Int64}(0)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Scalar{0.0, Float64}(0.0)
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v18 = Finch.Scalar{false, Bool}(false)
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v20 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v21 = 1
    Finch.@finch_kernel function kernel_971ca470466d42f892cc9aa0b6512f86_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        v20 .= false
        for v32 = 1:v21
            let v33 = v3[v32]
                let v34 = v1[v32]
                    v0[v32] |= (v34 * v2[])
                    if !isequal(Finch.and(v33,!(v34)),false)
                        v20[v32] <<Finch.initwrite(false)>>= Finch.and(v33,!(v34))
                    end
                end
            end
        end
        return v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v20,v18,v19,v1,v0,v2,v3
    end
end)

function kernel_971ca470466d42f892cc9aa0b6512f86(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21)
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v15))
    glam_s_v18 = Finch.Scalar{false, Bool}(glam_scalar_value(v18))
    glam_results = kernel_971ca470466d42f892cc9aa0b6512f86_scalars(v0, v1, glam_s_v2, v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, v9, v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, v16, v17, glam_s_v18, v19, v20, v21)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v18, glam_s_v18)
    return map(x -> x === glam_s_v18 ? v18 : x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 50
# arguments: ##unvisited_alt#2773_stored#2791 :: FiberTensorFType(ElementLevelFType(fv=0.0)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_stored#2852 :: FiberTensorFType(ElementLevelFType(fv=0.0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2756_stored#2760 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2820 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2848 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2748_alt#2796 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2756 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2758 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2801 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2840 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2748 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2764 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2773 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_est#2792 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_use_dense#2786 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2756_stored#2760, ##G_T#2756_stored#2808, ##G_T#2756_stored#2820, ##G_T#2756_stored#2834, ##G_T#2756_stored#2848, ##frontier#2748_alt#2796, #G_T#2756, #G_stored#2758, #G_stored#2801, #G_stored#2813, #G_stored#2826, #G_stored#2840, #frontier#2748, #frontier_alt#2764, #unvisited_alt#2773, #unvisited_use_dense#2786, G, frontier, level, level_idx, unvisited
# reuses kernel_36146a15ed084e8faa4661d880207c46

# block kernel 51
# arguments: level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_alt#2773 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#2756_stored#2760 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2820 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2848 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2748_alt#2796 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2756 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2758 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2801 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2840 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2748 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2764 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_nnz_count#2776 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#2756_stored#2760, ##G_T#2756_stored#2808, ##G_T#2756_stored#2820, ##G_T#2756_stored#2834, ##G_T#2756_stored#2848, ##frontier#2748_alt#2796, #G_T#2756, #G_stored#2758, #G_stored#2801, #G_stored#2813, #G_stored#2826, #G_stored#2840, #frontier#2748, #frontier_alt#2764, #unvisited_alt#2773, G, frontier, level, level_idx, unvisited, #unvisited_nnz_count#2776
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Scalar{0, Int64}(0)
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Scalar{0.0, Float64}(0.0)
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v20 = Finch.Scalar{0, Int64}(0)
        v21 = 1
    Finch.@finch_kernel function kernel_652f6986de804d88a915214b3a475a43_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        v19 .= false
        v20 .= 0
        for v32 = 1:v21
            let v33 = v3[v32]
                let v34 = v1[v32]
                    v0[v32] |= (v34 * v2[])
                    v19[v32] <<Finch.initwrite(false)>>= Finch.and(v33,!(v34))
                    v20[] += !isequal(Finch.and(v33,!(v34)),false)
                end
            end
        end
        return v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v3,v18,v1,v0,v2,v19,v20
    end
end)

function kernel_652f6986de804d88a915214b3a475a43(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21)
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v15))
    glam_s_v20 = Finch.Scalar{0, Int64}(glam_scalar_value(v20))
    glam_results = kernel_652f6986de804d88a915214b3a475a43_scalars(v0, v1, glam_s_v2, v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, v9, v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, v16, v17, v18, v19, glam_s_v20, v21)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v20, glam_s_v20)
    return map(x -> x === glam_s_v20 ? v20 : x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 52
# arguments: #unvisited_stored#2793 :: FiberTensorFType(ElementLevelFType(fv=0.0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2756_stored#2760 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2820 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2848 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2748_alt#2796 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2756 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2758 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2801 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2840 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2748 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2764 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2773 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_use_dense#2786 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_to_sparse#2794 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2756_stored#2760, ##G_T#2756_stored#2808, ##G_T#2756_stored#2820, ##G_T#2756_stored#2834, ##G_T#2756_stored#2848, ##frontier#2748_alt#2796, #G_T#2756, #G_stored#2758, #G_stored#2801, #G_stored#2813, #G_stored#2826, #G_stored#2840, #frontier#2748, #frontier_alt#2764, #unvisited_alt#2773, #unvisited_to_sparse#2794, #unvisited_use_dense#2786, G, frontier, level, level_idx, unvisited
# reuses kernel_a0c036ad82574f29876c56561ad1c0fa

# block kernel 53
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2756_stored#2760 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2820 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2848 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2748_alt#2796 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2756 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2758 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2801 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2840 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2748 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2764 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_use_dense#2786 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_alt#2773 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2756_stored#2760, ##G_T#2756_stored#2808, ##G_T#2756_stored#2820, ##G_T#2756_stored#2834, ##G_T#2756_stored#2848, ##frontier#2748_alt#2796, #G_T#2756, #G_stored#2758, #G_stored#2801, #G_stored#2813, #G_stored#2826, #G_stored#2840, #frontier#2748, #frontier_alt#2764, #unvisited_alt#2773, #unvisited_use_dense#2786, G, frontier, level, level_idx, unvisited
# reuses kernel_5be20b66a93344faa511fc44eb1fd8e7

# block kernel 54
# arguments: level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_alt#2773 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#2756_stored#2760 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2820 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2848 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2748_alt#2796 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2756 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2758 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2801 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2840 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2748 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2764 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_use_dense#2786 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2756_stored#2760, ##G_T#2756_stored#2808, ##G_T#2756_stored#2820, ##G_T#2756_stored#2834, ##G_T#2756_stored#2848, ##frontier#2748_alt#2796, #G_T#2756, #G_stored#2758, #G_stored#2801, #G_stored#2813, #G_stored#2826, #G_stored#2840, #frontier#2748, #frontier_alt#2764, #unvisited_alt#2773, #unvisited_use_dense#2786, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Scalar{0, Int64}(0)
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Scalar{0.0, Float64}(0.0)
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v18 = Finch.Scalar{false, Bool}(false)
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v21 = 1
    Finch.@finch_kernel function kernel_12d9480d08e04eaab7801c28c2a6b796_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        for v32 = 1:v21
            let v33 = v1[v32]
                v0[v32] |= (v33 * v2[])
                v3[v32] &= !(v33)
            end
        end
        return v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v3,v18,v19,v1,v0,v2,v20
    end
end)

function kernel_12d9480d08e04eaab7801c28c2a6b796(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21)
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v15))
    glam_s_v18 = Finch.Scalar{false, Bool}(glam_scalar_value(v18))
    glam_results = kernel_12d9480d08e04eaab7801c28c2a6b796_scalars(v0, v1, glam_s_v2, v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, v9, v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, v16, v17, glam_s_v18, v19, v20, v21)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v18, glam_s_v18)
    return map(x -> x === glam_s_v18 ? v18 : x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 55
# arguments: #unvisited_use_dense#2786 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#2756_stored#2760 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2820 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2848 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2748_alt#2796 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2756 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2758 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2801 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2840 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2748 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2764 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2773 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2775 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2756_stored#2760, ##G_T#2756_stored#2808, ##G_T#2756_stored#2820, ##G_T#2756_stored#2834, ##G_T#2756_stored#2848, ##frontier#2748_alt#2796, #G_T#2756, #G_stored#2758, #G_stored#2801, #G_stored#2813, #G_stored#2826, #G_stored#2840, #frontier#2748, #frontier_alt#2764, #unvisited_alt#2773, #unvisited_in_dense#2775, #unvisited_use_dense#2786, G, frontier, level, level_idx, unvisited
# reuses kernel_be39f1833bf04210ba037c399506a53d

# block kernel 56
# arguments: #frontier_stored#2757 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2758 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#2759 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#2756 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_T#2756_stored#2760 :: FiberTensorFType(ElementLevelFType(fv=0.0)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#2756_stored#2808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2820 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2848 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2748_alt#2796 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_stored#2801 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2840 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2748 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2764 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2773 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2775 :: FiberTensorFType(ElementLevelFType(fv=False)), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #push_pull_cost#2761 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#2762 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#2763 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2756_stored#2760, ##G_T#2756_stored#2808, ##G_T#2756_stored#2820, ##G_T#2756_stored#2834, ##G_T#2756_stored#2848, ##frontier#2748_alt#2796, #G_T#2756, #G_stored#2758, #G_stored#2801, #G_stored#2813, #G_stored#2826, #G_stored#2840, #frontier#2748, #frontier_alt#2764, #push_pull_condition#2763, #unvisited_alt#2773, #unvisited_in_dense#2775, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Scalar{0.0, Float64}(0.0)
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v18 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v19 = Finch.Scalar{false, Bool}(false)
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v21 = Finch.Scalar{0, Int64}(0)
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v23 = Finch.Scalar{0.0, Float64}(0.0)
        v24 = Finch.Scalar{0.0, Float64}(0.0)
        v25 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_ce1c75d1d31f4a3d9be867559d2f1af5_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25)
        v23[] := (max(min(v0[],finch_size(v1,0)),1) * max(min(v2[],v3[]),1))
        v24[] := (max(min(finch_size(v4,0),v3[]),1) * max(min(min(v0[],v5[]),(finch_size(v6,0) / max(max(v0[],v5[]),1))),1))
        v25[] := (v23[] <= v24[])
        return v5,v7,v8,v9,v10,v11,v4,v2,v12,v13,v14,v15,v16,v17,v25,v18,v19,v1,v6,v20,v21,v22
    end
end)

function kernel_ce1c75d1d31f4a3d9be867559d2f1af5(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v15))
    glam_s_v19 = Finch.Scalar{false, Bool}(glam_scalar_value(v19))
    glam_s_v21 = Finch.Scalar{0, Int64}(glam_scalar_value(v21))
    glam_s_v23 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v23))
    glam_s_v24 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v24))
    glam_s_v25 = Finch.Scalar{false, Bool}(glam_scalar_value(v25))
    glam_results = kernel_ce1c75d1d31f4a3d9be867559d2f1af5_scalars(glam_s_v0, v1, glam_s_v2, glam_s_v3, v4, glam_s_v5, v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10, v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, v16, v17, v18, glam_s_v19, v20, glam_s_v21, v22, glam_s_v23, glam_s_v24, glam_s_v25)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v19, glam_s_v19)
    glam_scalar_store!(v21, glam_s_v21)
    glam_scalar_store!(v23, glam_s_v23)
    glam_scalar_store!(v24, glam_s_v24)
    glam_scalar_store!(v25, glam_s_v25)
    return map(x -> x === glam_s_v25 ? v25 : x === glam_s_v24 ? v24 : x === glam_s_v23 ? v23 : x === glam_s_v21 ? v21 : x === glam_s_v19 ? v19 : x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v5 ? v5 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 57
# arguments: #frontier_stored#2825 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#2827 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2748_alt#2796 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2756_stored#2760 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2820 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2848 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#2756 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2758 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2801 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2840 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2748 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2764 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2773 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2775 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2748_est#2828 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2748_use_dense#2824 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2756_stored#2760, ##G_T#2756_stored#2808, ##G_T#2756_stored#2820, ##G_T#2756_stored#2834, ##G_T#2756_stored#2848, ##frontier#2748_alt#2796, ##frontier#2748_use_dense#2824, #G_T#2756, #G_stored#2758, #G_stored#2801, #G_stored#2813, #G_stored#2826, #G_stored#2840, #frontier#2748, #frontier_alt#2764, #unvisited_alt#2773, #unvisited_in_dense#2775, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v17 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v18 = Finch.Scalar{false, Bool}(false)
        v19 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v21 = Finch.Scalar{0, Int64}(0)
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v23 = Finch.Scalar{0.0, Float64}(0.0)
        v24 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_746824b965124aa08170acf8c087599d_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
        v23[] := min((max(min(v0[],finch_size(v1,0)),1) * max(min(v2[],v3[]),1)),finch_size(v4,0))
        v24[] := (v23[] > (0.04 * finch_size(v4,0)))
        return v5,v6,v7,v8,v9,v4,v24,v10,v11,v12,v13,v2,v14,v15,v16,v17,v18,v1,v19,v20,v21,v22
    end
end)

function kernel_746824b965124aa08170acf8c087599d(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v18 = Finch.Scalar{false, Bool}(glam_scalar_value(v18))
    glam_s_v21 = Finch.Scalar{0, Int64}(glam_scalar_value(v21))
    glam_s_v23 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v23))
    glam_s_v24 = Finch.Scalar{false, Bool}(glam_scalar_value(v24))
    glam_results = kernel_746824b965124aa08170acf8c087599d_scalars(glam_s_v0, v1, glam_s_v2, glam_s_v3, v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, v16, v17, glam_s_v18, v19, v20, glam_s_v21, v22, glam_s_v23, glam_s_v24)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v18, glam_s_v18)
    glam_scalar_store!(v21, glam_s_v21)
    glam_scalar_store!(v23, glam_s_v23)
    glam_scalar_store!(v24, glam_s_v24)
    return map(x -> x === glam_s_v24 ? v24 : x === glam_s_v23 ? v23 : x === glam_s_v21 ? v21 : x === glam_s_v18 ? v18 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 58
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2756_stored#2760 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2820 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2848 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#2756 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2758 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2801 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2840 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2748 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2764 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2773 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2775 :: FiberTensorFType(ElementLevelFType(fv=False)), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#2748_alt#2796 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ###frontier#2748_alt#2796_nnz_count#2799 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#2756_stored#2760, ##G_T#2756_stored#2808, ##G_T#2756_stored#2820, ##G_T#2756_stored#2834, ##G_T#2756_stored#2848, ##frontier#2748_alt#2796, #G_T#2756, #G_stored#2758, #G_stored#2801, #G_stored#2813, #G_stored#2826, #G_stored#2840, #frontier#2748, #frontier_alt#2764, #unvisited_alt#2773, #unvisited_in_dense#2775, G, frontier, level, level_idx, unvisited, ###frontier#2748_alt#2796_nnz_count#2799
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = Finch.Scalar{false, Bool}(false)
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v19 = Finch.Scalar{0, Int64}(0)
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v21 = Finch.Scalar{0, Int64}(0)
        v22 = 1
        v24 = 1
    Finch.@finch_kernel function kernel_cbc59634a1b74a459a237f6a7404b7e1_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v24)
        v20 .= false
        for v33 = 1:v22
            let v34 = v0[v33]
                if !isequal(v34,false)
                    for v35 = 1:v24
                        v20[v35] |= Finch.and(Finch.and(v34,v1[v35,v33]),v2[v35])
                    end
                end
            end
        end
        v21 .= 0
        for v36 = 1:v24
            v21[] += !isequal(v20[v36],false)
        end
        return v3,v4,v5,v6,v7,v20,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v1,v0,v18,v19,v2,v21
    end
end)

function kernel_cbc59634a1b74a459a237f6a7404b7e1(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v24)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v17 = Finch.Scalar{false, Bool}(glam_scalar_value(v17))
    glam_s_v19 = Finch.Scalar{0, Int64}(glam_scalar_value(v19))
    glam_s_v21 = Finch.Scalar{0, Int64}(glam_scalar_value(v21))
    glam_results = kernel_cbc59634a1b74a459a237f6a7404b7e1_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, v15, v16, glam_s_v17, v18, glam_s_v19, v20, glam_s_v21, v22, v24)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v17, glam_s_v17)
    glam_scalar_store!(v19, glam_s_v19)
    glam_scalar_store!(v21, glam_s_v21)
    return map(x -> x === glam_s_v21 ? v21 : x === glam_s_v19 ? v19 : x === glam_s_v17 ? v17 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 59
# arguments: ###frontier#2748_alt#2796_stored#2829 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2748_alt#2796 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2756_stored#2760 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2820 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2848 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#2756 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2758 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2801 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2840 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2748 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2764 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2773 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2775 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2748_use_dense#2824 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#2748_to_sparse#2830 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2756_stored#2760, ##G_T#2756_stored#2808, ##G_T#2756_stored#2820, ##G_T#2756_stored#2834, ##G_T#2756_stored#2848, ##frontier#2748_alt#2796, ##frontier#2748_to_sparse#2830, ##frontier#2748_use_dense#2824, #G_T#2756, #G_stored#2758, #G_stored#2801, #G_stored#2813, #G_stored#2826, #G_stored#2840, #frontier#2748, #frontier_alt#2764, #unvisited_alt#2773, #unvisited_in_dense#2775, G, frontier, level, level_idx, unvisited
# reuses kernel_cc6234475c1c416e80d725f70c03bfef

# block kernel 60
# arguments: ##frontier#2748_alt#2796 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2756_stored#2760 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2820 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2848 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2748_use_dense#2824 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2756 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2758 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2801 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2840 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#2764 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2773 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2775 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier#2748 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2756_stored#2760, ##G_T#2756_stored#2808, ##G_T#2756_stored#2820, ##G_T#2756_stored#2834, ##G_T#2756_stored#2848, ##frontier#2748_alt#2796, ##frontier#2748_use_dense#2824, #G_T#2756, #G_stored#2758, #G_stored#2801, #G_stored#2813, #G_stored#2826, #G_stored#2840, #frontier#2748, #frontier_alt#2764, #unvisited_alt#2773, #unvisited_in_dense#2775, G, frontier, level, level_idx, unvisited
# reuses kernel_7cbf224e23264ea4b6767040a91b7746

# block kernel 61
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2756_stored#2760 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2820 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2848 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2748_alt#2796 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2748_use_dense#2824 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2756 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2758 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2801 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2840 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#2764 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2773 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2775 :: FiberTensorFType(ElementLevelFType(fv=False)), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier#2748 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2756_stored#2760, ##G_T#2756_stored#2808, ##G_T#2756_stored#2820, ##G_T#2756_stored#2834, ##G_T#2756_stored#2848, ##frontier#2748_alt#2796, ##frontier#2748_use_dense#2824, #G_T#2756, #G_stored#2758, #G_stored#2801, #G_stored#2813, #G_stored#2826, #G_stored#2840, #frontier#2748, #frontier_alt#2764, #unvisited_alt#2773, #unvisited_in_dense#2775, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v9 = Finch.Scalar{false, Bool}(false)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Scalar{0.0, Float64}(0.0)
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v17 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v18 = Finch.Scalar{false, Bool}(false)
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v20 = Finch.Scalar{0, Int64}(0)
        v21 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v22 = 1
        v24 = 1
    Finch.@finch_kernel function kernel_ae4a125a7334453ea52fb1e24900100d_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v24)
        v21 .= false
        for v33 = 1:v22
            let v34 = v0[v33]
                if !isequal(v34,false)
                    for v35 = 1:v24
                        let v36 = v2[v35]
                            let v37 = v1[v35,v33]
                                if !isequal(Finch.and(Finch.and(v34,v37),v36),false)
                                    v21[v35] |= Finch.and(Finch.and(v34,v37),v36)
                                end
                            end
                        end
                    end
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v21,v16,v17,v18,v1,v0,v19,v20,v2
    end
end)

function kernel_ae4a125a7334453ea52fb1e24900100d(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v24)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v9 = Finch.Scalar{false, Bool}(glam_scalar_value(v9))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v15))
    glam_s_v18 = Finch.Scalar{false, Bool}(glam_scalar_value(v18))
    glam_s_v20 = Finch.Scalar{0, Int64}(glam_scalar_value(v20))
    glam_results = kernel_ae4a125a7334453ea52fb1e24900100d_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, v16, v17, glam_s_v18, v19, glam_s_v20, v21, v22, v24)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v18, glam_s_v18)
    glam_scalar_store!(v20, glam_s_v20)
    return map(x -> x === glam_s_v20 ? v20 : x === glam_s_v18 ? v18 : x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v9 ? v9 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 62
# arguments: ##frontier#2748_use_dense#2824 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#2756_stored#2760 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2820 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2848 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2748_alt#2796 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2756 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2758 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2801 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2840 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2748 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2764 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2773 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2775 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2748_in_dense#2798 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2756_stored#2760, ##G_T#2756_stored#2808, ##G_T#2756_stored#2820, ##G_T#2756_stored#2834, ##G_T#2756_stored#2848, ##frontier#2748_alt#2796, ##frontier#2748_in_dense#2798, #G_T#2756, #G_stored#2758, #G_stored#2801, #G_stored#2813, #G_stored#2826, #G_stored#2840, #frontier#2748, #frontier_alt#2764, #unvisited_alt#2773, #unvisited_in_dense#2775, G, frontier, level, level_idx, unvisited
# reuses kernel_5b08e45faf2b457bb4eb27fa88280a22

# block kernel 63
# arguments: #G_T#2756 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_stored#2832 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_stored#2833 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#2748_alt#2796 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2756_stored#2760 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2820 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2848 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2758 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2801 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2840 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2748 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2764 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2773 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2775 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2748_est#2835 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2748_use_dense#2831 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2756_stored#2760, ##G_T#2756_stored#2808, ##G_T#2756_stored#2820, ##G_T#2756_stored#2834, ##G_T#2756_stored#2848, ##frontier#2748_alt#2796, ##frontier#2748_use_dense#2831, #G_T#2756, #G_stored#2758, #G_stored#2801, #G_stored#2813, #G_stored#2826, #G_stored#2840, #frontier#2748, #frontier_alt#2764, #unvisited_alt#2773, #unvisited_in_dense#2775, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v17 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v18 = Finch.Scalar{false, Bool}(false)
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v21 = Finch.Scalar{0, Int64}(0)
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v23 = Finch.Scalar{0.0, Float64}(0.0)
        v24 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_2859fc3e2ed943bca5dc6d3e42430f48_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
        v23[] := min((max(min(finch_size(v0,0),v1[]),1) * max(min(min(v2[],v3[]),(finch_size(v4,0) / max(max(v2[],v3[]),1))),1)),finch_size(v5,0))
        v24[] := (v23[] > (0.04 * finch_size(v5,0)))
        return v6,v7,v8,v3,v9,v5,v24,v0,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v4,v20,v21,v22
    end
end)

function kernel_2859fc3e2ed943bca5dc6d3e42430f48(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24)
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v18 = Finch.Scalar{false, Bool}(glam_scalar_value(v18))
    glam_s_v21 = Finch.Scalar{0, Int64}(glam_scalar_value(v21))
    glam_s_v23 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v23))
    glam_s_v24 = Finch.Scalar{false, Bool}(glam_scalar_value(v24))
    glam_results = kernel_2859fc3e2ed943bca5dc6d3e42430f48_scalars(v0, glam_s_v1, glam_s_v2, glam_s_v3, v4, v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, v16, v17, glam_s_v18, v19, v20, glam_s_v21, v22, glam_s_v23, glam_s_v24)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v18, glam_s_v18)
    glam_scalar_store!(v21, glam_s_v21)
    glam_scalar_store!(v23, glam_s_v23)
    glam_scalar_store!(v24, glam_s_v24)
    return map(x -> x === glam_s_v24 ? v24 : x === glam_s_v23 ? v23 : x === glam_s_v21 ? v21 : x === glam_s_v18 ? v18 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 64
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_T#2756 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2756_stored#2760 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2820 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2848 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2758 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2801 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2840 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2748 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2764 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2773 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2775 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#2748_alt#2796 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ###frontier#2748_alt#2796_nnz_count#2799 :: FiberTensorFType(ElementLevelFType(fv=0)), #short_circuit#6286 :: ShortCircuitScalarFType(_fill_value=StaticFill(False), _element_type=finch.bool)
# produces: ##G_T#2756_stored#2760, ##G_T#2756_stored#2808, ##G_T#2756_stored#2820, ##G_T#2756_stored#2834, ##G_T#2756_stored#2848, ##frontier#2748_alt#2796, #G_T#2756, #G_stored#2758, #G_stored#2801, #G_stored#2813, #G_stored#2826, #G_stored#2840, #frontier#2748, #frontier_alt#2764, #unvisited_alt#2773, #unvisited_in_dense#2775, G, frontier, level, level_idx, unvisited, ###frontier#2748_alt#2796_nnz_count#2799
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v15 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v16 = Finch.Scalar{false, Bool}(false)
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v19 = Finch.Scalar{0, Int64}(0)
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v21 = Finch.Scalar{0, Int64}(0)
        v22 = Finch.ShortCircuitScalar{false, Bool}()
        v23 = 1
        v24 = 1
    Finch.@finch_kernel function kernel_7732bab492ec4dd0bcd8fdcc30091983_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
        v20 .= false
        v21 .= 0
        for v34 = 1:v24
            let v35 = v2[v34]
                if !isequal(v35,false)
                    v22 .= false
                    for v36 = 1:v23
                        v22[] |= Finch.and(Finch.and(v0[Finch.follow(v36)],v1[v36,v34]),v35)
                    end
                    v20[v34] |= v22[]
                    v21[] += !isequal(v22[],false)
                end
            end
        end
        return v3,v4,v5,v6,v7,v20,v1,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v0,v18,v19,v2,v21
    end
end)

function kernel_7732bab492ec4dd0bcd8fdcc30091983(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v16 = Finch.Scalar{false, Bool}(glam_scalar_value(v16))
    glam_s_v19 = Finch.Scalar{0, Int64}(glam_scalar_value(v19))
    glam_s_v21 = Finch.Scalar{0, Int64}(glam_scalar_value(v21))
    glam_results = kernel_7732bab492ec4dd0bcd8fdcc30091983_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, v15, glam_s_v16, v17, v18, glam_s_v19, v20, glam_s_v21, v22, v23, v24)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v16, glam_s_v16)
    glam_scalar_store!(v19, glam_s_v19)
    glam_scalar_store!(v21, glam_s_v21)
    return map(x -> x === glam_s_v21 ? v21 : x === glam_s_v19 ? v19 : x === glam_s_v16 ? v16 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 65
# arguments: ###frontier#2748_alt#2796_stored#2836 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2748_alt#2796 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2756_stored#2760 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2820 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2848 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#2756 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2758 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2801 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2840 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2748 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2764 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2773 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2775 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2748_use_dense#2831 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#2748_to_sparse#2837 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2756_stored#2760, ##G_T#2756_stored#2808, ##G_T#2756_stored#2820, ##G_T#2756_stored#2834, ##G_T#2756_stored#2848, ##frontier#2748_alt#2796, ##frontier#2748_to_sparse#2837, ##frontier#2748_use_dense#2831, #G_T#2756, #G_stored#2758, #G_stored#2801, #G_stored#2813, #G_stored#2826, #G_stored#2840, #frontier#2748, #frontier_alt#2764, #unvisited_alt#2773, #unvisited_in_dense#2775, G, frontier, level, level_idx, unvisited
# reuses kernel_cc6234475c1c416e80d725f70c03bfef

# block kernel 66
# arguments: ##frontier#2748_alt#2796 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2756_stored#2760 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2820 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2848 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2748_use_dense#2831 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2756 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2758 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2801 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2840 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#2764 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2773 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2775 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier#2748 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2756_stored#2760, ##G_T#2756_stored#2808, ##G_T#2756_stored#2820, ##G_T#2756_stored#2834, ##G_T#2756_stored#2848, ##frontier#2748_alt#2796, ##frontier#2748_use_dense#2831, #G_T#2756, #G_stored#2758, #G_stored#2801, #G_stored#2813, #G_stored#2826, #G_stored#2840, #frontier#2748, #frontier_alt#2764, #unvisited_alt#2773, #unvisited_in_dense#2775, G, frontier, level, level_idx, unvisited
# reuses kernel_7cbf224e23264ea4b6767040a91b7746

# block kernel 67
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_T#2756 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2756_stored#2760 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2820 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2848 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2748_alt#2796 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2748_use_dense#2831 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#2758 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2801 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2840 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#2764 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2773 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2775 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier#2748 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #short_circuit#6346 :: ShortCircuitScalarFType(_fill_value=StaticFill(False), _element_type=finch.bool)
# produces: ##G_T#2756_stored#2760, ##G_T#2756_stored#2808, ##G_T#2756_stored#2820, ##G_T#2756_stored#2834, ##G_T#2756_stored#2848, ##frontier#2748_alt#2796, ##frontier#2748_use_dense#2831, #G_T#2756, #G_stored#2758, #G_stored#2801, #G_stored#2813, #G_stored#2826, #G_stored#2840, #frontier#2748, #frontier_alt#2764, #unvisited_alt#2773, #unvisited_in_dense#2775, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v9 = Finch.Scalar{false, Bool}(false)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = Finch.Scalar{false, Bool}(false)
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v20 = Finch.Scalar{0, Int64}(0)
        v21 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v22 = Finch.ShortCircuitScalar{false, Bool}()
        v23 = 1
        v24 = 1
    Finch.@finch_kernel function kernel_cbda05d8e4c54ff885bda82ed041e963_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
        v21 .= false
        for v34 = 1:v24
            let v35 = v2[v34]
                if !isequal(v35,false)
                    v22 .= false
                    for v36 = 1:v23
                        v22[] |= Finch.and(Finch.and(v0[Finch.follow(v36)],v1[v36,v34]),v35)
                    end
                    if !isequal(v22[],false)
                        v21[v34] |= v22[]
                    end
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v1,v10,v11,v12,v13,v14,v21,v15,v16,v17,v18,v0,v19,v20,v2
    end
end)

function kernel_cbda05d8e4c54ff885bda82ed041e963(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v9 = Finch.Scalar{false, Bool}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v17 = Finch.Scalar{false, Bool}(glam_scalar_value(v17))
    glam_s_v20 = Finch.Scalar{0, Int64}(glam_scalar_value(v20))
    glam_results = kernel_cbda05d8e4c54ff885bda82ed041e963_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, v16, glam_s_v17, v18, v19, glam_s_v20, v21, v22, v23, v24)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v17, glam_s_v17)
    glam_scalar_store!(v20, glam_s_v20)
    return map(x -> x === glam_s_v20 ? v20 : x === glam_s_v17 ? v17 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 68
# arguments: ##frontier#2748_use_dense#2831 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#2756_stored#2760 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2820 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2848 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2748_alt#2796 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2756 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2758 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2801 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2840 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2748 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2764 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2773 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2775 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2748_in_dense#2798 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2756_stored#2760, ##G_T#2756_stored#2808, ##G_T#2756_stored#2820, ##G_T#2756_stored#2834, ##G_T#2756_stored#2848, ##frontier#2748_alt#2796, ##frontier#2748_in_dense#2798, #G_T#2756, #G_stored#2758, #G_stored#2801, #G_stored#2813, #G_stored#2826, #G_stored#2840, #frontier#2748, #frontier_alt#2764, #unvisited_alt#2773, #unvisited_in_dense#2775, G, frontier, level, level_idx, unvisited
# reuses kernel_5b08e45faf2b457bb4eb27fa88280a22

# block kernel 69
# arguments: #frontier_stored#2757 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2758 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#2759 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#2756 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_T#2756_stored#2760 :: FiberTensorFType(ElementLevelFType(fv=0.0)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#2756_stored#2808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2820 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2848 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2748_alt#2796 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_stored#2801 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2840 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2748 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2764 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2773 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2775 :: FiberTensorFType(ElementLevelFType(fv=False)), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #push_pull_cost#2761 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#2762 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#2763 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2756_stored#2760, ##G_T#2756_stored#2808, ##G_T#2756_stored#2820, ##G_T#2756_stored#2834, ##G_T#2756_stored#2848, ##frontier#2748_alt#2796, #G_T#2756, #G_stored#2758, #G_stored#2801, #G_stored#2813, #G_stored#2826, #G_stored#2840, #frontier#2748, #frontier_alt#2764, #push_pull_condition#2763, #unvisited_alt#2773, #unvisited_in_dense#2775, G, frontier, level, level_idx, unvisited
# reuses kernel_ce1c75d1d31f4a3d9be867559d2f1af5

# block kernel 70
# arguments: #frontier_stored#2839 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2840 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##unvisited_alt#2773_stored#2841 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2748_alt#2796 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2756_stored#2760 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2820 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2848 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#2756 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2758 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2801 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2748 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2764 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2773 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2775 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2748_est#2842 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2748_use_dense#2838 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2756_stored#2760, ##G_T#2756_stored#2808, ##G_T#2756_stored#2820, ##G_T#2756_stored#2834, ##G_T#2756_stored#2848, ##frontier#2748_alt#2796, ##frontier#2748_use_dense#2838, #G_T#2756, #G_stored#2758, #G_stored#2801, #G_stored#2813, #G_stored#2826, #G_stored#2840, #frontier#2748, #frontier_alt#2764, #unvisited_alt#2773, #unvisited_in_dense#2775, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v17 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v18 = Finch.Scalar{false, Bool}(false)
        v19 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v21 = Finch.Scalar{0, Int64}(0)
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v23 = Finch.Scalar{0.0, Float64}(0.0)
        v24 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_f1f2fd641ab547ca9d3221c62cf9d99a_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
        v23[] := min((max(min(v0[],finch_size(v1,0)),1) * max(min(v2[],v3[]),1)),finch_size(v4,0))
        v24[] := (v23[] > (0.04 * finch_size(v4,0)))
        return v5,v6,v7,v8,v9,v4,v24,v10,v11,v12,v13,v14,v2,v15,v16,v17,v18,v1,v19,v20,v21,v22
    end
end)

function kernel_f1f2fd641ab547ca9d3221c62cf9d99a(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v18 = Finch.Scalar{false, Bool}(glam_scalar_value(v18))
    glam_s_v21 = Finch.Scalar{0, Int64}(glam_scalar_value(v21))
    glam_s_v23 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v23))
    glam_s_v24 = Finch.Scalar{false, Bool}(glam_scalar_value(v24))
    glam_results = kernel_f1f2fd641ab547ca9d3221c62cf9d99a_scalars(glam_s_v0, v1, glam_s_v2, glam_s_v3, v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, v16, v17, glam_s_v18, v19, v20, glam_s_v21, v22, glam_s_v23, glam_s_v24)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v18, glam_s_v18)
    glam_scalar_store!(v21, glam_s_v21)
    glam_scalar_store!(v23, glam_s_v23)
    glam_scalar_store!(v24, glam_s_v24)
    return map(x -> x === glam_s_v24 ? v24 : x === glam_s_v23 ? v23 : x === glam_s_v21 ? v21 : x === glam_s_v18 ? v18 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 71
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#2773 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#2756_stored#2760 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2820 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2848 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#2756 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2758 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2801 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2840 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2748 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2764 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2775 :: FiberTensorFType(ElementLevelFType(fv=False)), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2748_alt#2796 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ###frontier#2748_alt#2796_nnz_count#2799 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#2756_stored#2760, ##G_T#2756_stored#2808, ##G_T#2756_stored#2820, ##G_T#2756_stored#2834, ##G_T#2756_stored#2848, ##frontier#2748_alt#2796, #G_T#2756, #G_stored#2758, #G_stored#2801, #G_stored#2813, #G_stored#2826, #G_stored#2840, #frontier#2748, #frontier_alt#2764, #unvisited_alt#2773, #unvisited_in_dense#2775, G, frontier, level, level_idx, unvisited, ###frontier#2748_alt#2796_nnz_count#2799
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v16 = Finch.Scalar{false, Bool}(false)
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v18 = Finch.Scalar{0, Int64}(0)
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v21 = Finch.Scalar{0, Int64}(0)
        v22 = 1
        v24 = 1
    Finch.@finch_kernel function kernel_3e4cd471acf14f27975891978590c493_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v24)
        v20 .= false
        for v33 = 1:v22
            let v34 = v0[v33]
                if !isequal(v34,false)
                    for v35 = 1:v24
                        v20[v35] |= Finch.and(Finch.and(v34,v1[v35,v33]),v2[Finch.follow(v35)])
                    end
                end
            end
        end
        v21 .= 0
        for v36 = 1:v24
            v21[] += !isequal(v20[v36],false)
        end
        return v3,v4,v5,v6,v7,v20,v8,v9,v10,v11,v12,v13,v14,v15,v2,v16,v1,v0,v17,v18,v19,v21
    end
end)

function kernel_3e4cd471acf14f27975891978590c493(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v24)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v16 = Finch.Scalar{false, Bool}(glam_scalar_value(v16))
    glam_s_v18 = Finch.Scalar{0, Int64}(glam_scalar_value(v18))
    glam_s_v21 = Finch.Scalar{0, Int64}(glam_scalar_value(v21))
    glam_results = kernel_3e4cd471acf14f27975891978590c493_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, v15, glam_s_v16, v17, glam_s_v18, v19, v20, glam_s_v21, v22, v24)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v16, glam_s_v16)
    glam_scalar_store!(v18, glam_s_v18)
    glam_scalar_store!(v21, glam_s_v21)
    return map(x -> x === glam_s_v21 ? v21 : x === glam_s_v18 ? v18 : x === glam_s_v16 ? v16 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 72
# arguments: ###frontier#2748_alt#2796_stored#2843 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2748_alt#2796 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2756_stored#2760 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2820 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2848 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#2756 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2758 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2801 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2840 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2748 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2764 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2773 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2775 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2748_use_dense#2838 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#2748_to_sparse#2844 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2756_stored#2760, ##G_T#2756_stored#2808, ##G_T#2756_stored#2820, ##G_T#2756_stored#2834, ##G_T#2756_stored#2848, ##frontier#2748_alt#2796, ##frontier#2748_to_sparse#2844, ##frontier#2748_use_dense#2838, #G_T#2756, #G_stored#2758, #G_stored#2801, #G_stored#2813, #G_stored#2826, #G_stored#2840, #frontier#2748, #frontier_alt#2764, #unvisited_alt#2773, #unvisited_in_dense#2775, G, frontier, level, level_idx, unvisited
# reuses kernel_cc6234475c1c416e80d725f70c03bfef

# block kernel 73
# arguments: ##frontier#2748_alt#2796 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2756_stored#2760 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2820 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2848 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2748_use_dense#2838 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2756 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2758 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2801 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2840 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#2764 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2773 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2775 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier#2748 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2756_stored#2760, ##G_T#2756_stored#2808, ##G_T#2756_stored#2820, ##G_T#2756_stored#2834, ##G_T#2756_stored#2848, ##frontier#2748_alt#2796, ##frontier#2748_use_dense#2838, #G_T#2756, #G_stored#2758, #G_stored#2801, #G_stored#2813, #G_stored#2826, #G_stored#2840, #frontier#2748, #frontier_alt#2764, #unvisited_alt#2773, #unvisited_in_dense#2775, G, frontier, level, level_idx, unvisited
# reuses kernel_7cbf224e23264ea4b6767040a91b7746

# block kernel 74
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#2773 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#2756_stored#2760 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2820 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2848 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2748_alt#2796 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2748_use_dense#2838 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2756 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2758 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2801 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2840 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#2764 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2775 :: FiberTensorFType(ElementLevelFType(fv=False)), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier#2748 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2756_stored#2760, ##G_T#2756_stored#2808, ##G_T#2756_stored#2820, ##G_T#2756_stored#2834, ##G_T#2756_stored#2848, ##frontier#2748_alt#2796, ##frontier#2748_use_dense#2838, #G_T#2756, #G_stored#2758, #G_stored#2801, #G_stored#2813, #G_stored#2826, #G_stored#2840, #frontier#2748, #frontier_alt#2764, #unvisited_alt#2773, #unvisited_in_dense#2775, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v9 = Finch.Scalar{false, Bool}(false)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Scalar{0.0, Float64}(0.0)
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v17 = Finch.Scalar{false, Bool}(false)
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v19 = Finch.Scalar{0, Int64}(0)
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v21 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v22 = 1
        v24 = 1
    Finch.@finch_kernel function kernel_88c5b60ea65b47d08b3e7529c689708b_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v24)
        v21 .= false
        for v33 = 1:v22
            let v34 = v0[v33]
                if !isequal(v34,false)
                    for v35 = 1:v24
                        let v36 = v2[Finch.follow(v35)]
                            let v37 = v1[v35,v33]
                                if !isequal(Finch.and(Finch.and(v34,v37),v36),false)
                                    v21[v35] |= Finch.and(Finch.and(v34,v37),v36)
                                end
                            end
                        end
                    end
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v21,v16,v2,v17,v1,v0,v18,v19,v20
    end
end)

function kernel_88c5b60ea65b47d08b3e7529c689708b(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v24)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v9 = Finch.Scalar{false, Bool}(glam_scalar_value(v9))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v15))
    glam_s_v17 = Finch.Scalar{false, Bool}(glam_scalar_value(v17))
    glam_s_v19 = Finch.Scalar{0, Int64}(glam_scalar_value(v19))
    glam_results = kernel_88c5b60ea65b47d08b3e7529c689708b_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, v16, glam_s_v17, v18, glam_s_v19, v20, v21, v22, v24)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v17, glam_s_v17)
    glam_scalar_store!(v19, glam_s_v19)
    return map(x -> x === glam_s_v19 ? v19 : x === glam_s_v17 ? v17 : x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v9 ? v9 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 75
# arguments: ##frontier#2748_use_dense#2838 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#2756_stored#2760 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2820 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2848 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2748_alt#2796 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2756 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2758 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2801 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2840 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2748 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2764 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2773 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2775 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2748_in_dense#2798 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2756_stored#2760, ##G_T#2756_stored#2808, ##G_T#2756_stored#2820, ##G_T#2756_stored#2834, ##G_T#2756_stored#2848, ##frontier#2748_alt#2796, ##frontier#2748_in_dense#2798, #G_T#2756, #G_stored#2758, #G_stored#2801, #G_stored#2813, #G_stored#2826, #G_stored#2840, #frontier#2748, #frontier_alt#2764, #unvisited_alt#2773, #unvisited_in_dense#2775, G, frontier, level, level_idx, unvisited
# reuses kernel_5b08e45faf2b457bb4eb27fa88280a22

# block kernel 76
# arguments: #G_T#2756 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##unvisited_alt#2773_stored#2846 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_stored#2847 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2848 :: FiberTensorFType(ElementLevelFType(fv=0.0)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##frontier#2748_alt#2796 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2756_stored#2760 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2820 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2758 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2801 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2840 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2748 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2764 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2773 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2775 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2748_est#2849 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2748_use_dense#2845 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2756_stored#2760, ##G_T#2756_stored#2808, ##G_T#2756_stored#2820, ##G_T#2756_stored#2834, ##G_T#2756_stored#2848, ##frontier#2748_alt#2796, ##frontier#2748_use_dense#2845, #G_T#2756, #G_stored#2758, #G_stored#2801, #G_stored#2813, #G_stored#2826, #G_stored#2840, #frontier#2748, #frontier_alt#2764, #unvisited_alt#2773, #unvisited_in_dense#2775, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v17 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v18 = Finch.Scalar{false, Bool}(false)
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v21 = Finch.Scalar{0, Int64}(0)
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v23 = Finch.Scalar{0.0, Float64}(0.0)
        v24 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_f3c01097323e478c8d2d58960e3b1be7_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
        v23[] := min((max(min(finch_size(v0,0),v1[]),1) * max(min(min(v2[],v3[]),(finch_size(v4,0) / max(max(v2[],v3[]),1))),1)),finch_size(v5,0))
        v24[] := (v23[] > (0.04 * finch_size(v5,0)))
        return v6,v7,v8,v9,v3,v5,v24,v0,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v4,v20,v21,v22
    end
end)

function kernel_f3c01097323e478c8d2d58960e3b1be7(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24)
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v18 = Finch.Scalar{false, Bool}(glam_scalar_value(v18))
    glam_s_v21 = Finch.Scalar{0, Int64}(glam_scalar_value(v21))
    glam_s_v23 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v23))
    glam_s_v24 = Finch.Scalar{false, Bool}(glam_scalar_value(v24))
    glam_results = kernel_f3c01097323e478c8d2d58960e3b1be7_scalars(v0, glam_s_v1, glam_s_v2, glam_s_v3, v4, v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, v16, v17, glam_s_v18, v19, v20, glam_s_v21, v22, glam_s_v23, glam_s_v24)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v18, glam_s_v18)
    glam_scalar_store!(v21, glam_s_v21)
    glam_scalar_store!(v23, glam_s_v23)
    glam_scalar_store!(v24, glam_s_v24)
    return map(x -> x === glam_s_v24 ? v24 : x === glam_s_v23 ? v23 : x === glam_s_v21 ? v21 : x === glam_s_v18 ? v18 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 77
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_T#2756 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#2773 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#2756_stored#2760 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2820 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2848 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2758 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2801 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2840 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2748 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2764 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2775 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2748_alt#2796 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ###frontier#2748_alt#2796_nnz_count#2799 :: FiberTensorFType(ElementLevelFType(fv=0)), #short_circuit#7050 :: ShortCircuitScalarFType(_fill_value=StaticFill(False), _element_type=finch.bool)
# produces: ##G_T#2756_stored#2760, ##G_T#2756_stored#2808, ##G_T#2756_stored#2820, ##G_T#2756_stored#2834, ##G_T#2756_stored#2848, ##frontier#2748_alt#2796, #G_T#2756, #G_stored#2758, #G_stored#2801, #G_stored#2813, #G_stored#2826, #G_stored#2840, #frontier#2748, #frontier_alt#2764, #unvisited_alt#2773, #unvisited_in_dense#2775, G, frontier, level, level_idx, unvisited, ###frontier#2748_alt#2796_nnz_count#2799
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v15 = Finch.Scalar{false, Bool}(false)
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v18 = Finch.Scalar{0, Int64}(0)
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v21 = Finch.Scalar{0, Int64}(0)
        v22 = Finch.ShortCircuitScalar{false, Bool}()
        v23 = 1
        v24 = 1
    Finch.@finch_kernel function kernel_ddaf6d13aff6407096c531296df6588b_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
        v20 .= false
        v21 .= 0
        for v34 = 1:v24
            let v35 = v2[v34]
                if !isequal(v35,false)
                    v22 .= false
                    for v36 = 1:v23
                        v22[] |= Finch.and(Finch.and(v0[Finch.follow(v36)],v1[v36,v34]),v35)
                    end
                    v20[v34] |= v22[]
                    v21[] += !isequal(v22[],false)
                end
            end
        end
        return v3,v4,v5,v6,v7,v20,v1,v8,v9,v10,v11,v12,v13,v14,v2,v15,v16,v0,v17,v18,v19,v21
    end
end)

function kernel_ddaf6d13aff6407096c531296df6588b(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v15 = Finch.Scalar{false, Bool}(glam_scalar_value(v15))
    glam_s_v18 = Finch.Scalar{0, Int64}(glam_scalar_value(v18))
    glam_s_v21 = Finch.Scalar{0, Int64}(glam_scalar_value(v21))
    glam_results = kernel_ddaf6d13aff6407096c531296df6588b_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, glam_s_v15, v16, v17, glam_s_v18, v19, v20, glam_s_v21, v22, v23, v24)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v18, glam_s_v18)
    glam_scalar_store!(v21, glam_s_v21)
    return map(x -> x === glam_s_v21 ? v21 : x === glam_s_v18 ? v18 : x === glam_s_v15 ? v15 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 78
# arguments: ###frontier#2748_alt#2796_stored#2850 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2748_alt#2796 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2756_stored#2760 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2820 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2848 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#2756 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2758 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2801 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2840 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2748 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2764 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2773 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2775 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2748_use_dense#2845 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#2748_to_sparse#2851 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2756_stored#2760, ##G_T#2756_stored#2808, ##G_T#2756_stored#2820, ##G_T#2756_stored#2834, ##G_T#2756_stored#2848, ##frontier#2748_alt#2796, ##frontier#2748_to_sparse#2851, ##frontier#2748_use_dense#2845, #G_T#2756, #G_stored#2758, #G_stored#2801, #G_stored#2813, #G_stored#2826, #G_stored#2840, #frontier#2748, #frontier_alt#2764, #unvisited_alt#2773, #unvisited_in_dense#2775, G, frontier, level, level_idx, unvisited
# reuses kernel_cc6234475c1c416e80d725f70c03bfef

# block kernel 79
# arguments: ##frontier#2748_alt#2796 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2756_stored#2760 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2820 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2848 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2748_use_dense#2845 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2756 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2758 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2801 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2840 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#2764 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2773 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2775 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier#2748 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2756_stored#2760, ##G_T#2756_stored#2808, ##G_T#2756_stored#2820, ##G_T#2756_stored#2834, ##G_T#2756_stored#2848, ##frontier#2748_alt#2796, ##frontier#2748_use_dense#2845, #G_T#2756, #G_stored#2758, #G_stored#2801, #G_stored#2813, #G_stored#2826, #G_stored#2840, #frontier#2748, #frontier_alt#2764, #unvisited_alt#2773, #unvisited_in_dense#2775, G, frontier, level, level_idx, unvisited
# reuses kernel_7cbf224e23264ea4b6767040a91b7746

# block kernel 80
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_T#2756 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#2773 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#2756_stored#2760 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2820 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2848 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2748_alt#2796 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2748_use_dense#2845 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#2758 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2801 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2840 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#2764 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2775 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier#2748 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #short_circuit#7110 :: ShortCircuitScalarFType(_fill_value=StaticFill(False), _element_type=finch.bool)
# produces: ##G_T#2756_stored#2760, ##G_T#2756_stored#2808, ##G_T#2756_stored#2820, ##G_T#2756_stored#2834, ##G_T#2756_stored#2848, ##frontier#2748_alt#2796, ##frontier#2748_use_dense#2845, #G_T#2756, #G_stored#2758, #G_stored#2801, #G_stored#2813, #G_stored#2826, #G_stored#2840, #frontier#2748, #frontier_alt#2764, #unvisited_alt#2773, #unvisited_in_dense#2775, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v9 = Finch.Scalar{false, Bool}(false)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v16 = Finch.Scalar{false, Bool}(false)
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v19 = Finch.Scalar{0, Int64}(0)
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v21 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v22 = Finch.ShortCircuitScalar{false, Bool}()
        v23 = 1
        v24 = 1
    Finch.@finch_kernel function kernel_ad0951b41b6a4b028533aa8b94bfe71e_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
        v21 .= false
        for v34 = 1:v24
            let v35 = v2[v34]
                if !isequal(v35,false)
                    v22 .= false
                    for v36 = 1:v23
                        v22[] |= Finch.and(Finch.and(v0[Finch.follow(v36)],v1[v36,v34]),v35)
                    end
                    if !isequal(v22[],false)
                        v21[v34] |= v22[]
                    end
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v1,v10,v11,v12,v13,v14,v21,v15,v2,v16,v17,v0,v18,v19,v20
    end
end)

function kernel_ad0951b41b6a4b028533aa8b94bfe71e(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v9 = Finch.Scalar{false, Bool}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v16 = Finch.Scalar{false, Bool}(glam_scalar_value(v16))
    glam_s_v19 = Finch.Scalar{0, Int64}(glam_scalar_value(v19))
    glam_results = kernel_ad0951b41b6a4b028533aa8b94bfe71e_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, glam_s_v16, v17, v18, glam_s_v19, v20, v21, v22, v23, v24)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v16, glam_s_v16)
    glam_scalar_store!(v19, glam_s_v19)
    return map(x -> x === glam_s_v19 ? v19 : x === glam_s_v16 ? v16 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 81
# arguments: ##frontier#2748_use_dense#2845 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#2756_stored#2760 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2820 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2848 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2748_alt#2796 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2756 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2758 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2801 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2840 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2748 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2764 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2773 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2775 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2748_in_dense#2798 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2756_stored#2760, ##G_T#2756_stored#2808, ##G_T#2756_stored#2820, ##G_T#2756_stored#2834, ##G_T#2756_stored#2848, ##frontier#2748_alt#2796, ##frontier#2748_in_dense#2798, #G_T#2756, #G_stored#2758, #G_stored#2801, #G_stored#2813, #G_stored#2826, #G_stored#2840, #frontier#2748, #frontier_alt#2764, #unvisited_alt#2773, #unvisited_in_dense#2775, G, frontier, level, level_idx, unvisited
# reuses kernel_5b08e45faf2b457bb4eb27fa88280a22

# block kernel 82
# arguments: ##frontier#2748_stored#2769 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#2764 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2756_stored#2760 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2820 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2848 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2748_alt#2796 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2748_in_dense#2798 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2756 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2758 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2801 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2840 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2748 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2773 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2775 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_est#2770 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_use_dense#2768 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2756_stored#2760, ##G_T#2756_stored#2808, ##G_T#2756_stored#2820, ##G_T#2756_stored#2834, ##G_T#2756_stored#2848, ##frontier#2748_alt#2796, ##frontier#2748_in_dense#2798, #G_T#2756, #G_stored#2758, #G_stored#2801, #G_stored#2813, #G_stored#2826, #G_stored#2840, #frontier#2748, #frontier_alt#2764, #frontier_use_dense#2768, #unvisited_alt#2773, #unvisited_in_dense#2775, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v8 = Finch.Scalar{false, Bool}(false)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = Finch.Scalar{false, Bool}(false)
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v21 = Finch.Scalar{0, Int64}(0)
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v23 = Finch.Scalar{0.0, Float64}(0.0)
        v24 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_b7406cc4e0824331a08b8c7dd5fc30cc_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
        v23[] := min(max(v0[],1),finch_size(v1,0))
        v24[] := (v23[] > (0.04 * finch_size(v1,0)))
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v1,v24,v16,v17,v18,v19,v20,v21,v22
    end
end)

function kernel_b7406cc4e0824331a08b8c7dd5fc30cc(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v8 = Finch.Scalar{false, Bool}(glam_scalar_value(v8))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v17 = Finch.Scalar{false, Bool}(glam_scalar_value(v17))
    glam_s_v21 = Finch.Scalar{0, Int64}(glam_scalar_value(v21))
    glam_s_v23 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v23))
    glam_s_v24 = Finch.Scalar{false, Bool}(glam_scalar_value(v24))
    glam_results = kernel_b7406cc4e0824331a08b8c7dd5fc30cc_scalars(glam_s_v0, v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, glam_s_v8, v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, v16, glam_s_v17, v18, v19, v20, glam_s_v21, v22, glam_s_v23, glam_s_v24)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v17, glam_s_v17)
    glam_scalar_store!(v21, glam_s_v21)
    glam_scalar_store!(v23, glam_s_v23)
    glam_scalar_store!(v24, glam_s_v24)
    return map(x -> x === glam_s_v24 ? v24 : x === glam_s_v23 ? v23 : x === glam_s_v21 ? v21 : x === glam_s_v17 ? v17 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v8 ? v8 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 83
# arguments: ##frontier#2748_alt#2796 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2756_stored#2760 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2820 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2848 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2748_in_dense#2798 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2756 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2758 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2801 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2840 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2748 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2773 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2775 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2764 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier_alt#2764_nnz_count#2767 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#2756_stored#2760, ##G_T#2756_stored#2808, ##G_T#2756_stored#2820, ##G_T#2756_stored#2834, ##G_T#2756_stored#2848, ##frontier#2748_alt#2796, ##frontier#2748_in_dense#2798, #G_T#2756, #G_stored#2758, #G_stored#2801, #G_stored#2813, #G_stored#2826, #G_stored#2840, #frontier#2748, #frontier_alt#2764, #unvisited_alt#2773, #unvisited_in_dense#2775, G, frontier, level, level_idx, unvisited, ##frontier_alt#2764_nnz_count#2767
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{false, Bool}(false)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = Finch.Scalar{false, Bool}(false)
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v19 = Finch.Scalar{0, Int64}(0)
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v22 = Finch.Scalar{0, Int64}(0)
        v23 = 1
    Finch.@finch_kernel function kernel_4147c949d274457ab0b5572f4d1d326b_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
        v21 .= false
        v22 .= 0
        for v34 = 1:v23
            let v35 = v0[v34]
                v21[v34] <<Finch.initwrite(false)>>= v35
                v22[] += !isequal(v35,false)
            end
        end
        return v1,v2,v3,v4,v5,v0,v6,v7,v8,v9,v10,v11,v12,v13,v21,v14,v15,v16,v17,v18,v19,v20,v22
    end
end)

function kernel_4147c949d274457ab0b5572f4d1d326b(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23)
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v15 = Finch.Scalar{false, Bool}(glam_scalar_value(v15))
    glam_s_v19 = Finch.Scalar{0, Int64}(glam_scalar_value(v19))
    glam_s_v22 = Finch.Scalar{0, Int64}(glam_scalar_value(v22))
    glam_results = kernel_4147c949d274457ab0b5572f4d1d326b_scalars(v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, glam_s_v15, v16, v17, v18, glam_s_v19, v20, v21, glam_s_v22, v23)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v19, glam_s_v19)
    glam_scalar_store!(v22, glam_s_v22)
    return map(x -> x === glam_s_v22 ? v22 : x === glam_s_v19 ? v19 : x === glam_s_v15 ? v15 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 84
# arguments: ##frontier_alt#2764_stored#2771 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#2764 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2756_stored#2760 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2820 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2848 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2748_alt#2796 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2748_in_dense#2798 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2756 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2758 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2801 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2840 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2748 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2773 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2775 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_use_dense#2768 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_to_sparse#2772 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2756_stored#2760, ##G_T#2756_stored#2808, ##G_T#2756_stored#2820, ##G_T#2756_stored#2834, ##G_T#2756_stored#2848, ##frontier#2748_alt#2796, ##frontier#2748_in_dense#2798, #G_T#2756, #G_stored#2758, #G_stored#2801, #G_stored#2813, #G_stored#2826, #G_stored#2840, #frontier#2748, #frontier_alt#2764, #frontier_to_sparse#2772, #frontier_use_dense#2768, #unvisited_alt#2773, #unvisited_in_dense#2775, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v8 = Finch.Scalar{false, Bool}(false)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = Finch.Scalar{false, Bool}(false)
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v21 = Finch.Scalar{0, Int64}(0)
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v23 = Finch.Scalar{false, Bool}(false)
        v24 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_d671495a99b44310a1d7322aae9a58d6_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
        v23[] := (v0[] > (0.04 * finch_size(v1,0)))
        v24 .= false
        v24[] <<Finch.initwrite(false)>>= !(v23[])
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v1,v24,v23,v16,v17,v18,v19,v20,v21,v22
    end
end)

function kernel_d671495a99b44310a1d7322aae9a58d6(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v8 = Finch.Scalar{false, Bool}(glam_scalar_value(v8))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v17 = Finch.Scalar{false, Bool}(glam_scalar_value(v17))
    glam_s_v21 = Finch.Scalar{0, Int64}(glam_scalar_value(v21))
    glam_s_v23 = Finch.Scalar{false, Bool}(glam_scalar_value(v23))
    glam_s_v24 = Finch.Scalar{false, Bool}(glam_scalar_value(v24))
    glam_results = kernel_d671495a99b44310a1d7322aae9a58d6_scalars(glam_s_v0, v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, glam_s_v8, v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, v16, glam_s_v17, v18, v19, v20, glam_s_v21, v22, glam_s_v23, glam_s_v24)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v17, glam_s_v17)
    glam_scalar_store!(v21, glam_s_v21)
    glam_scalar_store!(v23, glam_s_v23)
    glam_scalar_store!(v24, glam_s_v24)
    return map(x -> x === glam_s_v24 ? v24 : x === glam_s_v23 ? v23 : x === glam_s_v21 ? v21 : x === glam_s_v17 ? v17 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v8 ? v8 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 85
# arguments: ##frontier#2748_alt#2796 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2756_stored#2760 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2820 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2848 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2748_in_dense#2798 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2756 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2758 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2801 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2840 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2748 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2764 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_use_dense#2768 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#2773 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2775 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2756_stored#2760, ##G_T#2756_stored#2808, ##G_T#2756_stored#2820, ##G_T#2756_stored#2834, ##G_T#2756_stored#2848, ##frontier#2748_alt#2796, ##frontier#2748_in_dense#2798, #G_T#2756, #G_stored#2758, #G_stored#2801, #G_stored#2813, #G_stored#2826, #G_stored#2840, #frontier#2748, #frontier_alt#2764, #frontier_use_dense#2768, #unvisited_alt#2773, #unvisited_in_dense#2775, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{false, Bool}(false)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v15 = Finch.Scalar{false, Bool}(false)
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = Finch.Scalar{false, Bool}(false)
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v20 = Finch.Scalar{0, Int64}(0)
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v22 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v23 = 1
    Finch.@finch_kernel function kernel_2cd6458b45694e708cc6e88479f58071_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
        v22 .= false
        for v34 = 1:v23
            let v35 = v0[v34]
                if !isequal(v35,false)
                    v22[v34] <<Finch.initwrite(false)>>= v35
                end
            end
        end
        return v1,v2,v3,v4,v5,v0,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v22,v19,v20,v21
    end
end)

function kernel_2cd6458b45694e708cc6e88479f58071(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23)
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v15 = Finch.Scalar{false, Bool}(glam_scalar_value(v15))
    glam_s_v17 = Finch.Scalar{false, Bool}(glam_scalar_value(v17))
    glam_s_v20 = Finch.Scalar{0, Int64}(glam_scalar_value(v20))
    glam_results = kernel_2cd6458b45694e708cc6e88479f58071_scalars(v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, glam_s_v15, v16, glam_s_v17, v18, v19, glam_s_v20, v21, v22, v23)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v17, glam_s_v17)
    glam_scalar_store!(v20, glam_s_v20)
    return map(x -> x === glam_s_v20 ? v20 : x === glam_s_v17 ? v17 : x === glam_s_v15 ? v15 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 86
# arguments: ##frontier#2748_alt#2796 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2756_stored#2760 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2820 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2848 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2748_in_dense#2798 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2756 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2758 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2801 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2840 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2748 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2764 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_use_dense#2768 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#2773 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2775 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2756_stored#2760, ##G_T#2756_stored#2808, ##G_T#2756_stored#2820, ##G_T#2756_stored#2834, ##G_T#2756_stored#2848, ##frontier#2748_alt#2796, ##frontier#2748_in_dense#2798, #G_T#2756, #G_stored#2758, #G_stored#2801, #G_stored#2813, #G_stored#2826, #G_stored#2840, #frontier#2748, #frontier_alt#2764, #frontier_use_dense#2768, #unvisited_alt#2773, #unvisited_in_dense#2775, G, frontier, level, level_idx, unvisited
# reuses kernel_2cd6458b45694e708cc6e88479f58071

# block kernel 87
# arguments: ##frontier#2748_stored#2769 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#2764 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2756_stored#2760 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2820 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2848 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2748_alt#2796 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2748_in_dense#2798 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2756 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2758 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2801 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2840 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2748 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2773 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2775 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_est#2770 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_use_dense#2768 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2756_stored#2760, ##G_T#2756_stored#2808, ##G_T#2756_stored#2820, ##G_T#2756_stored#2834, ##G_T#2756_stored#2848, ##frontier#2748_alt#2796, ##frontier#2748_in_dense#2798, #G_T#2756, #G_stored#2758, #G_stored#2801, #G_stored#2813, #G_stored#2826, #G_stored#2840, #frontier#2748, #frontier_alt#2764, #frontier_use_dense#2768, #unvisited_alt#2773, #unvisited_in_dense#2775, G, frontier, level, level_idx, unvisited
# reuses kernel_b7406cc4e0824331a08b8c7dd5fc30cc

# block kernel 88
# arguments: #frontier#2748 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#2756_stored#2760 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2820 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2848 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2748_alt#2796 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2748_in_dense#2798 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2756 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2758 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2801 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2840 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_alt#2773 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2775 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2764 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier_alt#2764_nnz_count#2767 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#2756_stored#2760, ##G_T#2756_stored#2808, ##G_T#2756_stored#2820, ##G_T#2756_stored#2834, ##G_T#2756_stored#2848, ##frontier#2748_alt#2796, ##frontier#2748_in_dense#2798, #G_T#2756, #G_stored#2758, #G_stored#2801, #G_stored#2813, #G_stored#2826, #G_stored#2840, #frontier#2748, #frontier_alt#2764, #unvisited_alt#2773, #unvisited_in_dense#2775, G, frontier, level, level_idx, unvisited, ##frontier_alt#2764_nnz_count#2767
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v7 = Finch.Scalar{false, Bool}(false)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = Finch.Scalar{false, Bool}(false)
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v19 = Finch.Scalar{0, Int64}(0)
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v22 = Finch.Scalar{0, Int64}(0)
        v23 = 1
    Finch.@finch_kernel function kernel_b30c8560c5b94748a8723b99cf84d46e_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
        v21 .= false
        v22 .= 0
        for v34 = 1:v23
            let v35 = v0[v34]
                v21[v34] <<Finch.initwrite(false)>>= v35
                v22[] += !isequal(v35,false)
            end
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v0,v21,v14,v15,v16,v17,v18,v19,v20,v22
    end
end)

function kernel_b30c8560c5b94748a8723b99cf84d46e(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23)
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{false, Bool}(glam_scalar_value(v7))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v15 = Finch.Scalar{false, Bool}(glam_scalar_value(v15))
    glam_s_v19 = Finch.Scalar{0, Int64}(glam_scalar_value(v19))
    glam_s_v22 = Finch.Scalar{0, Int64}(glam_scalar_value(v22))
    glam_results = kernel_b30c8560c5b94748a8723b99cf84d46e_scalars(v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, glam_s_v15, v16, v17, v18, glam_s_v19, v20, v21, glam_s_v22, v23)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v19, glam_s_v19)
    glam_scalar_store!(v22, glam_s_v22)
    return map(x -> x === glam_s_v22 ? v22 : x === glam_s_v19 ? v19 : x === glam_s_v15 ? v15 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v7 ? v7 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 89
# arguments: ##frontier_alt#2764_stored#2771 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#2764 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2756_stored#2760 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2820 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2848 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2748_alt#2796 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2748_in_dense#2798 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2756 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2758 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2801 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2840 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2748 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2773 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2775 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_use_dense#2768 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_to_sparse#2772 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2756_stored#2760, ##G_T#2756_stored#2808, ##G_T#2756_stored#2820, ##G_T#2756_stored#2834, ##G_T#2756_stored#2848, ##frontier#2748_alt#2796, ##frontier#2748_in_dense#2798, #G_T#2756, #G_stored#2758, #G_stored#2801, #G_stored#2813, #G_stored#2826, #G_stored#2840, #frontier#2748, #frontier_alt#2764, #frontier_to_sparse#2772, #frontier_use_dense#2768, #unvisited_alt#2773, #unvisited_in_dense#2775, G, frontier, level, level_idx, unvisited
# reuses kernel_d671495a99b44310a1d7322aae9a58d6

# block kernel 90
# arguments: #frontier_alt#2764 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2756_stored#2760 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2820 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2848 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2748_alt#2796 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2748_in_dense#2798 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2756 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2758 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2801 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2840 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2748 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_use_dense#2768 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#2773 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2775 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2756_stored#2760, ##G_T#2756_stored#2808, ##G_T#2756_stored#2820, ##G_T#2756_stored#2834, ##G_T#2756_stored#2848, ##frontier#2748_alt#2796, ##frontier#2748_in_dense#2798, #G_T#2756, #G_stored#2758, #G_stored#2801, #G_stored#2813, #G_stored#2826, #G_stored#2840, #frontier#2748, #frontier_alt#2764, #frontier_use_dense#2768, #unvisited_alt#2773, #unvisited_in_dense#2775, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v7 = Finch.Scalar{false, Bool}(false)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = Finch.Scalar{false, Bool}(false)
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = Finch.Scalar{false, Bool}(false)
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v20 = Finch.Scalar{0, Int64}(0)
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v22 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v23 = 1
    Finch.@finch_kernel function kernel_16d0eddbe0a44985a7819e69f0a233ff_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
        v22 .= false
        for v34 = 1:v23
            let v35 = v0[v34]
                if !isequal(v35,false)
                    v22[v34] <<Finch.initwrite(false)>>= v35
                end
            end
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v0,v15,v16,v17,v18,v22,v19,v20,v21
    end
end)

function kernel_16d0eddbe0a44985a7819e69f0a233ff(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23)
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{false, Bool}(glam_scalar_value(v7))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v15 = Finch.Scalar{false, Bool}(glam_scalar_value(v15))
    glam_s_v17 = Finch.Scalar{false, Bool}(glam_scalar_value(v17))
    glam_s_v20 = Finch.Scalar{0, Int64}(glam_scalar_value(v20))
    glam_results = kernel_16d0eddbe0a44985a7819e69f0a233ff_scalars(v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, glam_s_v15, v16, glam_s_v17, v18, v19, glam_s_v20, v21, v22, v23)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v17, glam_s_v17)
    glam_scalar_store!(v20, glam_s_v20)
    return map(x -> x === glam_s_v20 ? v20 : x === glam_s_v17 ? v17 : x === glam_s_v15 ? v15 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v7 ? v7 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 91
# arguments: #frontier#2748 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#2756_stored#2760 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2820 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2848 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2748_alt#2796 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2748_in_dense#2798 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2756 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2758 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2801 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2840 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#2764 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_use_dense#2768 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#2773 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2775 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2756_stored#2760, ##G_T#2756_stored#2808, ##G_T#2756_stored#2820, ##G_T#2756_stored#2834, ##G_T#2756_stored#2848, ##frontier#2748_alt#2796, ##frontier#2748_in_dense#2798, #G_T#2756, #G_stored#2758, #G_stored#2801, #G_stored#2813, #G_stored#2826, #G_stored#2840, #frontier#2748, #frontier_alt#2764, #frontier_use_dense#2768, #unvisited_alt#2773, #unvisited_in_dense#2775, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v7 = Finch.Scalar{false, Bool}(false)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v15 = Finch.Scalar{false, Bool}(false)
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = Finch.Scalar{false, Bool}(false)
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v20 = Finch.Scalar{0, Int64}(0)
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v22 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v23 = 1
    Finch.@finch_kernel function kernel_15e06cb4159b4333bbd85abe437c15be_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
        v22 .= false
        for v34 = 1:v23
            let v35 = v0[v34]
                if !isequal(v35,false)
                    v22[v34] <<Finch.initwrite(false)>>= v35
                end
            end
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v0,v14,v15,v16,v17,v18,v22,v19,v20,v21
    end
end)

function kernel_15e06cb4159b4333bbd85abe437c15be(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23)
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{false, Bool}(glam_scalar_value(v7))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v15 = Finch.Scalar{false, Bool}(glam_scalar_value(v15))
    glam_s_v17 = Finch.Scalar{false, Bool}(glam_scalar_value(v17))
    glam_s_v20 = Finch.Scalar{0, Int64}(glam_scalar_value(v20))
    glam_results = kernel_15e06cb4159b4333bbd85abe437c15be_scalars(v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, glam_s_v15, v16, glam_s_v17, v18, v19, glam_s_v20, v21, v22, v23)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v17, glam_s_v17)
    glam_scalar_store!(v20, glam_s_v20)
    return map(x -> x === glam_s_v20 ? v20 : x === glam_s_v17 ? v17 : x === glam_s_v15 ? v15 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v7 ? v7 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 92
# arguments: #frontier_use_dense#2768 :: FiberTensorFType(ElementLevelFType(fv=False)), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#2756_stored#2760 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2820 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2848 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2748_alt#2796 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2748_in_dense#2798 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2756 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2758 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2801 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2840 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2748 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2764 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2773 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2775 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#2766 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2756_stored#2760, ##G_T#2756_stored#2808, ##G_T#2756_stored#2820, ##G_T#2756_stored#2834, ##G_T#2756_stored#2848, ##frontier#2748_alt#2796, ##frontier#2748_in_dense#2798, #G_T#2756, #G_stored#2758, #G_stored#2801, #G_stored#2813, #G_stored#2826, #G_stored#2840, #frontier#2748, #frontier_alt#2764, #frontier_in_dense#2766, #frontier_use_dense#2768, #unvisited_alt#2773, #unvisited_in_dense#2775, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Scalar{false, Bool}(false)
        v1 = Finch.Scalar{0, Int64}(0)
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v8 = Finch.Scalar{false, Bool}(false)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v17 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v18 = Finch.Scalar{false, Bool}(false)
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v20 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v23 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_ae63c0ab63aa484dad02fa2349a0946d_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
        v23 .= false
        v23[] <<Finch.initwrite(false)>>= v0[]
        v1[] += 1
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v23,v0,v17,v18,v19,v20,v21,v1,v22
    end
end)

function kernel_ae63c0ab63aa484dad02fa2349a0946d(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0, Int64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v8 = Finch.Scalar{false, Bool}(glam_scalar_value(v8))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v18 = Finch.Scalar{false, Bool}(glam_scalar_value(v18))
    glam_s_v23 = Finch.Scalar{false, Bool}(glam_scalar_value(v23))
    glam_results = kernel_ae63c0ab63aa484dad02fa2349a0946d_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, glam_s_v8, v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, v16, v17, glam_s_v18, v19, v20, v21, v22, glam_s_v23)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v18, glam_s_v18)
    glam_scalar_store!(v23, glam_s_v23)
    return map(x -> x === glam_s_v23 ? v23 : x === glam_s_v18 ? v18 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v8 ? v8 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 93
# arguments: ##frontier_alt#2764_stored#2853 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2760 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2820 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2848 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2748_alt#2796 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2748_in_dense#2798 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2756 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2758 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2801 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2840 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2748 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2764 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#2766 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#2773 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2775 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), nonempty :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2756_stored#2760, ##G_T#2756_stored#2808, ##G_T#2756_stored#2820, ##G_T#2756_stored#2834, ##G_T#2756_stored#2848, ##frontier#2748_alt#2796, ##frontier#2748_in_dense#2798, #G_T#2756, #G_stored#2758, #G_stored#2801, #G_stored#2813, #G_stored#2826, #G_stored#2840, #frontier#2748, #frontier_alt#2764, #frontier_in_dense#2766, #unvisited_alt#2773, #unvisited_in_dense#2775, G, frontier, level, level_idx, nonempty, unvisited
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v7 = Finch.Scalar{false, Bool}(false)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v16 = Finch.Scalar{false, Bool}(false)
        v17 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v18 = Finch.Scalar{false, Bool}(false)
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v20 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v22 = Finch.Scalar{0, Int64}(0)
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v24 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_85dcc8cf19c645a98c88a66238dcb1a5_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
        v24 .= false
        v24[] <<Finch.initwrite(false)>>= (v0[] > 0.0)
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v24,v23
    end
end)

function kernel_85dcc8cf19c645a98c88a66238dcb1a5(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{false, Bool}(glam_scalar_value(v7))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v16 = Finch.Scalar{false, Bool}(glam_scalar_value(v16))
    glam_s_v18 = Finch.Scalar{false, Bool}(glam_scalar_value(v18))
    glam_s_v22 = Finch.Scalar{0, Int64}(glam_scalar_value(v22))
    glam_s_v24 = Finch.Scalar{false, Bool}(glam_scalar_value(v24))
    glam_results = kernel_85dcc8cf19c645a98c88a66238dcb1a5_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, v15, glam_s_v16, v17, glam_s_v18, v19, v20, v21, glam_s_v22, v23, glam_s_v24)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v16, glam_s_v16)
    glam_scalar_store!(v18, glam_s_v18)
    glam_scalar_store!(v22, glam_s_v22)
    glam_scalar_store!(v24, glam_s_v24)
    return map(x -> x === glam_s_v24 ? v24 : x === glam_s_v22 ? v22 : x === glam_s_v18 ? v18 : x === glam_s_v16 ? v16 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v7 ? v7 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 94
# arguments: #frontier_stored#2854 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2760 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2820 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2848 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2748_alt#2796 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2748_in_dense#2798 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2756 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2758 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2801 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2840 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2748 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2764 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#2766 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#2773 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2775 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), nonempty :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2756_stored#2760, ##G_T#2756_stored#2808, ##G_T#2756_stored#2820, ##G_T#2756_stored#2834, ##G_T#2756_stored#2848, ##frontier#2748_alt#2796, ##frontier#2748_in_dense#2798, #G_T#2756, #G_stored#2758, #G_stored#2801, #G_stored#2813, #G_stored#2826, #G_stored#2840, #frontier#2748, #frontier_alt#2764, #frontier_in_dense#2766, #unvisited_alt#2773, #unvisited_in_dense#2775, G, frontier, level, level_idx, nonempty, unvisited
# reuses kernel_85dcc8cf19c645a98c88a66238dcb1a5

# block kernel 95
# arguments: #unvisited_in_dense#2775 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#2748_in_dense#2798 :: FiberTensorFType(ElementLevelFType(fv=False)), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #unvisited_in_alt#2795 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#2748_in_dense#2798, #unvisited_in_alt#2795, level
eval(let
        v0 = Finch.Scalar{false, Bool}(false)
        v1 = Finch.Scalar{false, Bool}(false)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v3 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_3e6acfd525254eb2bf12a95694d8c3f4_scalars(v0,v1,v2,v3)
        v3 .= false
        v3[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v3,v2
    end
end)

function kernel_3e6acfd525254eb2bf12a95694d8c3f4(v0, v1, v2, v3)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{false, Bool}(glam_scalar_value(v1))
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_results = kernel_3e6acfd525254eb2bf12a95694d8c3f4_scalars(glam_s_v0, glam_s_v1, v2, glam_s_v3)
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
    local _init_arg_2749, frontier, _init_arg_2750, level, _init_arg_2751, unvisited, _unvisited_nnz_count_2776, level_idx, nonempty, _init_arg_2752, _frontier_2748, _G_T_2756, _G_stored_2758, __G_T_2756_stored_2760, _init_arg_2765, _frontier_alt_2764, __frontier_alt_2764_nnz_count_2767, _frontier_in_dense_2766, _init_arg_2774, _unvisited_alt_2773, _unvisited_in_dense_2775, _init_arg_2797, __frontier_2748_alt_2796, ___frontier_2748_alt_2796_nnz_count_2799, __frontier_2748_in_dense_2798, _G_stored_2801, __G_T_2756_stored_2808, _G_stored_2813, __G_T_2756_stored_2820, _G_stored_2826, __G_T_2756_stored_2834, _G_stored_2840, __G_T_2756_stored_2848, _unvisited_stored_2778, _unvisited_est_2779, _unvisited_use_dense_2777, _unvisited_nnz_delta_3172, _unvisited_stored_2780, _unvisited_to_sparse_2781, __unvisited_alt_2773_stored_2782, _unvisited_est_2783, _unvisited_stored_2784, _unvisited_to_sparse_2785, _frontier_stored_2757, _unvisited_stored_2759, _push_pull_cost_2761, _push_pull_cost_2762, _push_pull_condition_2763, _unvisited_stored_2802, __frontier_2748_est_2803, __frontier_2748_use_dense_2800, ___frontier_2748_alt_2796_stored_2804, __frontier_2748_to_sparse_2805, _unvisited_stored_2807, __frontier_2748_est_2809, __frontier_2748_use_dense_2806, _short_circuit_4143, ___frontier_2748_alt_2796_stored_2810, __frontier_2748_to_sparse_2811, _short_circuit_4203, __unvisited_alt_2773_stored_2814, __frontier_2748_est_2815, __frontier_2748_use_dense_2812, ___frontier_2748_alt_2796_stored_2816, __frontier_2748_to_sparse_2817, __unvisited_alt_2773_stored_2819, __frontier_2748_est_2821, __frontier_2748_use_dense_2818, _short_circuit_4903, ___frontier_2748_alt_2796_stored_2822, __frontier_2748_to_sparse_2823, _short_circuit_4963, _frontier_stored_2852, _unvisited_stored_2787, _unvisited_est_2788, _unvisited_use_dense_2786, _unvisited_nnz_delta_5309, _unvisited_stored_2789, _unvisited_to_sparse_2790, __unvisited_alt_2773_stored_2791, _unvisited_est_2792, _unvisited_stored_2793, _unvisited_to_sparse_2794, _frontier_stored_2825, _unvisited_stored_2827, __frontier_2748_est_2828, __frontier_2748_use_dense_2824, ___frontier_2748_alt_2796_stored_2829, __frontier_2748_to_sparse_2830, _unvisited_stored_2832, _frontier_stored_2833, __frontier_2748_est_2835, __frontier_2748_use_dense_2831, _short_circuit_6286, ___frontier_2748_alt_2796_stored_2836, __frontier_2748_to_sparse_2837, _short_circuit_6346, _frontier_stored_2839, __unvisited_alt_2773_stored_2841, __frontier_2748_est_2842, __frontier_2748_use_dense_2838, ___frontier_2748_alt_2796_stored_2843, __frontier_2748_to_sparse_2844, __unvisited_alt_2773_stored_2846, _frontier_stored_2847, __frontier_2748_est_2849, __frontier_2748_use_dense_2845, _short_circuit_7050, ___frontier_2748_alt_2796_stored_2850, __frontier_2748_to_sparse_2851, _short_circuit_7110, __frontier_2748_stored_2769, _frontier_est_2770, _frontier_use_dense_2768, __frontier_alt_2764_stored_2771, _frontier_to_sparse_2772, __frontier_alt_2764_stored_2853, _frontier_stored_2854, _unvisited_in_alt_2795
    glam_args = (G, source, )
    _init_arg_2749 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_2749, G, source, ) = kernel_120202c746524024abfccba8d5ce31fe(G, source, _init_arg_2749)
    frontier = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_2749[]))), Int(_init_arg_2749[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_2749[])), Finch.PlusOneVector(Int64[])))
    _init_arg_2749 = glam_release!(_init_arg_2749, glam_args)
    _init_arg_2750 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_2750, G, frontier, source, ) = kernel_5ac26a1cce664bcc9c6d2e595f11b4a0(G, frontier, source, _init_arg_2750)
    level = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, fill(Int64(0), Int(_init_arg_2750[]))), Int(_init_arg_2750[])))
    _init_arg_2750 = glam_release!(_init_arg_2750, glam_args)
    _init_arg_2751 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_2751, G, frontier, level, source, ) = kernel_dfc0a6db314349dbaccf63a005308dbb(G, frontier, level, source, _init_arg_2751)
    unvisited = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_2751[]))), Int(_init_arg_2751[])))
    _init_arg_2751 = glam_release!(_init_arg_2751, glam_args)
    _unvisited_nnz_count_2776 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
    _unvisited_nnz_count_2776 = glam_release!(_unvisited_nnz_count_2776, glam_args)
    level_idx = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    nonempty = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    _init_arg_2752 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _unvisited_nnz_count_2776 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_2752, G, frontier, level, level_idx, nonempty, unvisited, _unvisited_nnz_count_2776, ) = kernel_d4bb6b7e6f6b43749242571927913f11(frontier, source, unvisited, G, level, level_idx, nonempty, _init_arg_2752, _unvisited_nnz_count_2776, finch_size(unvisited, 0))
    _frontier_2748 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_2752[]))), Int(_init_arg_2752[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_2752[])), Finch.PlusOneVector(Int64[])))
    _init_arg_2752 = glam_release!(_init_arg_2752, glam_args)
    _G_T_2756 = glam_transpose(G, (1, 0,))
    _G_stored_2758 = glam_dimension_size(G, 1)
    __G_T_2756_stored_2760 = glam_dimension_size(_G_T_2756, 1)
    _init_arg_2765 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (__G_T_2756_stored_2760, _G_T_2756, _G_stored_2758, _frontier_2748, _init_arg_2765, G, frontier, level, level_idx, nonempty, unvisited, ) = kernel_824001e2aef946d3a65dc5238de2cb30(frontier, __G_T_2756_stored_2760, _G_T_2756, _G_stored_2758, _frontier_2748, G, level, level_idx, nonempty, unvisited, _init_arg_2765)
    _frontier_alt_2764 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_2765[]))), Int(_init_arg_2765[])))
    _init_arg_2765 = glam_release!(_init_arg_2765, glam_args)
    __frontier_alt_2764_nnz_count_2767 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
    _frontier_in_dense_2766 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    _init_arg_2774 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (__G_T_2756_stored_2760, _G_T_2756, _G_stored_2758, _frontier_2748, _frontier_alt_2764, _frontier_in_dense_2766, _init_arg_2774, G, frontier, level, level_idx, nonempty, unvisited, ) = kernel_3ad5d103b2d24794b44bd12b0323ba24(unvisited, __G_T_2756_stored_2760, _G_T_2756, _G_stored_2758, _frontier_2748, _frontier_alt_2764, G, frontier, level, level_idx, nonempty, _frontier_in_dense_2766, _init_arg_2774)
    _unvisited_alt_2773 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_2774[]))), Int(_init_arg_2774[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_2774[])), Finch.PlusOneVector(Int64[])))
    _init_arg_2774 = glam_release!(_init_arg_2774, glam_args)
    _unvisited_in_dense_2775 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    _init_arg_2797 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (__G_T_2756_stored_2760, _G_T_2756, _G_stored_2758, _frontier_2748, _frontier_alt_2764, _frontier_in_dense_2766, _init_arg_2797, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, nonempty, unvisited, ) = kernel_f20a570eee8f4b029f572c4b0fe5ee4c(_frontier_2748, __G_T_2756_stored_2760, _G_T_2756, _G_stored_2758, _frontier_alt_2764, _frontier_in_dense_2766, _unvisited_alt_2773, G, frontier, level, level_idx, nonempty, unvisited, _unvisited_in_dense_2775, _init_arg_2797)
    __frontier_2748_alt_2796 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_2797[]))), Int(_init_arg_2797[])))
    _init_arg_2797 = glam_release!(_init_arg_2797, glam_args)
    ___frontier_2748_alt_2796_nnz_count_2799 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
    __frontier_2748_in_dense_2798 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    (__G_T_2756_stored_2760, __frontier_2748_alt_2796, __frontier_2748_in_dense_2798, _G_T_2756, _G_stored_2758, _frontier_2748, _frontier_alt_2764, _frontier_in_dense_2766, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, nonempty, unvisited, ) = kernel_3ade012a01d0495280fbe4558ebf2e8a(__G_T_2756_stored_2760, __frontier_2748_alt_2796, _G_T_2756, _G_stored_2758, _frontier_2748, _frontier_alt_2764, _frontier_in_dense_2766, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, nonempty, unvisited, __frontier_2748_in_dense_2798)
    _G_stored_2801 = glam_dimension_size(G, 1)
    __G_T_2756_stored_2808 = glam_dimension_size(_G_T_2756, 1)
    _G_stored_2813 = glam_dimension_size(G, 1)
    __G_T_2756_stored_2820 = glam_dimension_size(_G_T_2756, 1)
    _G_stored_2826 = glam_dimension_size(G, 1)
    __G_T_2756_stored_2834 = glam_dimension_size(_G_T_2756, 1)
    _G_stored_2840 = glam_dimension_size(G, 1)
    __G_T_2756_stored_2848 = glam_dimension_size(_G_T_2756, 1)
    while nonempty[]
        nonempty = glam_release!(nonempty, glam_args)
        __frontier_2748_in_dense_2798 = glam_release!(__frontier_2748_in_dense_2798, glam_args)
        if _frontier_in_dense_2766[]
            _frontier_in_dense_2766 = glam_release!(_frontier_in_dense_2766, glam_args)
            if _unvisited_in_dense_2775[]
                _unvisited_in_dense_2775 = glam_release!(_unvisited_in_dense_2775, glam_args)
                _unvisited_stored_2778 = glam_nnz(unvisited, _unvisited_nnz_count_2776, 0)
                _unvisited_est_2779 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _unvisited_use_dense_2777 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_use_dense_2777, G, frontier, level, level_idx, unvisited, ) = kernel_413592553d704f7b8759dac9f7772d61(_unvisited_stored_2778, _frontier_alt_2764, unvisited, __G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _unvisited_alt_2773, G, frontier, level, level_idx, _unvisited_est_2779, _unvisited_use_dense_2777)
                _unvisited_est_2779 = glam_release!(_unvisited_est_2779, glam_args)
                _unvisited_stored_2778 = glam_release!(_unvisited_stored_2778, glam_args)
                if _unvisited_use_dense_2777[]
                    _unvisited_nnz_delta_3172 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    (__G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, G, frontier, level, level_idx, unvisited, _unvisited_nnz_count_2776, ) = kernel_08b2d767f7fe42f3b3680f04e4c08ddf(level, _frontier_alt_2764, level_idx, unvisited, __G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _unvisited_alt_2773, G, frontier, _unvisited_nnz_count_2776, _unvisited_nnz_delta_3172, finch_size(level, 0))
                    _unvisited_nnz_delta_3172 = glam_release!(_unvisited_nnz_delta_3172, glam_args)
                    _unvisited_use_dense_2777 = glam_release!(_unvisited_use_dense_2777, glam_args)
                    _unvisited_stored_2780 = glam_nnz(unvisited, _unvisited_nnz_count_2776, 0)
                    _unvisited_use_dense_2777 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    _unvisited_to_sparse_2781 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_to_sparse_2781, _unvisited_use_dense_2777, G, frontier, level, level_idx, unvisited, ) = kernel_a0c036ad82574f29876c56561ad1c0fa(_unvisited_stored_2780, unvisited, __G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, G, frontier, level, level_idx, _unvisited_use_dense_2777, _unvisited_to_sparse_2781)
                    _unvisited_stored_2780 = glam_release!(_unvisited_stored_2780, glam_args)
                    if _unvisited_to_sparse_2781[]
                        _unvisited_to_sparse_2781 = glam_release!(_unvisited_to_sparse_2781, glam_args)
                        _unvisited_alt_2773 = glam_release!(_unvisited_alt_2773, glam_args)
                        _unvisited_alt_2773 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(unvisited, 0), ))
                        (__G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_use_dense_2777, G, frontier, level, level_idx, unvisited, ) = kernel_5be20b66a93344faa511fc44eb1fd8e7(unvisited, __G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_use_dense_2777, G, frontier, level, level_idx, _unvisited_alt_2773, finch_size(unvisited, 0))
                    else
                        _unvisited_to_sparse_2781 = glam_release!(_unvisited_to_sparse_2781, glam_args)
                    end
                else
                    _unvisited_alt_2773 = glam_release!(_unvisited_alt_2773, glam_args)
                    _unvisited_alt_2773 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(level, 0), ))
                    (__G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_use_dense_2777, G, frontier, level, level_idx, unvisited, ) = kernel_894dba947d41453591e728126a7d3633(level, _frontier_alt_2764, level_idx, unvisited, __G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _unvisited_use_dense_2777, G, frontier, _unvisited_alt_2773, finch_size(level, 0))
                end
            else
                _unvisited_in_dense_2775 = glam_release!(_unvisited_in_dense_2775, glam_args)
                __unvisited_alt_2773_stored_2782 = glam_dimension_size(_unvisited_alt_2773, 0)
                _unvisited_est_2783 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _unvisited_use_dense_2777 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_use_dense_2777, G, frontier, level, level_idx, unvisited, ) = kernel_413592553d704f7b8759dac9f7772d61(__unvisited_alt_2773_stored_2782, _frontier_alt_2764, unvisited, __G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _unvisited_alt_2773, G, frontier, level, level_idx, _unvisited_est_2783, _unvisited_use_dense_2777)
                __unvisited_alt_2773_stored_2782 = glam_release!(__unvisited_alt_2773_stored_2782, glam_args)
                _unvisited_est_2783 = glam_release!(_unvisited_est_2783, glam_args)
                if _unvisited_use_dense_2777[]
                    _unvisited_nnz_count_2776 = glam_release!(_unvisited_nnz_count_2776, glam_args)
                    unvisited = glam_release!(unvisited, glam_args)
                    unvisited = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(level, 0), ))
                    _unvisited_nnz_count_2776 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    (__G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, G, frontier, level, level_idx, unvisited, _unvisited_nnz_count_2776, ) = kernel_f8079a991e8a472cb17f56439191bdc7(level, _frontier_alt_2764, level_idx, _unvisited_alt_2773, __G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, G, frontier, unvisited, _unvisited_nnz_count_2776, finch_size(level, 0))
                    _unvisited_use_dense_2777 = glam_release!(_unvisited_use_dense_2777, glam_args)
                    _unvisited_stored_2784 = glam_nnz(unvisited, _unvisited_nnz_count_2776, 0)
                    _unvisited_use_dense_2777 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    _unvisited_to_sparse_2785 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_to_sparse_2785, _unvisited_use_dense_2777, G, frontier, level, level_idx, unvisited, ) = kernel_a0c036ad82574f29876c56561ad1c0fa(_unvisited_stored_2784, unvisited, __G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, G, frontier, level, level_idx, _unvisited_use_dense_2777, _unvisited_to_sparse_2785)
                    _unvisited_stored_2784 = glam_release!(_unvisited_stored_2784, glam_args)
                    if _unvisited_to_sparse_2785[]
                        _unvisited_to_sparse_2785 = glam_release!(_unvisited_to_sparse_2785, glam_args)
                        _unvisited_alt_2773 = glam_release!(_unvisited_alt_2773, glam_args)
                        _unvisited_alt_2773 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(unvisited, 0), ))
                        (__G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_use_dense_2777, G, frontier, level, level_idx, unvisited, ) = kernel_5be20b66a93344faa511fc44eb1fd8e7(unvisited, __G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_use_dense_2777, G, frontier, level, level_idx, _unvisited_alt_2773, finch_size(unvisited, 0))
                    else
                        _unvisited_to_sparse_2785 = glam_release!(_unvisited_to_sparse_2785, glam_args)
                    end
                else
                    (__G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_use_dense_2777, G, frontier, level, level_idx, unvisited, ) = kernel_4142854fbe9346d1bfa87e8344210ccc(level, _frontier_alt_2764, level_idx, _unvisited_alt_2773, __G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _unvisited_use_dense_2777, G, frontier, unvisited, finch_size(level, 0))
                end
            end
            _unvisited_in_dense_2775 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (__G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_in_dense_2775, _unvisited_use_dense_2777, G, frontier, level, level_idx, unvisited, ) = kernel_be39f1833bf04210ba037c399506a53d(_unvisited_use_dense_2777, __G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, G, frontier, level, level_idx, unvisited, _unvisited_in_dense_2775)
            _frontier_stored_2757 = glam_nnz(_frontier_alt_2764, __frontier_alt_2764_nnz_count_2767, 0)
            if _unvisited_use_dense_2777[]
                _unvisited_use_dense_2777 = glam_release!(_unvisited_use_dense_2777, glam_args)
                _unvisited_stored_2759 = glam_nnz(unvisited, _unvisited_nnz_count_2776, 0)
                _push_pull_cost_2761 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _push_pull_cost_2762 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _push_pull_condition_2763 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _push_pull_condition_2763, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, ) = kernel_6113a0d7713243abb8adb7647a2bff9b(_frontier_stored_2757, G, _G_stored_2758, _unvisited_stored_2759, _G_T_2756, __G_T_2756_stored_2760, _frontier_alt_2764, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _unvisited_alt_2773, _unvisited_in_dense_2775, frontier, level, level_idx, unvisited, _push_pull_cost_2761, _push_pull_cost_2762, _push_pull_condition_2763)
                _frontier_stored_2757 = glam_release!(_frontier_stored_2757, glam_args)
                _push_pull_cost_2761 = glam_release!(_push_pull_cost_2761, glam_args)
                _push_pull_cost_2762 = glam_release!(_push_pull_cost_2762, glam_args)
                _unvisited_stored_2759 = glam_release!(_unvisited_stored_2759, glam_args)
                if _push_pull_condition_2763[]
                    _push_pull_condition_2763 = glam_release!(_push_pull_condition_2763, glam_args)
                    _unvisited_stored_2802 = glam_nnz(unvisited, _unvisited_nnz_count_2776, 0)
                    __frontier_2748_est_2803 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __frontier_2748_use_dense_2800 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, __frontier_2748_use_dense_2800, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, ) = kernel_d853ad57eb9a410fad064440781082c0(_frontier_alt_2764, G, _G_stored_2801, _unvisited_stored_2802, __frontier_2748_alt_2796, __G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, _G_T_2756, _G_stored_2758, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _unvisited_alt_2773, _unvisited_in_dense_2775, frontier, level, level_idx, unvisited, __frontier_2748_est_2803, __frontier_2748_use_dense_2800)
                    __frontier_2748_est_2803 = glam_release!(__frontier_2748_est_2803, glam_args)
                    _unvisited_stored_2802 = glam_release!(_unvisited_stored_2802, glam_args)
                    if __frontier_2748_use_dense_2800[]
                        ___frontier_2748_alt_2796_nnz_count_2799 = glam_release!(___frontier_2748_alt_2796_nnz_count_2799, glam_args)
                        __frontier_2748_alt_2796 = glam_release!(__frontier_2748_alt_2796, glam_args)
                        __frontier_2748_alt_2796 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(G, 1), ))
                        ___frontier_2748_alt_2796_nnz_count_2799 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        (__G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, ___frontier_2748_alt_2796_nnz_count_2799, ) = kernel_25e6e930e76048bbb1dba6e6cf278fcc(_frontier_alt_2764, G, unvisited, __G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _unvisited_alt_2773, _unvisited_in_dense_2775, frontier, level, level_idx, __frontier_2748_alt_2796, ___frontier_2748_alt_2796_nnz_count_2799, finch_size(_frontier_alt_2764, 0), finch_size(G, 1))
                        __frontier_2748_use_dense_2800 = glam_release!(__frontier_2748_use_dense_2800, glam_args)
                        ___frontier_2748_alt_2796_stored_2804 = glam_nnz(__frontier_2748_alt_2796, ___frontier_2748_alt_2796_nnz_count_2799, 0)
                        __frontier_2748_use_dense_2800 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        __frontier_2748_to_sparse_2805 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (__G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, __frontier_2748_to_sparse_2805, __frontier_2748_use_dense_2800, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, ) = kernel_cc6234475c1c416e80d725f70c03bfef(___frontier_2748_alt_2796_stored_2804, __frontier_2748_alt_2796, __G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, __frontier_2748_use_dense_2800, __frontier_2748_to_sparse_2805)
                        ___frontier_2748_alt_2796_stored_2804 = glam_release!(___frontier_2748_alt_2796_stored_2804, glam_args)
                        if __frontier_2748_to_sparse_2805[]
                            __frontier_2748_to_sparse_2805 = glam_release!(__frontier_2748_to_sparse_2805, glam_args)
                            _frontier_2748 = glam_release!(_frontier_2748, glam_args)
                            _frontier_2748 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(__frontier_2748_alt_2796, 0), ))
                            (__G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, __frontier_2748_use_dense_2800, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, ) = kernel_7cbf224e23264ea4b6767040a91b7746(__frontier_2748_alt_2796, __G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_use_dense_2800, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, _frontier_2748, finch_size(__frontier_2748_alt_2796, 0))
                        else
                            __frontier_2748_to_sparse_2805 = glam_release!(__frontier_2748_to_sparse_2805, glam_args)
                        end
                    else
                        _frontier_2748 = glam_release!(_frontier_2748, glam_args)
                        _frontier_2748 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(G, 1), ))
                        (__G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, __frontier_2748_use_dense_2800, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, ) = kernel_14e36136bafd4ad0ae2f519003eb8846(_frontier_alt_2764, G, unvisited, __G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, __frontier_2748_use_dense_2800, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _unvisited_alt_2773, _unvisited_in_dense_2775, frontier, level, level_idx, _frontier_2748, finch_size(_frontier_alt_2764, 0), finch_size(G, 1))
                    end
                    __frontier_2748_in_dense_2798 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, __frontier_2748_in_dense_2798, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, ) = kernel_5b08e45faf2b457bb4eb27fa88280a22(__frontier_2748_use_dense_2800, __G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, __frontier_2748_in_dense_2798)
                    __frontier_2748_use_dense_2800 = glam_release!(__frontier_2748_use_dense_2800, glam_args)
                else
                    _push_pull_condition_2763 = glam_release!(_push_pull_condition_2763, glam_args)
                    _unvisited_stored_2807 = glam_nnz(unvisited, _unvisited_nnz_count_2776, 0)
                    __frontier_2748_est_2809 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __frontier_2748_use_dense_2806 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, __frontier_2748_use_dense_2806, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, ) = kernel_e3e83929e0ec478e887712559b5836ff(_G_T_2756, _unvisited_stored_2807, _frontier_alt_2764, __G_T_2756_stored_2808, __frontier_2748_alt_2796, __G_T_2756_stored_2760, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, __frontier_2748_est_2809, __frontier_2748_use_dense_2806)
                    __frontier_2748_est_2809 = glam_release!(__frontier_2748_est_2809, glam_args)
                    _unvisited_stored_2807 = glam_release!(_unvisited_stored_2807, glam_args)
                    if __frontier_2748_use_dense_2806[]
                        ___frontier_2748_alt_2796_nnz_count_2799 = glam_release!(___frontier_2748_alt_2796_nnz_count_2799, glam_args)
                        __frontier_2748_alt_2796 = glam_release!(__frontier_2748_alt_2796, glam_args)
                        __frontier_2748_alt_2796 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_G_T_2756, 0), ))
                        ___frontier_2748_alt_2796_nnz_count_2799 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        _short_circuit_4143 = Finch.ShortCircuitScalar{false, Bool}()
                        (__G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, ___frontier_2748_alt_2796_nnz_count_2799, ) = kernel_35841567990b4d318208fa8349f5762b(_frontier_alt_2764, _G_T_2756, unvisited, __G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, __frontier_2748_alt_2796, ___frontier_2748_alt_2796_nnz_count_2799, _short_circuit_4143, finch_size(_frontier_alt_2764, 0), finch_size(_G_T_2756, 0))
                        __frontier_2748_use_dense_2806 = glam_release!(__frontier_2748_use_dense_2806, glam_args)
                        _short_circuit_4143 = glam_release!(_short_circuit_4143, glam_args)
                        ___frontier_2748_alt_2796_stored_2810 = glam_nnz(__frontier_2748_alt_2796, ___frontier_2748_alt_2796_nnz_count_2799, 0)
                        __frontier_2748_use_dense_2806 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        __frontier_2748_to_sparse_2811 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (__G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, __frontier_2748_to_sparse_2811, __frontier_2748_use_dense_2806, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, ) = kernel_cc6234475c1c416e80d725f70c03bfef(___frontier_2748_alt_2796_stored_2810, __frontier_2748_alt_2796, __G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, __frontier_2748_use_dense_2806, __frontier_2748_to_sparse_2811)
                        ___frontier_2748_alt_2796_stored_2810 = glam_release!(___frontier_2748_alt_2796_stored_2810, glam_args)
                        if __frontier_2748_to_sparse_2811[]
                            __frontier_2748_to_sparse_2811 = glam_release!(__frontier_2748_to_sparse_2811, glam_args)
                            _frontier_2748 = glam_release!(_frontier_2748, glam_args)
                            _frontier_2748 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(__frontier_2748_alt_2796, 0), ))
                            (__G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, __frontier_2748_use_dense_2806, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, ) = kernel_7cbf224e23264ea4b6767040a91b7746(__frontier_2748_alt_2796, __G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_use_dense_2806, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, _frontier_2748, finch_size(__frontier_2748_alt_2796, 0))
                        else
                            __frontier_2748_to_sparse_2811 = glam_release!(__frontier_2748_to_sparse_2811, glam_args)
                        end
                    else
                        _frontier_2748 = glam_release!(_frontier_2748, glam_args)
                        _frontier_2748 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_G_T_2756, 0), ))
                        _short_circuit_4203 = Finch.ShortCircuitScalar{false, Bool}()
                        (__G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, __frontier_2748_use_dense_2806, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, ) = kernel_b7cbd52391354056a242a0e01ab8a640(_frontier_alt_2764, _G_T_2756, unvisited, __G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, __frontier_2748_use_dense_2806, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, _frontier_2748, _short_circuit_4203, finch_size(_frontier_alt_2764, 0), finch_size(_G_T_2756, 0))
                        _short_circuit_4203 = glam_release!(_short_circuit_4203, glam_args)
                    end
                    __frontier_2748_in_dense_2798 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, __frontier_2748_in_dense_2798, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, ) = kernel_5b08e45faf2b457bb4eb27fa88280a22(__frontier_2748_use_dense_2806, __G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, __frontier_2748_in_dense_2798)
                    __frontier_2748_use_dense_2806 = glam_release!(__frontier_2748_use_dense_2806, glam_args)
                end
            else
                _unvisited_use_dense_2777 = glam_release!(_unvisited_use_dense_2777, glam_args)
                _unvisited_stored_2759 = glam_dimension_size(_unvisited_alt_2773, 0)
                _push_pull_cost_2761 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _push_pull_cost_2762 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _push_pull_condition_2763 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _push_pull_condition_2763, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, ) = kernel_6113a0d7713243abb8adb7647a2bff9b(_frontier_stored_2757, G, _G_stored_2758, _unvisited_stored_2759, _G_T_2756, __G_T_2756_stored_2760, _frontier_alt_2764, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _unvisited_alt_2773, _unvisited_in_dense_2775, frontier, level, level_idx, unvisited, _push_pull_cost_2761, _push_pull_cost_2762, _push_pull_condition_2763)
                _frontier_stored_2757 = glam_release!(_frontier_stored_2757, glam_args)
                _push_pull_cost_2761 = glam_release!(_push_pull_cost_2761, glam_args)
                _push_pull_cost_2762 = glam_release!(_push_pull_cost_2762, glam_args)
                _unvisited_stored_2759 = glam_release!(_unvisited_stored_2759, glam_args)
                if _push_pull_condition_2763[]
                    _push_pull_condition_2763 = glam_release!(_push_pull_condition_2763, glam_args)
                    __unvisited_alt_2773_stored_2814 = glam_dimension_size(_unvisited_alt_2773, 0)
                    __frontier_2748_est_2815 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __frontier_2748_use_dense_2812 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, __frontier_2748_use_dense_2812, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, ) = kernel_6c884fa6379b4285ae103fce603e8a68(_frontier_alt_2764, G, _G_stored_2813, __unvisited_alt_2773_stored_2814, __frontier_2748_alt_2796, __G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2826, _G_stored_2840, _frontier_2748, _unvisited_alt_2773, _unvisited_in_dense_2775, frontier, level, level_idx, unvisited, __frontier_2748_est_2815, __frontier_2748_use_dense_2812)
                    __frontier_2748_est_2815 = glam_release!(__frontier_2748_est_2815, glam_args)
                    __unvisited_alt_2773_stored_2814 = glam_release!(__unvisited_alt_2773_stored_2814, glam_args)
                    if __frontier_2748_use_dense_2812[]
                        ___frontier_2748_alt_2796_nnz_count_2799 = glam_release!(___frontier_2748_alt_2796_nnz_count_2799, glam_args)
                        __frontier_2748_alt_2796 = glam_release!(__frontier_2748_alt_2796, glam_args)
                        __frontier_2748_alt_2796 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(G, 1), ))
                        ___frontier_2748_alt_2796_nnz_count_2799 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        (__G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, ___frontier_2748_alt_2796_nnz_count_2799, ) = kernel_e216ac514a4c4d9fa9be1d51a2dc5cac(_frontier_alt_2764, G, _unvisited_alt_2773, __G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _unvisited_in_dense_2775, frontier, level, level_idx, unvisited, __frontier_2748_alt_2796, ___frontier_2748_alt_2796_nnz_count_2799, finch_size(_frontier_alt_2764, 0), finch_size(G, 1))
                        __frontier_2748_use_dense_2812 = glam_release!(__frontier_2748_use_dense_2812, glam_args)
                        ___frontier_2748_alt_2796_stored_2816 = glam_nnz(__frontier_2748_alt_2796, ___frontier_2748_alt_2796_nnz_count_2799, 0)
                        __frontier_2748_use_dense_2812 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        __frontier_2748_to_sparse_2817 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (__G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, __frontier_2748_to_sparse_2817, __frontier_2748_use_dense_2812, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, ) = kernel_cc6234475c1c416e80d725f70c03bfef(___frontier_2748_alt_2796_stored_2816, __frontier_2748_alt_2796, __G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, __frontier_2748_use_dense_2812, __frontier_2748_to_sparse_2817)
                        ___frontier_2748_alt_2796_stored_2816 = glam_release!(___frontier_2748_alt_2796_stored_2816, glam_args)
                        if __frontier_2748_to_sparse_2817[]
                            __frontier_2748_to_sparse_2817 = glam_release!(__frontier_2748_to_sparse_2817, glam_args)
                            _frontier_2748 = glam_release!(_frontier_2748, glam_args)
                            _frontier_2748 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(__frontier_2748_alt_2796, 0), ))
                            (__G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, __frontier_2748_use_dense_2812, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, ) = kernel_7cbf224e23264ea4b6767040a91b7746(__frontier_2748_alt_2796, __G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_use_dense_2812, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, _frontier_2748, finch_size(__frontier_2748_alt_2796, 0))
                        else
                            __frontier_2748_to_sparse_2817 = glam_release!(__frontier_2748_to_sparse_2817, glam_args)
                        end
                    else
                        _frontier_2748 = glam_release!(_frontier_2748, glam_args)
                        _frontier_2748 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(G, 1), ))
                        (__G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, __frontier_2748_use_dense_2812, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, ) = kernel_7bdf0ffa4d60400daa83bd6f0e09bf46(_frontier_alt_2764, G, _unvisited_alt_2773, __G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, __frontier_2748_use_dense_2812, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _unvisited_in_dense_2775, frontier, level, level_idx, unvisited, _frontier_2748, finch_size(_frontier_alt_2764, 0), finch_size(G, 1))
                    end
                    __frontier_2748_in_dense_2798 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, __frontier_2748_in_dense_2798, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, ) = kernel_5b08e45faf2b457bb4eb27fa88280a22(__frontier_2748_use_dense_2812, __G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, __frontier_2748_in_dense_2798)
                    __frontier_2748_use_dense_2812 = glam_release!(__frontier_2748_use_dense_2812, glam_args)
                else
                    _push_pull_condition_2763 = glam_release!(_push_pull_condition_2763, glam_args)
                    __unvisited_alt_2773_stored_2819 = glam_dimension_size(_unvisited_alt_2773, 0)
                    __frontier_2748_est_2821 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __frontier_2748_use_dense_2818 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, __frontier_2748_use_dense_2818, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, ) = kernel_79170365e24748d3841faa2080dc211e(_G_T_2756, __unvisited_alt_2773_stored_2819, _frontier_alt_2764, __G_T_2756_stored_2820, __frontier_2748_alt_2796, __G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2834, __G_T_2756_stored_2848, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, __frontier_2748_est_2821, __frontier_2748_use_dense_2818)
                    __frontier_2748_est_2821 = glam_release!(__frontier_2748_est_2821, glam_args)
                    __unvisited_alt_2773_stored_2819 = glam_release!(__unvisited_alt_2773_stored_2819, glam_args)
                    if __frontier_2748_use_dense_2818[]
                        ___frontier_2748_alt_2796_nnz_count_2799 = glam_release!(___frontier_2748_alt_2796_nnz_count_2799, glam_args)
                        __frontier_2748_alt_2796 = glam_release!(__frontier_2748_alt_2796, glam_args)
                        __frontier_2748_alt_2796 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_G_T_2756, 0), ))
                        ___frontier_2748_alt_2796_nnz_count_2799 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        _short_circuit_4903 = Finch.ShortCircuitScalar{false, Bool}()
                        (__G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, ___frontier_2748_alt_2796_nnz_count_2799, ) = kernel_a8fbc736b74d4681a4c03914f539638c(_frontier_alt_2764, _G_T_2756, _unvisited_alt_2773, __G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, __frontier_2748_alt_2796, ___frontier_2748_alt_2796_nnz_count_2799, _short_circuit_4903, finch_size(_frontier_alt_2764, 0), finch_size(_G_T_2756, 0))
                        __frontier_2748_use_dense_2818 = glam_release!(__frontier_2748_use_dense_2818, glam_args)
                        _short_circuit_4903 = glam_release!(_short_circuit_4903, glam_args)
                        ___frontier_2748_alt_2796_stored_2822 = glam_nnz(__frontier_2748_alt_2796, ___frontier_2748_alt_2796_nnz_count_2799, 0)
                        __frontier_2748_use_dense_2818 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        __frontier_2748_to_sparse_2823 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (__G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, __frontier_2748_to_sparse_2823, __frontier_2748_use_dense_2818, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, ) = kernel_cc6234475c1c416e80d725f70c03bfef(___frontier_2748_alt_2796_stored_2822, __frontier_2748_alt_2796, __G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, __frontier_2748_use_dense_2818, __frontier_2748_to_sparse_2823)
                        ___frontier_2748_alt_2796_stored_2822 = glam_release!(___frontier_2748_alt_2796_stored_2822, glam_args)
                        if __frontier_2748_to_sparse_2823[]
                            __frontier_2748_to_sparse_2823 = glam_release!(__frontier_2748_to_sparse_2823, glam_args)
                            _frontier_2748 = glam_release!(_frontier_2748, glam_args)
                            _frontier_2748 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(__frontier_2748_alt_2796, 0), ))
                            (__G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, __frontier_2748_use_dense_2818, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, ) = kernel_7cbf224e23264ea4b6767040a91b7746(__frontier_2748_alt_2796, __G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_use_dense_2818, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, _frontier_2748, finch_size(__frontier_2748_alt_2796, 0))
                        else
                            __frontier_2748_to_sparse_2823 = glam_release!(__frontier_2748_to_sparse_2823, glam_args)
                        end
                    else
                        _frontier_2748 = glam_release!(_frontier_2748, glam_args)
                        _frontier_2748 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_G_T_2756, 0), ))
                        _short_circuit_4963 = Finch.ShortCircuitScalar{false, Bool}()
                        (__G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, __frontier_2748_use_dense_2818, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, ) = kernel_8bfd1edb93a34076a426e77efd26d230(_frontier_alt_2764, _G_T_2756, _unvisited_alt_2773, __G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, __frontier_2748_use_dense_2818, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, _frontier_2748, _short_circuit_4963, finch_size(_frontier_alt_2764, 0), finch_size(_G_T_2756, 0))
                        _short_circuit_4963 = glam_release!(_short_circuit_4963, glam_args)
                    end
                    __frontier_2748_in_dense_2798 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, __frontier_2748_in_dense_2798, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, ) = kernel_5b08e45faf2b457bb4eb27fa88280a22(__frontier_2748_use_dense_2818, __G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, __frontier_2748_in_dense_2798)
                    __frontier_2748_use_dense_2818 = glam_release!(__frontier_2748_use_dense_2818, glam_args)
                end
            end
        else
            _frontier_in_dense_2766 = glam_release!(_frontier_in_dense_2766, glam_args)
            _frontier_stored_2852 = glam_dimension_size(frontier, 0)
            if _unvisited_in_dense_2775[]
                _unvisited_in_dense_2775 = glam_release!(_unvisited_in_dense_2775, glam_args)
                _unvisited_stored_2787 = glam_nnz(unvisited, _unvisited_nnz_count_2776, 0)
                _unvisited_est_2788 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _unvisited_use_dense_2786 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_use_dense_2786, G, frontier, level, level_idx, unvisited, ) = kernel_36146a15ed084e8faa4661d880207c46(_unvisited_stored_2787, frontier, _frontier_stored_2852, unvisited, __G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, G, level, level_idx, _unvisited_est_2788, _unvisited_use_dense_2786)
                _frontier_stored_2852 = glam_release!(_frontier_stored_2852, glam_args)
                _unvisited_est_2788 = glam_release!(_unvisited_est_2788, glam_args)
                _unvisited_stored_2787 = glam_release!(_unvisited_stored_2787, glam_args)
                if _unvisited_use_dense_2786[]
                    _unvisited_nnz_delta_5309 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    (__G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, G, frontier, level, level_idx, unvisited, _unvisited_nnz_count_2776, ) = kernel_452e601893c84eddae62d5117ce8ede6(level, frontier, level_idx, unvisited, __G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, G, _unvisited_nnz_count_2776, _unvisited_nnz_delta_5309, finch_size(level, 0))
                    _unvisited_nnz_delta_5309 = glam_release!(_unvisited_nnz_delta_5309, glam_args)
                    _unvisited_use_dense_2786 = glam_release!(_unvisited_use_dense_2786, glam_args)
                    _unvisited_stored_2789 = glam_nnz(unvisited, _unvisited_nnz_count_2776, 0)
                    _unvisited_use_dense_2786 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    _unvisited_to_sparse_2790 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_to_sparse_2790, _unvisited_use_dense_2786, G, frontier, level, level_idx, unvisited, ) = kernel_a0c036ad82574f29876c56561ad1c0fa(_unvisited_stored_2789, unvisited, __G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, G, frontier, level, level_idx, _unvisited_use_dense_2786, _unvisited_to_sparse_2790)
                    _unvisited_stored_2789 = glam_release!(_unvisited_stored_2789, glam_args)
                    if _unvisited_to_sparse_2790[]
                        _unvisited_to_sparse_2790 = glam_release!(_unvisited_to_sparse_2790, glam_args)
                        _unvisited_alt_2773 = glam_release!(_unvisited_alt_2773, glam_args)
                        _unvisited_alt_2773 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(unvisited, 0), ))
                        (__G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_use_dense_2786, G, frontier, level, level_idx, unvisited, ) = kernel_5be20b66a93344faa511fc44eb1fd8e7(unvisited, __G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_use_dense_2786, G, frontier, level, level_idx, _unvisited_alt_2773, finch_size(unvisited, 0))
                    else
                        _unvisited_to_sparse_2790 = glam_release!(_unvisited_to_sparse_2790, glam_args)
                    end
                else
                    _unvisited_alt_2773 = glam_release!(_unvisited_alt_2773, glam_args)
                    _unvisited_alt_2773 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(level, 0), ))
                    (__G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_use_dense_2786, G, frontier, level, level_idx, unvisited, ) = kernel_971ca470466d42f892cc9aa0b6512f86(level, frontier, level_idx, unvisited, __G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_use_dense_2786, G, _unvisited_alt_2773, finch_size(level, 0))
                end
            else
                _unvisited_in_dense_2775 = glam_release!(_unvisited_in_dense_2775, glam_args)
                __unvisited_alt_2773_stored_2791 = glam_dimension_size(_unvisited_alt_2773, 0)
                _unvisited_est_2792 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _unvisited_use_dense_2786 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_use_dense_2786, G, frontier, level, level_idx, unvisited, ) = kernel_36146a15ed084e8faa4661d880207c46(__unvisited_alt_2773_stored_2791, frontier, _frontier_stored_2852, unvisited, __G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, G, level, level_idx, _unvisited_est_2792, _unvisited_use_dense_2786)
                __unvisited_alt_2773_stored_2791 = glam_release!(__unvisited_alt_2773_stored_2791, glam_args)
                _frontier_stored_2852 = glam_release!(_frontier_stored_2852, glam_args)
                _unvisited_est_2792 = glam_release!(_unvisited_est_2792, glam_args)
                if _unvisited_use_dense_2786[]
                    _unvisited_nnz_count_2776 = glam_release!(_unvisited_nnz_count_2776, glam_args)
                    unvisited = glam_release!(unvisited, glam_args)
                    unvisited = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(level, 0), ))
                    _unvisited_nnz_count_2776 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    (__G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, G, frontier, level, level_idx, unvisited, _unvisited_nnz_count_2776, ) = kernel_652f6986de804d88a915214b3a475a43(level, frontier, level_idx, _unvisited_alt_2773, __G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, G, unvisited, _unvisited_nnz_count_2776, finch_size(level, 0))
                    _unvisited_use_dense_2786 = glam_release!(_unvisited_use_dense_2786, glam_args)
                    _unvisited_stored_2793 = glam_nnz(unvisited, _unvisited_nnz_count_2776, 0)
                    _unvisited_use_dense_2786 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    _unvisited_to_sparse_2794 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_to_sparse_2794, _unvisited_use_dense_2786, G, frontier, level, level_idx, unvisited, ) = kernel_a0c036ad82574f29876c56561ad1c0fa(_unvisited_stored_2793, unvisited, __G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, G, frontier, level, level_idx, _unvisited_use_dense_2786, _unvisited_to_sparse_2794)
                    _unvisited_stored_2793 = glam_release!(_unvisited_stored_2793, glam_args)
                    if _unvisited_to_sparse_2794[]
                        _unvisited_to_sparse_2794 = glam_release!(_unvisited_to_sparse_2794, glam_args)
                        _unvisited_alt_2773 = glam_release!(_unvisited_alt_2773, glam_args)
                        _unvisited_alt_2773 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(unvisited, 0), ))
                        (__G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_use_dense_2786, G, frontier, level, level_idx, unvisited, ) = kernel_5be20b66a93344faa511fc44eb1fd8e7(unvisited, __G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_use_dense_2786, G, frontier, level, level_idx, _unvisited_alt_2773, finch_size(unvisited, 0))
                    else
                        _unvisited_to_sparse_2794 = glam_release!(_unvisited_to_sparse_2794, glam_args)
                    end
                else
                    (__G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_use_dense_2786, G, frontier, level, level_idx, unvisited, ) = kernel_12d9480d08e04eaab7801c28c2a6b796(level, frontier, level_idx, _unvisited_alt_2773, __G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_use_dense_2786, G, unvisited, finch_size(level, 0))
                end
            end
            _unvisited_in_dense_2775 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (__G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_in_dense_2775, _unvisited_use_dense_2786, G, frontier, level, level_idx, unvisited, ) = kernel_be39f1833bf04210ba037c399506a53d(_unvisited_use_dense_2786, __G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, G, frontier, level, level_idx, unvisited, _unvisited_in_dense_2775)
            _frontier_stored_2757 = glam_dimension_size(frontier, 0)
            if _unvisited_use_dense_2786[]
                _unvisited_use_dense_2786 = glam_release!(_unvisited_use_dense_2786, glam_args)
                _unvisited_stored_2759 = glam_nnz(unvisited, _unvisited_nnz_count_2776, 0)
                _push_pull_cost_2761 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _push_pull_cost_2762 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _push_pull_condition_2763 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _push_pull_condition_2763, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, ) = kernel_ce1c75d1d31f4a3d9be867559d2f1af5(_frontier_stored_2757, G, _G_stored_2758, _unvisited_stored_2759, _G_T_2756, __G_T_2756_stored_2760, frontier, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_in_dense_2775, level, level_idx, unvisited, _push_pull_cost_2761, _push_pull_cost_2762, _push_pull_condition_2763)
                _frontier_stored_2757 = glam_release!(_frontier_stored_2757, glam_args)
                _push_pull_cost_2761 = glam_release!(_push_pull_cost_2761, glam_args)
                _push_pull_cost_2762 = glam_release!(_push_pull_cost_2762, glam_args)
                _unvisited_stored_2759 = glam_release!(_unvisited_stored_2759, glam_args)
                if _push_pull_condition_2763[]
                    _push_pull_condition_2763 = glam_release!(_push_pull_condition_2763, glam_args)
                    _frontier_stored_2825 = glam_dimension_size(frontier, 0)
                    _unvisited_stored_2827 = glam_nnz(unvisited, _unvisited_nnz_count_2776, 0)
                    __frontier_2748_est_2828 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __frontier_2748_use_dense_2824 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, __frontier_2748_use_dense_2824, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, ) = kernel_746824b965124aa08170acf8c087599d(_frontier_stored_2825, G, _G_stored_2826, _unvisited_stored_2827, __frontier_2748_alt_2796, __G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_in_dense_2775, frontier, level, level_idx, unvisited, __frontier_2748_est_2828, __frontier_2748_use_dense_2824)
                    __frontier_2748_est_2828 = glam_release!(__frontier_2748_est_2828, glam_args)
                    _frontier_stored_2825 = glam_release!(_frontier_stored_2825, glam_args)
                    _unvisited_stored_2827 = glam_release!(_unvisited_stored_2827, glam_args)
                    if __frontier_2748_use_dense_2824[]
                        ___frontier_2748_alt_2796_nnz_count_2799 = glam_release!(___frontier_2748_alt_2796_nnz_count_2799, glam_args)
                        __frontier_2748_alt_2796 = glam_release!(__frontier_2748_alt_2796, glam_args)
                        __frontier_2748_alt_2796 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(G, 1), ))
                        ___frontier_2748_alt_2796_nnz_count_2799 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        (__G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, ___frontier_2748_alt_2796_nnz_count_2799, ) = kernel_cbc59634a1b74a459a237f6a7404b7e1(frontier, G, unvisited, __G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_in_dense_2775, level, level_idx, __frontier_2748_alt_2796, ___frontier_2748_alt_2796_nnz_count_2799, finch_size(frontier, 0), finch_size(G, 1))
                        __frontier_2748_use_dense_2824 = glam_release!(__frontier_2748_use_dense_2824, glam_args)
                        ___frontier_2748_alt_2796_stored_2829 = glam_nnz(__frontier_2748_alt_2796, ___frontier_2748_alt_2796_nnz_count_2799, 0)
                        __frontier_2748_use_dense_2824 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        __frontier_2748_to_sparse_2830 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (__G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, __frontier_2748_to_sparse_2830, __frontier_2748_use_dense_2824, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, ) = kernel_cc6234475c1c416e80d725f70c03bfef(___frontier_2748_alt_2796_stored_2829, __frontier_2748_alt_2796, __G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, __frontier_2748_use_dense_2824, __frontier_2748_to_sparse_2830)
                        ___frontier_2748_alt_2796_stored_2829 = glam_release!(___frontier_2748_alt_2796_stored_2829, glam_args)
                        if __frontier_2748_to_sparse_2830[]
                            __frontier_2748_to_sparse_2830 = glam_release!(__frontier_2748_to_sparse_2830, glam_args)
                            _frontier_2748 = glam_release!(_frontier_2748, glam_args)
                            _frontier_2748 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(__frontier_2748_alt_2796, 0), ))
                            (__G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, __frontier_2748_use_dense_2824, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, ) = kernel_7cbf224e23264ea4b6767040a91b7746(__frontier_2748_alt_2796, __G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_use_dense_2824, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, _frontier_2748, finch_size(__frontier_2748_alt_2796, 0))
                        else
                            __frontier_2748_to_sparse_2830 = glam_release!(__frontier_2748_to_sparse_2830, glam_args)
                        end
                    else
                        _frontier_2748 = glam_release!(_frontier_2748, glam_args)
                        _frontier_2748 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(G, 1), ))
                        (__G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, __frontier_2748_use_dense_2824, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, ) = kernel_ae4a125a7334453ea52fb1e24900100d(frontier, G, unvisited, __G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, __frontier_2748_use_dense_2824, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_in_dense_2775, level, level_idx, _frontier_2748, finch_size(frontier, 0), finch_size(G, 1))
                    end
                    __frontier_2748_in_dense_2798 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, __frontier_2748_in_dense_2798, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, ) = kernel_5b08e45faf2b457bb4eb27fa88280a22(__frontier_2748_use_dense_2824, __G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, __frontier_2748_in_dense_2798)
                    __frontier_2748_use_dense_2824 = glam_release!(__frontier_2748_use_dense_2824, glam_args)
                else
                    _push_pull_condition_2763 = glam_release!(_push_pull_condition_2763, glam_args)
                    _unvisited_stored_2832 = glam_nnz(unvisited, _unvisited_nnz_count_2776, 0)
                    _frontier_stored_2833 = glam_dimension_size(frontier, 0)
                    __frontier_2748_est_2835 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __frontier_2748_use_dense_2831 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, __frontier_2748_use_dense_2831, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, ) = kernel_2859fc3e2ed943bca5dc6d3e42430f48(_G_T_2756, _unvisited_stored_2832, _frontier_stored_2833, __G_T_2756_stored_2834, frontier, __frontier_2748_alt_2796, __G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2848, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_in_dense_2775, G, level, level_idx, unvisited, __frontier_2748_est_2835, __frontier_2748_use_dense_2831)
                    __frontier_2748_est_2835 = glam_release!(__frontier_2748_est_2835, glam_args)
                    _frontier_stored_2833 = glam_release!(_frontier_stored_2833, glam_args)
                    _unvisited_stored_2832 = glam_release!(_unvisited_stored_2832, glam_args)
                    if __frontier_2748_use_dense_2831[]
                        ___frontier_2748_alt_2796_nnz_count_2799 = glam_release!(___frontier_2748_alt_2796_nnz_count_2799, glam_args)
                        __frontier_2748_alt_2796 = glam_release!(__frontier_2748_alt_2796, glam_args)
                        __frontier_2748_alt_2796 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_G_T_2756, 0), ))
                        ___frontier_2748_alt_2796_nnz_count_2799 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        _short_circuit_6286 = Finch.ShortCircuitScalar{false, Bool}()
                        (__G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, ___frontier_2748_alt_2796_nnz_count_2799, ) = kernel_7732bab492ec4dd0bcd8fdcc30091983(frontier, _G_T_2756, unvisited, __G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_in_dense_2775, G, level, level_idx, __frontier_2748_alt_2796, ___frontier_2748_alt_2796_nnz_count_2799, _short_circuit_6286, finch_size(frontier, 0), finch_size(_G_T_2756, 0))
                        __frontier_2748_use_dense_2831 = glam_release!(__frontier_2748_use_dense_2831, glam_args)
                        _short_circuit_6286 = glam_release!(_short_circuit_6286, glam_args)
                        ___frontier_2748_alt_2796_stored_2836 = glam_nnz(__frontier_2748_alt_2796, ___frontier_2748_alt_2796_nnz_count_2799, 0)
                        __frontier_2748_use_dense_2831 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        __frontier_2748_to_sparse_2837 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (__G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, __frontier_2748_to_sparse_2837, __frontier_2748_use_dense_2831, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, ) = kernel_cc6234475c1c416e80d725f70c03bfef(___frontier_2748_alt_2796_stored_2836, __frontier_2748_alt_2796, __G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, __frontier_2748_use_dense_2831, __frontier_2748_to_sparse_2837)
                        ___frontier_2748_alt_2796_stored_2836 = glam_release!(___frontier_2748_alt_2796_stored_2836, glam_args)
                        if __frontier_2748_to_sparse_2837[]
                            __frontier_2748_to_sparse_2837 = glam_release!(__frontier_2748_to_sparse_2837, glam_args)
                            _frontier_2748 = glam_release!(_frontier_2748, glam_args)
                            _frontier_2748 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(__frontier_2748_alt_2796, 0), ))
                            (__G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, __frontier_2748_use_dense_2831, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, ) = kernel_7cbf224e23264ea4b6767040a91b7746(__frontier_2748_alt_2796, __G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_use_dense_2831, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, _frontier_2748, finch_size(__frontier_2748_alt_2796, 0))
                        else
                            __frontier_2748_to_sparse_2837 = glam_release!(__frontier_2748_to_sparse_2837, glam_args)
                        end
                    else
                        _frontier_2748 = glam_release!(_frontier_2748, glam_args)
                        _frontier_2748 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_G_T_2756, 0), ))
                        _short_circuit_6346 = Finch.ShortCircuitScalar{false, Bool}()
                        (__G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, __frontier_2748_use_dense_2831, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, ) = kernel_cbda05d8e4c54ff885bda82ed041e963(frontier, _G_T_2756, unvisited, __G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, __frontier_2748_use_dense_2831, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_in_dense_2775, G, level, level_idx, _frontier_2748, _short_circuit_6346, finch_size(frontier, 0), finch_size(_G_T_2756, 0))
                        _short_circuit_6346 = glam_release!(_short_circuit_6346, glam_args)
                    end
                    __frontier_2748_in_dense_2798 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, __frontier_2748_in_dense_2798, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, ) = kernel_5b08e45faf2b457bb4eb27fa88280a22(__frontier_2748_use_dense_2831, __G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, __frontier_2748_in_dense_2798)
                    __frontier_2748_use_dense_2831 = glam_release!(__frontier_2748_use_dense_2831, glam_args)
                end
            else
                _unvisited_use_dense_2786 = glam_release!(_unvisited_use_dense_2786, glam_args)
                _unvisited_stored_2759 = glam_dimension_size(_unvisited_alt_2773, 0)
                _push_pull_cost_2761 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _push_pull_cost_2762 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _push_pull_condition_2763 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _push_pull_condition_2763, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, ) = kernel_ce1c75d1d31f4a3d9be867559d2f1af5(_frontier_stored_2757, G, _G_stored_2758, _unvisited_stored_2759, _G_T_2756, __G_T_2756_stored_2760, frontier, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_in_dense_2775, level, level_idx, unvisited, _push_pull_cost_2761, _push_pull_cost_2762, _push_pull_condition_2763)
                _frontier_stored_2757 = glam_release!(_frontier_stored_2757, glam_args)
                _push_pull_cost_2761 = glam_release!(_push_pull_cost_2761, glam_args)
                _push_pull_cost_2762 = glam_release!(_push_pull_cost_2762, glam_args)
                _unvisited_stored_2759 = glam_release!(_unvisited_stored_2759, glam_args)
                if _push_pull_condition_2763[]
                    _push_pull_condition_2763 = glam_release!(_push_pull_condition_2763, glam_args)
                    _frontier_stored_2839 = glam_dimension_size(frontier, 0)
                    __unvisited_alt_2773_stored_2841 = glam_dimension_size(_unvisited_alt_2773, 0)
                    __frontier_2748_est_2842 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __frontier_2748_use_dense_2838 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, __frontier_2748_use_dense_2838, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, ) = kernel_f1f2fd641ab547ca9d3221c62cf9d99a(_frontier_stored_2839, G, _G_stored_2840, __unvisited_alt_2773_stored_2841, __frontier_2748_alt_2796, __G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_in_dense_2775, frontier, level, level_idx, unvisited, __frontier_2748_est_2842, __frontier_2748_use_dense_2838)
                    __frontier_2748_est_2842 = glam_release!(__frontier_2748_est_2842, glam_args)
                    __unvisited_alt_2773_stored_2841 = glam_release!(__unvisited_alt_2773_stored_2841, glam_args)
                    _frontier_stored_2839 = glam_release!(_frontier_stored_2839, glam_args)
                    if __frontier_2748_use_dense_2838[]
                        ___frontier_2748_alt_2796_nnz_count_2799 = glam_release!(___frontier_2748_alt_2796_nnz_count_2799, glam_args)
                        __frontier_2748_alt_2796 = glam_release!(__frontier_2748_alt_2796, glam_args)
                        __frontier_2748_alt_2796 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(G, 1), ))
                        ___frontier_2748_alt_2796_nnz_count_2799 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        (__G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, ___frontier_2748_alt_2796_nnz_count_2799, ) = kernel_3e4cd471acf14f27975891978590c493(frontier, G, _unvisited_alt_2773, __G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_in_dense_2775, level, level_idx, unvisited, __frontier_2748_alt_2796, ___frontier_2748_alt_2796_nnz_count_2799, finch_size(frontier, 0), finch_size(G, 1))
                        __frontier_2748_use_dense_2838 = glam_release!(__frontier_2748_use_dense_2838, glam_args)
                        ___frontier_2748_alt_2796_stored_2843 = glam_nnz(__frontier_2748_alt_2796, ___frontier_2748_alt_2796_nnz_count_2799, 0)
                        __frontier_2748_use_dense_2838 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        __frontier_2748_to_sparse_2844 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (__G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, __frontier_2748_to_sparse_2844, __frontier_2748_use_dense_2838, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, ) = kernel_cc6234475c1c416e80d725f70c03bfef(___frontier_2748_alt_2796_stored_2843, __frontier_2748_alt_2796, __G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, __frontier_2748_use_dense_2838, __frontier_2748_to_sparse_2844)
                        ___frontier_2748_alt_2796_stored_2843 = glam_release!(___frontier_2748_alt_2796_stored_2843, glam_args)
                        if __frontier_2748_to_sparse_2844[]
                            __frontier_2748_to_sparse_2844 = glam_release!(__frontier_2748_to_sparse_2844, glam_args)
                            _frontier_2748 = glam_release!(_frontier_2748, glam_args)
                            _frontier_2748 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(__frontier_2748_alt_2796, 0), ))
                            (__G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, __frontier_2748_use_dense_2838, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, ) = kernel_7cbf224e23264ea4b6767040a91b7746(__frontier_2748_alt_2796, __G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_use_dense_2838, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, _frontier_2748, finch_size(__frontier_2748_alt_2796, 0))
                        else
                            __frontier_2748_to_sparse_2844 = glam_release!(__frontier_2748_to_sparse_2844, glam_args)
                        end
                    else
                        _frontier_2748 = glam_release!(_frontier_2748, glam_args)
                        _frontier_2748 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(G, 1), ))
                        (__G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, __frontier_2748_use_dense_2838, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, ) = kernel_88c5b60ea65b47d08b3e7529c689708b(frontier, G, _unvisited_alt_2773, __G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, __frontier_2748_use_dense_2838, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_alt_2764, _unvisited_in_dense_2775, level, level_idx, unvisited, _frontier_2748, finch_size(frontier, 0), finch_size(G, 1))
                    end
                    __frontier_2748_in_dense_2798 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, __frontier_2748_in_dense_2798, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, ) = kernel_5b08e45faf2b457bb4eb27fa88280a22(__frontier_2748_use_dense_2838, __G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, __frontier_2748_in_dense_2798)
                    __frontier_2748_use_dense_2838 = glam_release!(__frontier_2748_use_dense_2838, glam_args)
                else
                    _push_pull_condition_2763 = glam_release!(_push_pull_condition_2763, glam_args)
                    __unvisited_alt_2773_stored_2846 = glam_dimension_size(_unvisited_alt_2773, 0)
                    _frontier_stored_2847 = glam_dimension_size(frontier, 0)
                    __frontier_2748_est_2849 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __frontier_2748_use_dense_2845 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, __frontier_2748_use_dense_2845, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, ) = kernel_f3c01097323e478c8d2d58960e3b1be7(_G_T_2756, __unvisited_alt_2773_stored_2846, _frontier_stored_2847, __G_T_2756_stored_2848, frontier, __frontier_2748_alt_2796, __G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_in_dense_2775, G, level, level_idx, unvisited, __frontier_2748_est_2849, __frontier_2748_use_dense_2845)
                    __frontier_2748_est_2849 = glam_release!(__frontier_2748_est_2849, glam_args)
                    __unvisited_alt_2773_stored_2846 = glam_release!(__unvisited_alt_2773_stored_2846, glam_args)
                    _frontier_stored_2847 = glam_release!(_frontier_stored_2847, glam_args)
                    if __frontier_2748_use_dense_2845[]
                        ___frontier_2748_alt_2796_nnz_count_2799 = glam_release!(___frontier_2748_alt_2796_nnz_count_2799, glam_args)
                        __frontier_2748_alt_2796 = glam_release!(__frontier_2748_alt_2796, glam_args)
                        __frontier_2748_alt_2796 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_G_T_2756, 0), ))
                        ___frontier_2748_alt_2796_nnz_count_2799 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        _short_circuit_7050 = Finch.ShortCircuitScalar{false, Bool}()
                        (__G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, ___frontier_2748_alt_2796_nnz_count_2799, ) = kernel_ddaf6d13aff6407096c531296df6588b(frontier, _G_T_2756, _unvisited_alt_2773, __G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_in_dense_2775, G, level, level_idx, unvisited, __frontier_2748_alt_2796, ___frontier_2748_alt_2796_nnz_count_2799, _short_circuit_7050, finch_size(frontier, 0), finch_size(_G_T_2756, 0))
                        __frontier_2748_use_dense_2845 = glam_release!(__frontier_2748_use_dense_2845, glam_args)
                        _short_circuit_7050 = glam_release!(_short_circuit_7050, glam_args)
                        ___frontier_2748_alt_2796_stored_2850 = glam_nnz(__frontier_2748_alt_2796, ___frontier_2748_alt_2796_nnz_count_2799, 0)
                        __frontier_2748_use_dense_2845 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        __frontier_2748_to_sparse_2851 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (__G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, __frontier_2748_to_sparse_2851, __frontier_2748_use_dense_2845, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, ) = kernel_cc6234475c1c416e80d725f70c03bfef(___frontier_2748_alt_2796_stored_2850, __frontier_2748_alt_2796, __G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, __frontier_2748_use_dense_2845, __frontier_2748_to_sparse_2851)
                        ___frontier_2748_alt_2796_stored_2850 = glam_release!(___frontier_2748_alt_2796_stored_2850, glam_args)
                        if __frontier_2748_to_sparse_2851[]
                            __frontier_2748_to_sparse_2851 = glam_release!(__frontier_2748_to_sparse_2851, glam_args)
                            _frontier_2748 = glam_release!(_frontier_2748, glam_args)
                            _frontier_2748 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(__frontier_2748_alt_2796, 0), ))
                            (__G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, __frontier_2748_use_dense_2845, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, ) = kernel_7cbf224e23264ea4b6767040a91b7746(__frontier_2748_alt_2796, __G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_use_dense_2845, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, _frontier_2748, finch_size(__frontier_2748_alt_2796, 0))
                        else
                            __frontier_2748_to_sparse_2851 = glam_release!(__frontier_2748_to_sparse_2851, glam_args)
                        end
                    else
                        _frontier_2748 = glam_release!(_frontier_2748, glam_args)
                        _frontier_2748 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_G_T_2756, 0), ))
                        _short_circuit_7110 = Finch.ShortCircuitScalar{false, Bool}()
                        (__G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, __frontier_2748_use_dense_2845, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, ) = kernel_ad0951b41b6a4b028533aa8b94bfe71e(frontier, _G_T_2756, _unvisited_alt_2773, __G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, __frontier_2748_use_dense_2845, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_alt_2764, _unvisited_in_dense_2775, G, level, level_idx, unvisited, _frontier_2748, _short_circuit_7110, finch_size(frontier, 0), finch_size(_G_T_2756, 0))
                        _short_circuit_7110 = glam_release!(_short_circuit_7110, glam_args)
                    end
                    __frontier_2748_in_dense_2798 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, __frontier_2748_in_dense_2798, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, ) = kernel_5b08e45faf2b457bb4eb27fa88280a22(__frontier_2748_use_dense_2845, __G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, __frontier_2748_in_dense_2798)
                    __frontier_2748_use_dense_2845 = glam_release!(__frontier_2748_use_dense_2845, glam_args)
                end
            end
        end
        if __frontier_2748_in_dense_2798[]
            __frontier_2748_stored_2769 = glam_nnz(__frontier_2748_alt_2796, ___frontier_2748_alt_2796_nnz_count_2799, 0)
            _frontier_est_2770 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            _frontier_use_dense_2768 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (__G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, __frontier_2748_in_dense_2798, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _frontier_use_dense_2768, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, ) = kernel_b7406cc4e0824331a08b8c7dd5fc30cc(__frontier_2748_stored_2769, _frontier_alt_2764, __G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, __frontier_2748_in_dense_2798, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, _frontier_est_2770, _frontier_use_dense_2768)
            __frontier_2748_stored_2769 = glam_release!(__frontier_2748_stored_2769, glam_args)
            _frontier_est_2770 = glam_release!(_frontier_est_2770, glam_args)
            if _frontier_use_dense_2768[]
                __frontier_alt_2764_nnz_count_2767 = glam_release!(__frontier_alt_2764_nnz_count_2767, glam_args)
                _frontier_alt_2764 = glam_release!(_frontier_alt_2764, glam_args)
                _frontier_alt_2764 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(__frontier_2748_alt_2796, 0), ))
                __frontier_alt_2764_nnz_count_2767 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                (__G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, __frontier_2748_in_dense_2798, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, __frontier_alt_2764_nnz_count_2767, ) = kernel_4147c949d274457ab0b5572f4d1d326b(__frontier_2748_alt_2796, __G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_in_dense_2798, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, _frontier_alt_2764, __frontier_alt_2764_nnz_count_2767, finch_size(__frontier_2748_alt_2796, 0))
                _frontier_use_dense_2768 = glam_release!(_frontier_use_dense_2768, glam_args)
                __frontier_alt_2764_stored_2771 = glam_nnz(_frontier_alt_2764, __frontier_alt_2764_nnz_count_2767, 0)
                _frontier_use_dense_2768 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                _frontier_to_sparse_2772 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, __frontier_2748_in_dense_2798, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _frontier_to_sparse_2772, _frontier_use_dense_2768, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, ) = kernel_d671495a99b44310a1d7322aae9a58d6(__frontier_alt_2764_stored_2771, _frontier_alt_2764, __G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, __frontier_2748_in_dense_2798, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, _frontier_use_dense_2768, _frontier_to_sparse_2772)
                __frontier_alt_2764_stored_2771 = glam_release!(__frontier_alt_2764_stored_2771, glam_args)
                if _frontier_to_sparse_2772[]
                    _frontier_to_sparse_2772 = glam_release!(_frontier_to_sparse_2772, glam_args)
                    frontier = glam_release!(frontier, glam_args)
                    frontier = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(__frontier_2748_alt_2796, 0), ))
                    (__G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, __frontier_2748_in_dense_2798, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _frontier_use_dense_2768, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, ) = kernel_2cd6458b45694e708cc6e88479f58071(__frontier_2748_alt_2796, __G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_in_dense_2798, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _frontier_use_dense_2768, _unvisited_alt_2773, _unvisited_in_dense_2775, G, level, level_idx, unvisited, frontier, finch_size(__frontier_2748_alt_2796, 0))
                else
                    _frontier_to_sparse_2772 = glam_release!(_frontier_to_sparse_2772, glam_args)
                end
            else
                frontier = glam_release!(frontier, glam_args)
                frontier = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(__frontier_2748_alt_2796, 0), ))
                (__G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, __frontier_2748_in_dense_2798, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _frontier_use_dense_2768, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, ) = kernel_2cd6458b45694e708cc6e88479f58071(__frontier_2748_alt_2796, __G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_in_dense_2798, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _frontier_use_dense_2768, _unvisited_alt_2773, _unvisited_in_dense_2775, G, level, level_idx, unvisited, frontier, finch_size(__frontier_2748_alt_2796, 0))
            end
        else
            __frontier_2748_stored_2769 = glam_dimension_size(_frontier_2748, 0)
            _frontier_est_2770 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            _frontier_use_dense_2768 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (__G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, __frontier_2748_in_dense_2798, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _frontier_use_dense_2768, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, ) = kernel_b7406cc4e0824331a08b8c7dd5fc30cc(__frontier_2748_stored_2769, _frontier_alt_2764, __G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, __frontier_2748_in_dense_2798, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, _frontier_est_2770, _frontier_use_dense_2768)
            __frontier_2748_stored_2769 = glam_release!(__frontier_2748_stored_2769, glam_args)
            _frontier_est_2770 = glam_release!(_frontier_est_2770, glam_args)
            if _frontier_use_dense_2768[]
                __frontier_alt_2764_nnz_count_2767 = glam_release!(__frontier_alt_2764_nnz_count_2767, glam_args)
                _frontier_alt_2764 = glam_release!(_frontier_alt_2764, glam_args)
                _frontier_alt_2764 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_frontier_2748, 0), ))
                __frontier_alt_2764_nnz_count_2767 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                (__G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, __frontier_2748_in_dense_2798, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, __frontier_alt_2764_nnz_count_2767, ) = kernel_b30c8560c5b94748a8723b99cf84d46e(_frontier_2748, __G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, __frontier_2748_in_dense_2798, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, _frontier_alt_2764, __frontier_alt_2764_nnz_count_2767, finch_size(_frontier_2748, 0))
                _frontier_use_dense_2768 = glam_release!(_frontier_use_dense_2768, glam_args)
                __frontier_alt_2764_stored_2771 = glam_nnz(_frontier_alt_2764, __frontier_alt_2764_nnz_count_2767, 0)
                _frontier_use_dense_2768 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                _frontier_to_sparse_2772 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, __frontier_2748_in_dense_2798, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _frontier_to_sparse_2772, _frontier_use_dense_2768, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, ) = kernel_d671495a99b44310a1d7322aae9a58d6(__frontier_alt_2764_stored_2771, _frontier_alt_2764, __G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, __frontier_2748_in_dense_2798, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, _frontier_use_dense_2768, _frontier_to_sparse_2772)
                __frontier_alt_2764_stored_2771 = glam_release!(__frontier_alt_2764_stored_2771, glam_args)
                if _frontier_to_sparse_2772[]
                    _frontier_to_sparse_2772 = glam_release!(_frontier_to_sparse_2772, glam_args)
                    frontier = glam_release!(frontier, glam_args)
                    frontier = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_frontier_alt_2764, 0), ))
                    (__G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, __frontier_2748_in_dense_2798, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _frontier_use_dense_2768, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, ) = kernel_16d0eddbe0a44985a7819e69f0a233ff(_frontier_alt_2764, __G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, __frontier_2748_in_dense_2798, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_use_dense_2768, _unvisited_alt_2773, _unvisited_in_dense_2775, G, level, level_idx, unvisited, frontier, finch_size(_frontier_alt_2764, 0))
                else
                    _frontier_to_sparse_2772 = glam_release!(_frontier_to_sparse_2772, glam_args)
                end
            else
                frontier = glam_release!(frontier, glam_args)
                frontier = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_frontier_2748, 0), ))
                (__G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, __frontier_2748_in_dense_2798, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _frontier_use_dense_2768, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, ) = kernel_15e06cb4159b4333bbd85abe437c15be(_frontier_2748, __G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, __frontier_2748_in_dense_2798, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_alt_2764, _frontier_use_dense_2768, _unvisited_alt_2773, _unvisited_in_dense_2775, G, level, level_idx, unvisited, frontier, finch_size(_frontier_2748, 0))
            end
        end
        _frontier_in_dense_2766 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        (__G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, __frontier_2748_in_dense_2798, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _frontier_in_dense_2766, _frontier_use_dense_2768, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, ) = kernel_ae63c0ab63aa484dad02fa2349a0946d(_frontier_use_dense_2768, level_idx, __G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, __frontier_2748_in_dense_2798, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, unvisited, _frontier_in_dense_2766)
        if _frontier_use_dense_2768[]
            _frontier_use_dense_2768 = glam_release!(_frontier_use_dense_2768, glam_args)
            __frontier_alt_2764_stored_2853 = glam_nnz(_frontier_alt_2764, __frontier_alt_2764_nnz_count_2767, 0)
            nonempty = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (__G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, __frontier_2748_in_dense_2798, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _frontier_in_dense_2766, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, nonempty, unvisited, ) = kernel_85dcc8cf19c645a98c88a66238dcb1a5(__frontier_alt_2764_stored_2853, __G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, __frontier_2748_in_dense_2798, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _frontier_in_dense_2766, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, nonempty)
            __frontier_alt_2764_stored_2853 = glam_release!(__frontier_alt_2764_stored_2853, glam_args)
        else
            _frontier_use_dense_2768 = glam_release!(_frontier_use_dense_2768, glam_args)
            _frontier_stored_2854 = glam_dimension_size(frontier, 0)
            nonempty = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (__G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, __frontier_2748_in_dense_2798, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _frontier_in_dense_2766, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, nonempty, unvisited, ) = kernel_85dcc8cf19c645a98c88a66238dcb1a5(_frontier_stored_2854, __G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, __frontier_2748_in_dense_2798, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _frontier_in_dense_2766, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, nonempty)
            _frontier_stored_2854 = glam_release!(_frontier_stored_2854, glam_args)
        end
    end
    nonempty = glam_release!(nonempty, glam_args)
    ___frontier_2748_alt_2796_nnz_count_2799 = glam_release!(___frontier_2748_alt_2796_nnz_count_2799, glam_args)
    __G_T_2756_stored_2760 = glam_release!(__G_T_2756_stored_2760, glam_args)
    __G_T_2756_stored_2808 = glam_release!(__G_T_2756_stored_2808, glam_args)
    __G_T_2756_stored_2820 = glam_release!(__G_T_2756_stored_2820, glam_args)
    __G_T_2756_stored_2834 = glam_release!(__G_T_2756_stored_2834, glam_args)
    __G_T_2756_stored_2848 = glam_release!(__G_T_2756_stored_2848, glam_args)
    __frontier_2748_alt_2796 = glam_release!(__frontier_2748_alt_2796, glam_args)
    __frontier_alt_2764_nnz_count_2767 = glam_release!(__frontier_alt_2764_nnz_count_2767, glam_args)
    _G_T_2756 = glam_release!(_G_T_2756, glam_args)
    _G_stored_2758 = glam_release!(_G_stored_2758, glam_args)
    _G_stored_2801 = glam_release!(_G_stored_2801, glam_args)
    _G_stored_2813 = glam_release!(_G_stored_2813, glam_args)
    _G_stored_2826 = glam_release!(_G_stored_2826, glam_args)
    _G_stored_2840 = glam_release!(_G_stored_2840, glam_args)
    _frontier_2748 = glam_release!(_frontier_2748, glam_args)
    _frontier_alt_2764 = glam_release!(_frontier_alt_2764, glam_args)
    _unvisited_alt_2773 = glam_release!(_unvisited_alt_2773, glam_args)
    _unvisited_nnz_count_2776 = glam_release!(_unvisited_nnz_count_2776, glam_args)
    frontier = glam_release!(frontier, glam_args)
    level_idx = glam_release!(level_idx, glam_args)
    unvisited = glam_release!(unvisited, glam_args)
    if _frontier_in_dense_2766[]
        _frontier_in_dense_2766 = glam_release!(_frontier_in_dense_2766, glam_args)
    else
        _frontier_in_dense_2766 = glam_release!(_frontier_in_dense_2766, glam_args)
    end
    _unvisited_in_alt_2795 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    (__frontier_2748_in_dense_2798, _unvisited_in_alt_2795, level, ) = kernel_3e6acfd525254eb2bf12a95694d8c3f4(_unvisited_in_dense_2775, __frontier_2748_in_dense_2798, level, _unvisited_in_alt_2795)
    _unvisited_in_dense_2775 = glam_release!(_unvisited_in_dense_2775, glam_args)
    if _unvisited_in_alt_2795[]
        _unvisited_in_alt_2795 = glam_release!(_unvisited_in_alt_2795, glam_args)
    else
        _unvisited_in_alt_2795 = glam_release!(_unvisited_in_alt_2795, glam_args)
    end
    if __frontier_2748_in_dense_2798[]
        __frontier_2748_in_dense_2798 = glam_release!(__frontier_2748_in_dense_2798, glam_args)
    else
        __frontier_2748_in_dense_2798 = glam_release!(__frontier_2748_in_dense_2798, glam_args)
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
