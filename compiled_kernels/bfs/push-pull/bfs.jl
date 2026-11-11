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
    Finch.@finch_kernel function kernel_5108cf1cef7140a29b51953270832530_scalars(v0,v1,v2)
        v2[] := finch_size(v0,0)
        return v2,v0,v1
    end
end)

function kernel_5108cf1cef7140a29b51953270832530(v0, v1, v2)
    glam_s_v1 = Finch.Scalar{0, Int64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_results = kernel_5108cf1cef7140a29b51953270832530_scalars(v0, glam_s_v1, glam_s_v2)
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
    Finch.@finch_kernel function kernel_d107431b60e74c5180cdf6c1e85f78a5_scalars(v0,v1,v2,v3)
        v3[] := finch_size(v0,0)
        return v3,v0,v1,v2
    end
end)

function kernel_d107431b60e74c5180cdf6c1e85f78a5(v0, v1, v2, v3)
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0, Int64}(glam_scalar_value(v3))
    glam_results = kernel_d107431b60e74c5180cdf6c1e85f78a5_scalars(v0, v1, glam_s_v2, glam_s_v3)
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
    Finch.@finch_kernel function kernel_bf4ae6a2408d4ebba9d293075a01ef2e_scalars(v0,v1,v2,v3,v4)
        v4[] := finch_size(v0,0)
        return v4,v0,v1,v2,v3
    end
end)

function kernel_bf4ae6a2408d4ebba9d293075a01ef2e(v0, v1, v2, v3, v4)
    glam_s_v3 = Finch.Scalar{0, Int64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0, Int64}(glam_scalar_value(v4))
    glam_results = kernel_bf4ae6a2408d4ebba9d293075a01ef2e_scalars(v0, v1, v2, glam_s_v3, glam_s_v4)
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
    Finch.@finch_kernel function kernel_67a67be8c89748988fa7f0dba3c7e4da_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v10)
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

function kernel_67a67be8c89748988fa7f0dba3c7e4da(v0, v1, v2, v3, v4, v5, v6, v7, v8, v10)
    glam_s_v1 = Finch.Scalar{0, Int64}(glam_scalar_value(v1))
    glam_s_v5 = Finch.Scalar{0, Int64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0, Int64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_results = kernel_67a67be8c89748988fa7f0dba3c7e4da_scalars(v0, glam_s_v1, v2, v3, v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, v10)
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
    Finch.@finch_kernel function kernel_a2b78fe0ebdf46fcb3dd5aaf1f9297ae_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v10[] := finch_size(v0,0)
        return v1,v2,v3,v4,v10,v5,v0,v6,v7,v8,v9
    end
end)

function kernel_a2b78fe0ebdf46fcb3dd5aaf1f9297ae(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10)
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v7 = Finch.Scalar{0, Int64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{false, Bool}(glam_scalar_value(v8))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_results = kernel_a2b78fe0ebdf46fcb3dd5aaf1f9297ae_scalars(v0, glam_s_v1, v2, glam_s_v3, v4, v5, v6, glam_s_v7, glam_s_v8, v9, glam_s_v10)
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
    Finch.@finch_kernel function kernel_d1cd40d5ac744029b09e338f08d60d96_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v11[] := false
        v12[] := finch_size(v0,0)
        return v1,v2,v3,v4,v5,v11,v12,v6,v7,v8,v9,v10,v0
    end
end)

function kernel_d1cd40d5ac744029b09e338f08d60d96(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12)
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{false, Bool}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_results = kernel_d1cd40d5ac744029b09e338f08d60d96_scalars(v0, glam_s_v1, v2, glam_s_v3, v4, v5, v6, v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12)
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
    Finch.@finch_kernel function kernel_18abd8f9a9fc4977bdae4825674e16d9_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v13[] := true
        v14[] := finch_size(v0,0)
        return v1,v2,v3,v0,v4,v5,v14,v6,v13,v7,v8,v9,v10,v11,v12
    end
end)

function kernel_18abd8f9a9fc4977bdae4825674e16d9(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14)
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_s_v13 = Finch.Scalar{false, Bool}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0, Int64}(glam_scalar_value(v14))
    glam_results = kernel_18abd8f9a9fc4977bdae4825674e16d9_scalars(v0, glam_s_v1, v2, glam_s_v3, v4, glam_s_v5, v6, v7, v8, v9, glam_s_v10, glam_s_v11, v12, glam_s_v13, glam_s_v14)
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
    Finch.@finch_kernel function kernel_4e4f739c1b0d44899fd6693ba191b08f_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v15[] := false
        return v0,v1,v15,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14
    end
end)

function kernel_4e4f739c1b0d44899fd6693ba191b08f(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v8 = Finch.Scalar{false, Bool}(glam_scalar_value(v8))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{false, Bool}(glam_scalar_value(v13))
    glam_s_v15 = Finch.Scalar{false, Bool}(glam_scalar_value(v15))
    glam_results = kernel_4e4f739c1b0d44899fd6693ba191b08f_scalars(glam_s_v0, v1, v2, glam_s_v3, v4, v5, glam_s_v6, v7, glam_s_v8, v9, v10, v11, glam_s_v12, glam_s_v13, v14, glam_s_v15)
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
    Finch.@finch_kernel function kernel_b5e4c9fac6d94be38b0d2faf06b339bf_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        v21[] := min(min(v0[],max(finch_size(v1,0),1)),finch_size(v2,0))
        v22[] := (v21[] > (0.04 * finch_size(v2,0)))
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v1,v16,v22,v17,v18,v19,v20,v2
    end
end)

function kernel_b5e4c9fac6d94be38b0d2faf06b339bf(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22)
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
    glam_results = kernel_b5e4c9fac6d94be38b0d2faf06b339bf_scalars(glam_s_v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, v16, v17, v18, v19, glam_s_v20, glam_s_v21, glam_s_v22)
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
    Finch.@finch_kernel function kernel_260640e2327841c78e811665729b70b2_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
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

function kernel_260640e2327841c78e811665729b70b2(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22)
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
    glam_results = kernel_260640e2327841c78e811665729b70b2_scalars(v0, v1, glam_s_v2, v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, v9, v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, v16, v17, v18, v19, glam_s_v20, glam_s_v21, v22)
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
    Finch.@finch_kernel function kernel_5b997abad1504a0d88ff867845b8a24c_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        v21[] := (v0[] > (0.04 * finch_size(v1,0)))
        v22 .= false
        v22[] <<Finch.initwrite(false)>>= !(v21[])
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v22,v21,v17,v18,v19,v20,v1
    end
end)

function kernel_5b997abad1504a0d88ff867845b8a24c(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22)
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
    glam_results = kernel_5b997abad1504a0d88ff867845b8a24c_scalars(glam_s_v0, v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, v15, v16, v17, v18, v19, glam_s_v20, glam_s_v21, glam_s_v22)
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
    Finch.@finch_kernel function kernel_9fe415143044490e8fbd36374ed81de8_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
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

function kernel_9fe415143044490e8fbd36374ed81de8(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21)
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
    glam_results = kernel_9fe415143044490e8fbd36374ed81de8_scalars(v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, glam_s_v15, v16, v17, v18, glam_s_v19, v20, v21)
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
    Finch.@finch_kernel function kernel_e33032b3faa34645aef3ad84fbcfa320_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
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

function kernel_e33032b3faa34645aef3ad84fbcfa320(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21)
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
    glam_results = kernel_e33032b3faa34645aef3ad84fbcfa320_scalars(v0, v1, glam_s_v2, v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, v9, v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, v16, glam_s_v17, v18, v19, v20, v21)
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
# reuses kernel_b5e4c9fac6d94be38b0d2faf06b339bf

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
    Finch.@finch_kernel function kernel_3a81ae607e994a92a687af1163b9d06f_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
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

function kernel_3a81ae607e994a92a687af1163b9d06f(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21)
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
    glam_results = kernel_3a81ae607e994a92a687af1163b9d06f_scalars(v0, v1, glam_s_v2, v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, v9, v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, v16, v17, v18, v19, glam_s_v20, v21)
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
# reuses kernel_5b997abad1504a0d88ff867845b8a24c

# block kernel 16
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2756_stored#2760 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2820 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2848 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2748_alt#2796 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2756 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2758 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2801 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2840 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2748 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2764 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_use_dense#2777 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_alt#2773 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2756_stored#2760, ##G_T#2756_stored#2808, ##G_T#2756_stored#2820, ##G_T#2756_stored#2834, ##G_T#2756_stored#2848, ##frontier#2748_alt#2796, #G_T#2756, #G_stored#2758, #G_stored#2801, #G_stored#2813, #G_stored#2826, #G_stored#2840, #frontier#2748, #frontier_alt#2764, #unvisited_alt#2773, #unvisited_use_dense#2777, G, frontier, level, level_idx, unvisited
# reuses kernel_9fe415143044490e8fbd36374ed81de8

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
    Finch.@finch_kernel function kernel_b1d3147559454c0ba772be7c3422f206_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        for v32 = 1:v21
            let v33 = v1[v32]
                v0[v32] |= (v33 * v2[])
                v3[v32] &= !(v33)
            end
        end
        return v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v1,v3,v17,v18,v19,v0,v2,v20
    end
end)

function kernel_b1d3147559454c0ba772be7c3422f206(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21)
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
    glam_results = kernel_b1d3147559454c0ba772be7c3422f206_scalars(v0, v1, glam_s_v2, v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, v9, v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, v16, glam_s_v17, v18, v19, v20, v21)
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
    Finch.@finch_kernel function kernel_1dc3bceb9f504288aa79c050e7a77b20_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        v21 .= false
        v21[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v21,v0,v16,v17,v18,v19,v20
    end
end)

function kernel_1dc3bceb9f504288aa79c050e7a77b20(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21)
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
    glam_results = kernel_1dc3bceb9f504288aa79c050e7a77b20_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, v15, v16, v17, v18, glam_s_v19, v20, glam_s_v21)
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
    Finch.@finch_kernel function kernel_d9434dc68b1c4441b37a30f391b1c790_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25)
        v23[] := (max(min(v0[],finch_size(v1,0)),1) * max(min(v2[],v3[]),1))
        v24[] := (max(min(finch_size(v4,0),v3[]),1) * max(min(min(v0[],v5[]),(finch_size(v6,0) / max(max(v0[],v5[]),1))),1))
        v25[] := (v23[] <= v24[])
        return v5,v7,v8,v9,v10,v11,v4,v2,v12,v13,v14,v15,v16,v6,v25,v17,v18,v1,v19,v20,v21,v22
    end
end)

function kernel_d9434dc68b1c4441b37a30f391b1c790(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25)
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
    glam_results = kernel_d9434dc68b1c4441b37a30f391b1c790_scalars(glam_s_v0, v1, glam_s_v2, glam_s_v3, v4, glam_s_v5, v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10, v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, v16, v17, glam_s_v18, v19, v20, glam_s_v21, v22, glam_s_v23, glam_s_v24, glam_s_v25)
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
    Finch.@finch_kernel function kernel_cd5fecd10ce44b6c97b561af4a3ecccf_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
        v22[] := min((max(min(finch_size(v0,0),finch_size(v1,0)),1) * max(min(v2[],v3[]),1)),finch_size(v4,0))
        v23[] := (v22[] > (0.04 * finch_size(v4,0)))
        return v5,v6,v7,v8,v9,v4,v23,v10,v11,v2,v12,v13,v14,v15,v0,v16,v17,v1,v18,v19,v20,v21
    end
end)

function kernel_cd5fecd10ce44b6c97b561af4a3ecccf(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23)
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
    glam_results = kernel_cd5fecd10ce44b6c97b561af4a3ecccf_scalars(v0, v1, glam_s_v2, glam_s_v3, v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, v16, glam_s_v17, v18, v19, glam_s_v20, v21, glam_s_v22, glam_s_v23)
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
    Finch.@finch_kernel function kernel_771b7a6112a745f4ae75e2253c60201f_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v24)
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

function kernel_771b7a6112a745f4ae75e2253c60201f(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v24)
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
    glam_results = kernel_771b7a6112a745f4ae75e2253c60201f_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, v15, glam_s_v16, v17, v18, glam_s_v19, v20, glam_s_v21, v22, v24)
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
    Finch.@finch_kernel function kernel_8b7fe16de7e14352875d5deb888dc237_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
        v22[] := (v0[] > (0.04 * finch_size(v1,0)))
        v23 .= false
        v23[] <<Finch.initwrite(false)>>= !(v22[])
        return v2,v3,v4,v5,v6,v1,v23,v22,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21
    end
end)

function kernel_8b7fe16de7e14352875d5deb888dc237(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23)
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
    glam_results = kernel_8b7fe16de7e14352875d5deb888dc237_scalars(glam_s_v0, v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, v15, glam_s_v16, v17, v18, v19, glam_s_v20, v21, glam_s_v22, glam_s_v23)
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
    Finch.@finch_kernel function kernel_767693b3f7864606a9f938af18f51cb8_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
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

function kernel_767693b3f7864606a9f938af18f51cb8(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22)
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
    glam_results = kernel_767693b3f7864606a9f938af18f51cb8_scalars(v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, glam_s_v15, v16, v17, v18, glam_s_v19, v20, v21, v22)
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
    Finch.@finch_kernel function kernel_ce25f38d158843d9ad650453921ff438_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v24)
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

function kernel_ce25f38d158843d9ad650453921ff438(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v24)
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
    glam_results = kernel_ce25f38d158843d9ad650453921ff438_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, v16, glam_s_v17, v18, v19, glam_s_v20, v21, v22, v24)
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
    Finch.@finch_kernel function kernel_5f955a4f9f2f42dd9761279216934150_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        v22 .= false
        v22[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v5,v6,v22,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21
    end
end)

function kernel_5f955a4f9f2f42dd9761279216934150(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22)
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
    glam_results = kernel_5f955a4f9f2f42dd9761279216934150_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, v15, glam_s_v16, v17, v18, v19, glam_s_v20, v21, glam_s_v22)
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
    Finch.@finch_kernel function kernel_70d43a9f05f74504a739ed2c22a812ab_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
        v22[] := min((max(min(finch_size(v0,0),v1[]),1) * max(min(min(finch_size(v2,0),v3[]),(finch_size(v2,0) / max(max(finch_size(v2,0),v3[]),1))),1)),finch_size(v4,0))
        v23[] := (v22[] > (0.04 * finch_size(v4,0)))
        return v5,v3,v6,v7,v8,v4,v23,v0,v9,v10,v11,v12,v13,v14,v2,v15,v16,v17,v18,v19,v20,v21
    end
end)

function kernel_70d43a9f05f74504a739ed2c22a812ab(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23)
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
    glam_results = kernel_70d43a9f05f74504a739ed2c22a812ab_scalars(v0, glam_s_v1, v2, glam_s_v3, v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, v15, glam_s_v16, v17, v18, v19, glam_s_v20, v21, glam_s_v22, glam_s_v23)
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
    Finch.@finch_kernel function kernel_cc29e7775758431bb3238f54dd7c8294_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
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

function kernel_cc29e7775758431bb3238f54dd7c8294(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24)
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
    glam_results = kernel_cc29e7775758431bb3238f54dd7c8294_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, glam_s_v15, v16, v17, v18, glam_s_v19, v20, glam_s_v21, v22, v23, v24)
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
# reuses kernel_8b7fe16de7e14352875d5deb888dc237

# block kernel 29
# arguments: ##frontier#2748_alt#2796 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2756_stored#2760 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2820 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2848 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2748_use_dense#2806 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2756 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2758 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2801 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2840 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#2764 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2773 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2775 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier#2748 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2756_stored#2760, ##G_T#2756_stored#2808, ##G_T#2756_stored#2820, ##G_T#2756_stored#2834, ##G_T#2756_stored#2848, ##frontier#2748_alt#2796, ##frontier#2748_use_dense#2806, #G_T#2756, #G_stored#2758, #G_stored#2801, #G_stored#2813, #G_stored#2826, #G_stored#2840, #frontier#2748, #frontier_alt#2764, #unvisited_alt#2773, #unvisited_in_dense#2775, G, frontier, level, level_idx, unvisited
# reuses kernel_767693b3f7864606a9f938af18f51cb8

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
    Finch.@finch_kernel function kernel_e1ed6319718e476faaa0e04cdeb0971d_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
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

function kernel_e1ed6319718e476faaa0e04cdeb0971d(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24)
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
    glam_results = kernel_e1ed6319718e476faaa0e04cdeb0971d_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, glam_s_v16, v17, v18, v19, glam_s_v20, v21, v22, v23, v24)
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
# reuses kernel_5f955a4f9f2f42dd9761279216934150

# block kernel 32
# arguments: #frontier_stored#2757 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2758 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#2759 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#2756 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_T#2756_stored#2760 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#2764 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2756_stored#2808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2820 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2848 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2748_alt#2796 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_stored#2801 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2840 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2748 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2773 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2775 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #push_pull_cost#2761 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#2762 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#2763 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2756_stored#2760, ##G_T#2756_stored#2808, ##G_T#2756_stored#2820, ##G_T#2756_stored#2834, ##G_T#2756_stored#2848, ##frontier#2748_alt#2796, #G_T#2756, #G_stored#2758, #G_stored#2801, #G_stored#2813, #G_stored#2826, #G_stored#2840, #frontier#2748, #frontier_alt#2764, #push_pull_condition#2763, #unvisited_alt#2773, #unvisited_in_dense#2775, G, frontier, level, level_idx, unvisited
# reuses kernel_d9434dc68b1c4441b37a30f391b1c790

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
    Finch.@finch_kernel function kernel_f16e41b57b8a4efb90416a92f241faaa_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
        v22[] := min((max(min(finch_size(v0,0),finch_size(v1,0)),1) * max(min(v2[],v3[]),1)),finch_size(v4,0))
        v23[] := (v22[] > (0.04 * finch_size(v4,0)))
        return v5,v6,v7,v8,v9,v4,v23,v10,v11,v12,v2,v13,v14,v15,v0,v16,v17,v1,v18,v19,v20,v21
    end
end)

function kernel_f16e41b57b8a4efb90416a92f241faaa(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23)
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
    glam_results = kernel_f16e41b57b8a4efb90416a92f241faaa_scalars(v0, v1, glam_s_v2, glam_s_v3, v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, v16, glam_s_v17, v18, v19, glam_s_v20, v21, glam_s_v22, glam_s_v23)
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
    Finch.@finch_kernel function kernel_753dc5ad35bf40069bd47c51aeab0fae_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v24)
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

function kernel_753dc5ad35bf40069bd47c51aeab0fae(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v24)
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
    glam_results = kernel_753dc5ad35bf40069bd47c51aeab0fae_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, glam_s_v15, v16, v17, glam_s_v18, v19, v20, glam_s_v21, v22, v24)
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
# reuses kernel_8b7fe16de7e14352875d5deb888dc237

# block kernel 36
# arguments: ##frontier#2748_alt#2796 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2756_stored#2760 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2820 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2848 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2748_use_dense#2812 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2756 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2758 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2801 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2840 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#2764 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2773 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2775 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier#2748 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2756_stored#2760, ##G_T#2756_stored#2808, ##G_T#2756_stored#2820, ##G_T#2756_stored#2834, ##G_T#2756_stored#2848, ##frontier#2748_alt#2796, ##frontier#2748_use_dense#2812, #G_T#2756, #G_stored#2758, #G_stored#2801, #G_stored#2813, #G_stored#2826, #G_stored#2840, #frontier#2748, #frontier_alt#2764, #unvisited_alt#2773, #unvisited_in_dense#2775, G, frontier, level, level_idx, unvisited
# reuses kernel_767693b3f7864606a9f938af18f51cb8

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
    Finch.@finch_kernel function kernel_5e47e44c26194cf69b4cef753ece97a2_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v24)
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

function kernel_5e47e44c26194cf69b4cef753ece97a2(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v24)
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
    glam_results = kernel_5e47e44c26194cf69b4cef753ece97a2_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, glam_s_v16, v17, v18, glam_s_v19, v20, v21, v22, v24)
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
# reuses kernel_5f955a4f9f2f42dd9761279216934150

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
    Finch.@finch_kernel function kernel_da782cdaf255429a8eba771fd3439ef0_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
        v22[] := min((max(min(finch_size(v0,0),v1[]),1) * max(min(min(finch_size(v2,0),v3[]),(finch_size(v2,0) / max(max(finch_size(v2,0),v3[]),1))),1)),finch_size(v4,0))
        v23[] := (v22[] > (0.04 * finch_size(v4,0)))
        return v5,v6,v3,v7,v8,v4,v23,v0,v9,v10,v11,v12,v13,v14,v2,v15,v16,v17,v18,v19,v20,v21
    end
end)

function kernel_da782cdaf255429a8eba771fd3439ef0(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23)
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
    glam_results = kernel_da782cdaf255429a8eba771fd3439ef0_scalars(v0, glam_s_v1, v2, glam_s_v3, v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, v15, glam_s_v16, v17, v18, v19, glam_s_v20, v21, glam_s_v22, glam_s_v23)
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
    Finch.@finch_kernel function kernel_8778ec3a09f64143bc31c394969b06cb_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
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

function kernel_8778ec3a09f64143bc31c394969b06cb(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24)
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
    glam_results = kernel_8778ec3a09f64143bc31c394969b06cb_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, glam_s_v14, v15, v16, v17, glam_s_v18, v19, v20, glam_s_v21, v22, v23, v24)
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
# reuses kernel_8b7fe16de7e14352875d5deb888dc237

# block kernel 42
# arguments: ##frontier#2748_alt#2796 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2756_stored#2760 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2820 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2848 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2748_use_dense#2818 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2756 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2758 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2801 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2840 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#2764 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2773 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2775 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier#2748 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2756_stored#2760, ##G_T#2756_stored#2808, ##G_T#2756_stored#2820, ##G_T#2756_stored#2834, ##G_T#2756_stored#2848, ##frontier#2748_alt#2796, ##frontier#2748_use_dense#2818, #G_T#2756, #G_stored#2758, #G_stored#2801, #G_stored#2813, #G_stored#2826, #G_stored#2840, #frontier#2748, #frontier_alt#2764, #unvisited_alt#2773, #unvisited_in_dense#2775, G, frontier, level, level_idx, unvisited
# reuses kernel_767693b3f7864606a9f938af18f51cb8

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
    Finch.@finch_kernel function kernel_65465defc3d042c18db1b4f9404a325f_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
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

function kernel_65465defc3d042c18db1b4f9404a325f(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24)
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
    glam_results = kernel_65465defc3d042c18db1b4f9404a325f_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, v16, v17, v18, glam_s_v19, v20, v21, v22, v23, v24)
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
# reuses kernel_5f955a4f9f2f42dd9761279216934150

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
    Finch.@finch_kernel function kernel_86106af76fcb407c91f5f8eb291fa93a_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
        v22[] := min(min(v0[],max((finch_size(v1,0) - v2[]),1)),finch_size(v3,0))
        v23[] := (v22[] > (0.04 * finch_size(v3,0)))
        return v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v23,v19,v1,v20,v21,v3
    end
end)

function kernel_86106af76fcb407c91f5f8eb291fa93a(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23)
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
    glam_results = kernel_86106af76fcb407c91f5f8eb291fa93a_scalars(glam_s_v0, v1, glam_s_v2, v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, v9, v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, v16, v17, v18, v19, v20, glam_s_v21, glam_s_v22, glam_s_v23)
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
    Finch.@finch_kernel function kernel_ea8734c1bc4d4687bed3ebfeb625fdd6_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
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

function kernel_ea8734c1bc4d4687bed3ebfeb625fdd6(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22)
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
    glam_results = kernel_ea8734c1bc4d4687bed3ebfeb625fdd6_scalars(v0, v1, glam_s_v2, v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, v9, v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, v16, v17, v18, v19, glam_s_v20, glam_s_v21, v22)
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
# reuses kernel_5b997abad1504a0d88ff867845b8a24c

# block kernel 48
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2756_stored#2760 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2820 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2848 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2748_alt#2796 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2756 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2758 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2801 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2840 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2748 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2764 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_use_dense#2786 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_alt#2773 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2756_stored#2760, ##G_T#2756_stored#2808, ##G_T#2756_stored#2820, ##G_T#2756_stored#2834, ##G_T#2756_stored#2848, ##frontier#2748_alt#2796, #G_T#2756, #G_stored#2758, #G_stored#2801, #G_stored#2813, #G_stored#2826, #G_stored#2840, #frontier#2748, #frontier_alt#2764, #unvisited_alt#2773, #unvisited_use_dense#2786, G, frontier, level, level_idx, unvisited
# reuses kernel_9fe415143044490e8fbd36374ed81de8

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
    Finch.@finch_kernel function kernel_6ca86c004f6741a69e28ceb0bff3a0a6_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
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

function kernel_6ca86c004f6741a69e28ceb0bff3a0a6(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21)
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
    glam_results = kernel_6ca86c004f6741a69e28ceb0bff3a0a6_scalars(v0, v1, glam_s_v2, v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, v9, v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, v16, v17, glam_s_v18, v19, v20, v21)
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
# reuses kernel_86106af76fcb407c91f5f8eb291fa93a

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
    Finch.@finch_kernel function kernel_b77aac6d33094801bdda78f1cc3b132e_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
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

function kernel_b77aac6d33094801bdda78f1cc3b132e(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21)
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
    glam_results = kernel_b77aac6d33094801bdda78f1cc3b132e_scalars(v0, v1, glam_s_v2, v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, v9, v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, v16, v17, v18, v19, glam_s_v20, v21)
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
# reuses kernel_5b997abad1504a0d88ff867845b8a24c

# block kernel 53
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2756_stored#2760 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2820 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2848 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2748_alt#2796 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2756 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2758 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2801 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2840 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2748 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2764 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_use_dense#2786 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_alt#2773 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2756_stored#2760, ##G_T#2756_stored#2808, ##G_T#2756_stored#2820, ##G_T#2756_stored#2834, ##G_T#2756_stored#2848, ##frontier#2748_alt#2796, #G_T#2756, #G_stored#2758, #G_stored#2801, #G_stored#2813, #G_stored#2826, #G_stored#2840, #frontier#2748, #frontier_alt#2764, #unvisited_alt#2773, #unvisited_use_dense#2786, G, frontier, level, level_idx, unvisited
# reuses kernel_9fe415143044490e8fbd36374ed81de8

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
    Finch.@finch_kernel function kernel_3fef0ad36c124d849c4ed87de1923097_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        for v32 = 1:v21
            let v33 = v1[v32]
                v0[v32] |= (v33 * v2[])
                v3[v32] &= !(v33)
            end
        end
        return v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v3,v18,v19,v1,v0,v2,v20
    end
end)

function kernel_3fef0ad36c124d849c4ed87de1923097(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21)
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
    glam_results = kernel_3fef0ad36c124d849c4ed87de1923097_scalars(v0, v1, glam_s_v2, v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, v9, v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, v16, v17, glam_s_v18, v19, v20, v21)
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
# reuses kernel_1dc3bceb9f504288aa79c050e7a77b20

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
    Finch.@finch_kernel function kernel_4a535d5eb0f04a13abfa32d7eb90c84e_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25)
        v23[] := (max(min(v0[],finch_size(v1,0)),1) * max(min(v2[],v3[]),1))
        v24[] := (max(min(finch_size(v4,0),v3[]),1) * max(min(min(v0[],v5[]),(finch_size(v6,0) / max(max(v0[],v5[]),1))),1))
        v25[] := (v23[] <= v24[])
        return v5,v7,v8,v9,v10,v11,v4,v2,v12,v13,v14,v15,v16,v17,v25,v18,v19,v1,v6,v20,v21,v22
    end
end)

function kernel_4a535d5eb0f04a13abfa32d7eb90c84e(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25)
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
    glam_results = kernel_4a535d5eb0f04a13abfa32d7eb90c84e_scalars(glam_s_v0, v1, glam_s_v2, glam_s_v3, v4, glam_s_v5, v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10, v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, v16, v17, v18, glam_s_v19, v20, glam_s_v21, v22, glam_s_v23, glam_s_v24, glam_s_v25)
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
    Finch.@finch_kernel function kernel_45726cd1a14547f28e669628dee3d99d_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
        v23[] := min((max(min(v0[],finch_size(v1,0)),1) * max(min(v2[],v3[]),1)),finch_size(v4,0))
        v24[] := (v23[] > (0.04 * finch_size(v4,0)))
        return v5,v6,v7,v8,v9,v4,v24,v10,v11,v12,v13,v2,v14,v15,v16,v17,v18,v1,v19,v20,v21,v22
    end
end)

function kernel_45726cd1a14547f28e669628dee3d99d(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24)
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
    glam_results = kernel_45726cd1a14547f28e669628dee3d99d_scalars(glam_s_v0, v1, glam_s_v2, glam_s_v3, v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, v16, v17, glam_s_v18, v19, v20, glam_s_v21, v22, glam_s_v23, glam_s_v24)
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
    Finch.@finch_kernel function kernel_7222cc9a522f4286bef362187ff9169f_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v24)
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

function kernel_7222cc9a522f4286bef362187ff9169f(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v24)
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
    glam_results = kernel_7222cc9a522f4286bef362187ff9169f_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, v15, v16, glam_s_v17, v18, glam_s_v19, v20, glam_s_v21, v22, v24)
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
# reuses kernel_8b7fe16de7e14352875d5deb888dc237

# block kernel 60
# arguments: ##frontier#2748_alt#2796 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2756_stored#2760 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2820 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2848 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2748_use_dense#2824 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2756 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2758 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2801 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2840 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#2764 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2773 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2775 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier#2748 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2756_stored#2760, ##G_T#2756_stored#2808, ##G_T#2756_stored#2820, ##G_T#2756_stored#2834, ##G_T#2756_stored#2848, ##frontier#2748_alt#2796, ##frontier#2748_use_dense#2824, #G_T#2756, #G_stored#2758, #G_stored#2801, #G_stored#2813, #G_stored#2826, #G_stored#2840, #frontier#2748, #frontier_alt#2764, #unvisited_alt#2773, #unvisited_in_dense#2775, G, frontier, level, level_idx, unvisited
# reuses kernel_767693b3f7864606a9f938af18f51cb8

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
    Finch.@finch_kernel function kernel_e4703a72932f4363bf694a2fc5b8827a_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v24)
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

function kernel_e4703a72932f4363bf694a2fc5b8827a(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v24)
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
    glam_results = kernel_e4703a72932f4363bf694a2fc5b8827a_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, v16, v17, glam_s_v18, v19, glam_s_v20, v21, v22, v24)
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
# reuses kernel_5f955a4f9f2f42dd9761279216934150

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
    Finch.@finch_kernel function kernel_f4a94cde6bce40418f1b73ca2d18e61b_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
        v23[] := min((max(min(finch_size(v0,0),v1[]),1) * max(min(min(v2[],v3[]),(finch_size(v4,0) / max(max(v2[],v3[]),1))),1)),finch_size(v5,0))
        v24[] := (v23[] > (0.04 * finch_size(v5,0)))
        return v6,v7,v8,v3,v9,v5,v24,v0,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v4,v20,v21,v22
    end
end)

function kernel_f4a94cde6bce40418f1b73ca2d18e61b(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24)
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
    glam_results = kernel_f4a94cde6bce40418f1b73ca2d18e61b_scalars(v0, glam_s_v1, glam_s_v2, glam_s_v3, v4, v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, v16, v17, glam_s_v18, v19, v20, glam_s_v21, v22, glam_s_v23, glam_s_v24)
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
    Finch.@finch_kernel function kernel_f6d4c796919648adbdcd8d864562b81f_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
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

function kernel_f6d4c796919648adbdcd8d864562b81f(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24)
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
    glam_results = kernel_f6d4c796919648adbdcd8d864562b81f_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, v15, glam_s_v16, v17, v18, glam_s_v19, v20, glam_s_v21, v22, v23, v24)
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
# reuses kernel_8b7fe16de7e14352875d5deb888dc237

# block kernel 66
# arguments: ##frontier#2748_alt#2796 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2756_stored#2760 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2820 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2848 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2748_use_dense#2831 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2756 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2758 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2801 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2840 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#2764 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2773 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2775 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier#2748 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2756_stored#2760, ##G_T#2756_stored#2808, ##G_T#2756_stored#2820, ##G_T#2756_stored#2834, ##G_T#2756_stored#2848, ##frontier#2748_alt#2796, ##frontier#2748_use_dense#2831, #G_T#2756, #G_stored#2758, #G_stored#2801, #G_stored#2813, #G_stored#2826, #G_stored#2840, #frontier#2748, #frontier_alt#2764, #unvisited_alt#2773, #unvisited_in_dense#2775, G, frontier, level, level_idx, unvisited
# reuses kernel_767693b3f7864606a9f938af18f51cb8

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
    Finch.@finch_kernel function kernel_4b2661ffe9e44245a18194554ccb502f_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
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

function kernel_4b2661ffe9e44245a18194554ccb502f(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24)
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
    glam_results = kernel_4b2661ffe9e44245a18194554ccb502f_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, v16, glam_s_v17, v18, v19, glam_s_v20, v21, v22, v23, v24)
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
# reuses kernel_5f955a4f9f2f42dd9761279216934150

# block kernel 69
# arguments: #frontier_stored#2757 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2758 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#2759 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#2756 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_T#2756_stored#2760 :: FiberTensorFType(ElementLevelFType(fv=0.0)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#2756_stored#2808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2820 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2848 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2748_alt#2796 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_stored#2801 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2840 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2748 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2764 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2773 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2775 :: FiberTensorFType(ElementLevelFType(fv=False)), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #push_pull_cost#2761 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#2762 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#2763 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2756_stored#2760, ##G_T#2756_stored#2808, ##G_T#2756_stored#2820, ##G_T#2756_stored#2834, ##G_T#2756_stored#2848, ##frontier#2748_alt#2796, #G_T#2756, #G_stored#2758, #G_stored#2801, #G_stored#2813, #G_stored#2826, #G_stored#2840, #frontier#2748, #frontier_alt#2764, #push_pull_condition#2763, #unvisited_alt#2773, #unvisited_in_dense#2775, G, frontier, level, level_idx, unvisited
# reuses kernel_4a535d5eb0f04a13abfa32d7eb90c84e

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
    Finch.@finch_kernel function kernel_8f3d1132e557425ab21846081e858392_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
        v23[] := min((max(min(v0[],finch_size(v1,0)),1) * max(min(v2[],v3[]),1)),finch_size(v4,0))
        v24[] := (v23[] > (0.04 * finch_size(v4,0)))
        return v5,v6,v7,v8,v9,v4,v24,v10,v11,v12,v13,v14,v2,v15,v16,v17,v18,v1,v19,v20,v21,v22
    end
end)

function kernel_8f3d1132e557425ab21846081e858392(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24)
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
    glam_results = kernel_8f3d1132e557425ab21846081e858392_scalars(glam_s_v0, v1, glam_s_v2, glam_s_v3, v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, v16, v17, glam_s_v18, v19, v20, glam_s_v21, v22, glam_s_v23, glam_s_v24)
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
    Finch.@finch_kernel function kernel_f9ce66b1e0ba462280e719f6b0fcaf6f_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v24)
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

function kernel_f9ce66b1e0ba462280e719f6b0fcaf6f(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v24)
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
    glam_results = kernel_f9ce66b1e0ba462280e719f6b0fcaf6f_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, v15, glam_s_v16, v17, glam_s_v18, v19, v20, glam_s_v21, v22, v24)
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
# reuses kernel_8b7fe16de7e14352875d5deb888dc237

# block kernel 73
# arguments: ##frontier#2748_alt#2796 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2756_stored#2760 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2820 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2848 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2748_use_dense#2838 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2756 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2758 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2801 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2840 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#2764 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2773 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2775 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier#2748 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2756_stored#2760, ##G_T#2756_stored#2808, ##G_T#2756_stored#2820, ##G_T#2756_stored#2834, ##G_T#2756_stored#2848, ##frontier#2748_alt#2796, ##frontier#2748_use_dense#2838, #G_T#2756, #G_stored#2758, #G_stored#2801, #G_stored#2813, #G_stored#2826, #G_stored#2840, #frontier#2748, #frontier_alt#2764, #unvisited_alt#2773, #unvisited_in_dense#2775, G, frontier, level, level_idx, unvisited
# reuses kernel_767693b3f7864606a9f938af18f51cb8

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
    Finch.@finch_kernel function kernel_578d6c8b18fb4316b8829f43c71bb9be_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v24)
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

function kernel_578d6c8b18fb4316b8829f43c71bb9be(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v24)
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
    glam_results = kernel_578d6c8b18fb4316b8829f43c71bb9be_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, v16, glam_s_v17, v18, glam_s_v19, v20, v21, v22, v24)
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
# reuses kernel_5f955a4f9f2f42dd9761279216934150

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
    Finch.@finch_kernel function kernel_c2390b8ebf1040468299c6ebb51f5467_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
        v23[] := min((max(min(finch_size(v0,0),v1[]),1) * max(min(min(v2[],v3[]),(finch_size(v4,0) / max(max(v2[],v3[]),1))),1)),finch_size(v5,0))
        v24[] := (v23[] > (0.04 * finch_size(v5,0)))
        return v6,v7,v8,v9,v3,v5,v24,v0,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v4,v20,v21,v22
    end
end)

function kernel_c2390b8ebf1040468299c6ebb51f5467(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24)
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
    glam_results = kernel_c2390b8ebf1040468299c6ebb51f5467_scalars(v0, glam_s_v1, glam_s_v2, glam_s_v3, v4, v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, v16, v17, glam_s_v18, v19, v20, glam_s_v21, v22, glam_s_v23, glam_s_v24)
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
    Finch.@finch_kernel function kernel_a53294d8793440df85fb7299e1174bff_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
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

function kernel_a53294d8793440df85fb7299e1174bff(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24)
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
    glam_results = kernel_a53294d8793440df85fb7299e1174bff_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, glam_s_v15, v16, v17, glam_s_v18, v19, v20, glam_s_v21, v22, v23, v24)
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
# reuses kernel_8b7fe16de7e14352875d5deb888dc237

# block kernel 79
# arguments: ##frontier#2748_alt#2796 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2756_stored#2760 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2820 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2848 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2748_use_dense#2845 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2756 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2758 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2801 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2840 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#2764 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2773 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2775 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier#2748 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2756_stored#2760, ##G_T#2756_stored#2808, ##G_T#2756_stored#2820, ##G_T#2756_stored#2834, ##G_T#2756_stored#2848, ##frontier#2748_alt#2796, ##frontier#2748_use_dense#2845, #G_T#2756, #G_stored#2758, #G_stored#2801, #G_stored#2813, #G_stored#2826, #G_stored#2840, #frontier#2748, #frontier_alt#2764, #unvisited_alt#2773, #unvisited_in_dense#2775, G, frontier, level, level_idx, unvisited
# reuses kernel_767693b3f7864606a9f938af18f51cb8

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
    Finch.@finch_kernel function kernel_4e494642df79485fb5853298440bbf3d_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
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

function kernel_4e494642df79485fb5853298440bbf3d(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24)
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
    glam_results = kernel_4e494642df79485fb5853298440bbf3d_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, glam_s_v16, v17, v18, glam_s_v19, v20, v21, v22, v23, v24)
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
# reuses kernel_5f955a4f9f2f42dd9761279216934150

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
    Finch.@finch_kernel function kernel_4586cb99cbb144ea97f8c8f5847b5fa0_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
        v23[] := min(max(v0[],1),finch_size(v1,0))
        v24[] := (v23[] > (0.04 * finch_size(v1,0)))
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v1,v24,v16,v17,v18,v19,v20,v21,v22
    end
end)

function kernel_4586cb99cbb144ea97f8c8f5847b5fa0(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24)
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
    glam_results = kernel_4586cb99cbb144ea97f8c8f5847b5fa0_scalars(glam_s_v0, v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, glam_s_v8, v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, v16, glam_s_v17, v18, v19, v20, glam_s_v21, v22, glam_s_v23, glam_s_v24)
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
    Finch.@finch_kernel function kernel_f0278084f3944a82b1dd42b20cde540e_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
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

function kernel_f0278084f3944a82b1dd42b20cde540e(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23)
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
    glam_results = kernel_f0278084f3944a82b1dd42b20cde540e_scalars(v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, glam_s_v15, v16, v17, v18, glam_s_v19, v20, v21, glam_s_v22, v23)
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
    Finch.@finch_kernel function kernel_9cb0257c83424a30a3c3c2d07cd6d775_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
        v23[] := (v0[] > (0.04 * finch_size(v1,0)))
        v24 .= false
        v24[] <<Finch.initwrite(false)>>= !(v23[])
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v1,v24,v23,v16,v17,v18,v19,v20,v21,v22
    end
end)

function kernel_9cb0257c83424a30a3c3c2d07cd6d775(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24)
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
    glam_results = kernel_9cb0257c83424a30a3c3c2d07cd6d775_scalars(glam_s_v0, v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, glam_s_v8, v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, v16, glam_s_v17, v18, v19, v20, glam_s_v21, v22, glam_s_v23, glam_s_v24)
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
    Finch.@finch_kernel function kernel_e9fd7aafe1f14067887f1e5019721171_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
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

function kernel_e9fd7aafe1f14067887f1e5019721171(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23)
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
    glam_results = kernel_e9fd7aafe1f14067887f1e5019721171_scalars(v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, glam_s_v15, v16, glam_s_v17, v18, v19, glam_s_v20, v21, v22, v23)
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
# reuses kernel_e9fd7aafe1f14067887f1e5019721171

# block kernel 87
# arguments: ##frontier#2748_stored#2769 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#2764 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2756_stored#2760 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2820 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2756_stored#2848 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#2748_alt#2796 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier#2748_in_dense#2798 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#2756 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2758 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2801 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2840 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#2748 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_alt#2773 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #unvisited_in_dense#2775 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_est#2770 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_use_dense#2768 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2756_stored#2760, ##G_T#2756_stored#2808, ##G_T#2756_stored#2820, ##G_T#2756_stored#2834, ##G_T#2756_stored#2848, ##frontier#2748_alt#2796, ##frontier#2748_in_dense#2798, #G_T#2756, #G_stored#2758, #G_stored#2801, #G_stored#2813, #G_stored#2826, #G_stored#2840, #frontier#2748, #frontier_alt#2764, #frontier_use_dense#2768, #unvisited_alt#2773, #unvisited_in_dense#2775, G, frontier, level, level_idx, unvisited
# reuses kernel_4586cb99cbb144ea97f8c8f5847b5fa0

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
    Finch.@finch_kernel function kernel_78b6aed8463848cb810dd15649bab6d3_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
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

function kernel_78b6aed8463848cb810dd15649bab6d3(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23)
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
    glam_results = kernel_78b6aed8463848cb810dd15649bab6d3_scalars(v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, glam_s_v15, v16, v17, v18, glam_s_v19, v20, v21, glam_s_v22, v23)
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
# reuses kernel_9cb0257c83424a30a3c3c2d07cd6d775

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
    Finch.@finch_kernel function kernel_8d8eb18148bd46ddb55c52986446d516_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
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

function kernel_8d8eb18148bd46ddb55c52986446d516(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23)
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
    glam_results = kernel_8d8eb18148bd46ddb55c52986446d516_scalars(v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, glam_s_v15, v16, glam_s_v17, v18, v19, glam_s_v20, v21, v22, v23)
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
    Finch.@finch_kernel function kernel_f338118aa5734e2f924fbbf1e51e6bc6_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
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

function kernel_f338118aa5734e2f924fbbf1e51e6bc6(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23)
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
    glam_results = kernel_f338118aa5734e2f924fbbf1e51e6bc6_scalars(v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, glam_s_v15, v16, glam_s_v17, v18, v19, glam_s_v20, v21, v22, v23)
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
    Finch.@finch_kernel function kernel_5ff305a7ed814e3f98fab9e7e12554b4_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
        v23 .= false
        v23[] <<Finch.initwrite(false)>>= v0[]
        v1[] += 1
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v23,v0,v17,v18,v19,v20,v21,v1,v22
    end
end)

function kernel_5ff305a7ed814e3f98fab9e7e12554b4(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23)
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
    glam_results = kernel_5ff305a7ed814e3f98fab9e7e12554b4_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, glam_s_v8, v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, v16, v17, glam_s_v18, v19, v20, v21, v22, glam_s_v23)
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
    Finch.@finch_kernel function kernel_99f94657755740219869e2346209d70a_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
        v24 .= false
        v24[] <<Finch.initwrite(false)>>= (v0[] > 0.0)
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v24,v23
    end
end)

function kernel_99f94657755740219869e2346209d70a(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24)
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
    glam_results = kernel_99f94657755740219869e2346209d70a_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, v15, glam_s_v16, v17, glam_s_v18, v19, v20, v21, glam_s_v22, v23, glam_s_v24)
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
# reuses kernel_99f94657755740219869e2346209d70a

# block kernel 95
# arguments: #unvisited_in_dense#2775 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#2748_in_dense#2798 :: FiberTensorFType(ElementLevelFType(fv=False)), level :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #unvisited_in_alt#2795 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#2748_in_dense#2798, #unvisited_in_alt#2795, level
eval(let
        v0 = Finch.Scalar{false, Bool}(false)
        v1 = Finch.Scalar{false, Bool}(false)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v3 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_99b62300c70d4c0890cce7dc6c2f61a3_scalars(v0,v1,v2,v3)
        v3 .= false
        v3[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v3,v2
    end
end)

function kernel_99b62300c70d4c0890cce7dc6c2f61a3(v0, v1, v2, v3)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{false, Bool}(glam_scalar_value(v1))
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_results = kernel_99b62300c70d4c0890cce7dc6c2f61a3_scalars(glam_s_v0, glam_s_v1, v2, glam_s_v3)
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
    (_init_arg_2749, G, source, ) = kernel_5108cf1cef7140a29b51953270832530(G, source, _init_arg_2749)
    frontier = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_2749[]))), Int(_init_arg_2749[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_2749[])), Finch.PlusOneVector(Int64[])))
    _init_arg_2749 = glam_release!(_init_arg_2749, glam_args)
    _init_arg_2750 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_2750, G, frontier, source, ) = kernel_d107431b60e74c5180cdf6c1e85f78a5(G, frontier, source, _init_arg_2750)
    level = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, fill(Int64(0), Int(_init_arg_2750[]))), Int(_init_arg_2750[])))
    _init_arg_2750 = glam_release!(_init_arg_2750, glam_args)
    _init_arg_2751 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_2751, G, frontier, level, source, ) = kernel_bf4ae6a2408d4ebba9d293075a01ef2e(G, frontier, level, source, _init_arg_2751)
    unvisited = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_2751[]))), Int(_init_arg_2751[])))
    _init_arg_2751 = glam_release!(_init_arg_2751, glam_args)
    _unvisited_nnz_count_2776 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
    _unvisited_nnz_count_2776 = glam_release!(_unvisited_nnz_count_2776, glam_args)
    level_idx = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    nonempty = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    _init_arg_2752 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _unvisited_nnz_count_2776 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_2752, G, frontier, level, level_idx, nonempty, unvisited, _unvisited_nnz_count_2776, ) = kernel_67a67be8c89748988fa7f0dba3c7e4da(frontier, source, unvisited, G, level, level_idx, nonempty, _init_arg_2752, _unvisited_nnz_count_2776, finch_size(unvisited, 0))
    _frontier_2748 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_2752[]))), Int(_init_arg_2752[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_2752[])), Finch.PlusOneVector(Int64[])))
    _init_arg_2752 = glam_release!(_init_arg_2752, glam_args)
    _G_T_2756 = glam_transpose(G, (1, 0,))
    _G_stored_2758 = glam_dimension_size(G, 1)
    __G_T_2756_stored_2760 = glam_dimension_size(_G_T_2756, 1)
    _init_arg_2765 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (__G_T_2756_stored_2760, _G_T_2756, _G_stored_2758, _frontier_2748, _init_arg_2765, G, frontier, level, level_idx, nonempty, unvisited, ) = kernel_a2b78fe0ebdf46fcb3dd5aaf1f9297ae(frontier, __G_T_2756_stored_2760, _G_T_2756, _G_stored_2758, _frontier_2748, G, level, level_idx, nonempty, unvisited, _init_arg_2765)
    _frontier_alt_2764 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_2765[]))), Int(_init_arg_2765[])))
    _init_arg_2765 = glam_release!(_init_arg_2765, glam_args)
    __frontier_alt_2764_nnz_count_2767 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
    _frontier_in_dense_2766 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    _init_arg_2774 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (__G_T_2756_stored_2760, _G_T_2756, _G_stored_2758, _frontier_2748, _frontier_alt_2764, _frontier_in_dense_2766, _init_arg_2774, G, frontier, level, level_idx, nonempty, unvisited, ) = kernel_d1cd40d5ac744029b09e338f08d60d96(unvisited, __G_T_2756_stored_2760, _G_T_2756, _G_stored_2758, _frontier_2748, _frontier_alt_2764, G, frontier, level, level_idx, nonempty, _frontier_in_dense_2766, _init_arg_2774)
    _unvisited_alt_2773 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_2774[]))), Int(_init_arg_2774[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_2774[])), Finch.PlusOneVector(Int64[])))
    _init_arg_2774 = glam_release!(_init_arg_2774, glam_args)
    _unvisited_in_dense_2775 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    _init_arg_2797 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (__G_T_2756_stored_2760, _G_T_2756, _G_stored_2758, _frontier_2748, _frontier_alt_2764, _frontier_in_dense_2766, _init_arg_2797, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, nonempty, unvisited, ) = kernel_18abd8f9a9fc4977bdae4825674e16d9(_frontier_2748, __G_T_2756_stored_2760, _G_T_2756, _G_stored_2758, _frontier_alt_2764, _frontier_in_dense_2766, _unvisited_alt_2773, G, frontier, level, level_idx, nonempty, unvisited, _unvisited_in_dense_2775, _init_arg_2797)
    __frontier_2748_alt_2796 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_2797[]))), Int(_init_arg_2797[])))
    _init_arg_2797 = glam_release!(_init_arg_2797, glam_args)
    ___frontier_2748_alt_2796_nnz_count_2799 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
    __frontier_2748_in_dense_2798 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    (__G_T_2756_stored_2760, __frontier_2748_alt_2796, __frontier_2748_in_dense_2798, _G_T_2756, _G_stored_2758, _frontier_2748, _frontier_alt_2764, _frontier_in_dense_2766, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, nonempty, unvisited, ) = kernel_4e4f739c1b0d44899fd6693ba191b08f(__G_T_2756_stored_2760, __frontier_2748_alt_2796, _G_T_2756, _G_stored_2758, _frontier_2748, _frontier_alt_2764, _frontier_in_dense_2766, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, nonempty, unvisited, __frontier_2748_in_dense_2798)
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
                (__G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_use_dense_2777, G, frontier, level, level_idx, unvisited, ) = kernel_b5e4c9fac6d94be38b0d2faf06b339bf(_unvisited_stored_2778, _frontier_alt_2764, unvisited, __G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _unvisited_alt_2773, G, frontier, level, level_idx, _unvisited_est_2779, _unvisited_use_dense_2777)
                _unvisited_est_2779 = glam_release!(_unvisited_est_2779, glam_args)
                _unvisited_stored_2778 = glam_release!(_unvisited_stored_2778, glam_args)
                if _unvisited_use_dense_2777[]
                    _unvisited_nnz_delta_3172 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    (__G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, G, frontier, level, level_idx, unvisited, _unvisited_nnz_count_2776, ) = kernel_260640e2327841c78e811665729b70b2(level, _frontier_alt_2764, level_idx, unvisited, __G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _unvisited_alt_2773, G, frontier, _unvisited_nnz_count_2776, _unvisited_nnz_delta_3172, finch_size(level, 0))
                    _unvisited_nnz_delta_3172 = glam_release!(_unvisited_nnz_delta_3172, glam_args)
                    _unvisited_use_dense_2777 = glam_release!(_unvisited_use_dense_2777, glam_args)
                    _unvisited_stored_2780 = glam_nnz(unvisited, _unvisited_nnz_count_2776, 0)
                    _unvisited_use_dense_2777 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    _unvisited_to_sparse_2781 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_to_sparse_2781, _unvisited_use_dense_2777, G, frontier, level, level_idx, unvisited, ) = kernel_5b997abad1504a0d88ff867845b8a24c(_unvisited_stored_2780, unvisited, __G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, G, frontier, level, level_idx, _unvisited_use_dense_2777, _unvisited_to_sparse_2781)
                    _unvisited_stored_2780 = glam_release!(_unvisited_stored_2780, glam_args)
                    if _unvisited_to_sparse_2781[]
                        _unvisited_to_sparse_2781 = glam_release!(_unvisited_to_sparse_2781, glam_args)
                        _unvisited_alt_2773 = glam_release!(_unvisited_alt_2773, glam_args)
                        _unvisited_alt_2773 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(unvisited, 0), ))
                        (__G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_use_dense_2777, G, frontier, level, level_idx, unvisited, ) = kernel_9fe415143044490e8fbd36374ed81de8(unvisited, __G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_use_dense_2777, G, frontier, level, level_idx, _unvisited_alt_2773, finch_size(unvisited, 0))
                    else
                        _unvisited_to_sparse_2781 = glam_release!(_unvisited_to_sparse_2781, glam_args)
                    end
                else
                    _unvisited_alt_2773 = glam_release!(_unvisited_alt_2773, glam_args)
                    _unvisited_alt_2773 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(level, 0), ))
                    (__G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_use_dense_2777, G, frontier, level, level_idx, unvisited, ) = kernel_e33032b3faa34645aef3ad84fbcfa320(level, _frontier_alt_2764, level_idx, unvisited, __G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _unvisited_use_dense_2777, G, frontier, _unvisited_alt_2773, finch_size(level, 0))
                end
            else
                _unvisited_in_dense_2775 = glam_release!(_unvisited_in_dense_2775, glam_args)
                __unvisited_alt_2773_stored_2782 = glam_dimension_size(_unvisited_alt_2773, 0)
                _unvisited_est_2783 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _unvisited_use_dense_2777 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_use_dense_2777, G, frontier, level, level_idx, unvisited, ) = kernel_b5e4c9fac6d94be38b0d2faf06b339bf(__unvisited_alt_2773_stored_2782, _frontier_alt_2764, unvisited, __G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _unvisited_alt_2773, G, frontier, level, level_idx, _unvisited_est_2783, _unvisited_use_dense_2777)
                __unvisited_alt_2773_stored_2782 = glam_release!(__unvisited_alt_2773_stored_2782, glam_args)
                _unvisited_est_2783 = glam_release!(_unvisited_est_2783, glam_args)
                if _unvisited_use_dense_2777[]
                    _unvisited_nnz_count_2776 = glam_release!(_unvisited_nnz_count_2776, glam_args)
                    unvisited = glam_release!(unvisited, glam_args)
                    unvisited = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(level, 0), ))
                    _unvisited_nnz_count_2776 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    (__G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, G, frontier, level, level_idx, unvisited, _unvisited_nnz_count_2776, ) = kernel_3a81ae607e994a92a687af1163b9d06f(level, _frontier_alt_2764, level_idx, _unvisited_alt_2773, __G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, G, frontier, unvisited, _unvisited_nnz_count_2776, finch_size(level, 0))
                    _unvisited_use_dense_2777 = glam_release!(_unvisited_use_dense_2777, glam_args)
                    _unvisited_stored_2784 = glam_nnz(unvisited, _unvisited_nnz_count_2776, 0)
                    _unvisited_use_dense_2777 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    _unvisited_to_sparse_2785 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_to_sparse_2785, _unvisited_use_dense_2777, G, frontier, level, level_idx, unvisited, ) = kernel_5b997abad1504a0d88ff867845b8a24c(_unvisited_stored_2784, unvisited, __G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, G, frontier, level, level_idx, _unvisited_use_dense_2777, _unvisited_to_sparse_2785)
                    _unvisited_stored_2784 = glam_release!(_unvisited_stored_2784, glam_args)
                    if _unvisited_to_sparse_2785[]
                        _unvisited_to_sparse_2785 = glam_release!(_unvisited_to_sparse_2785, glam_args)
                        _unvisited_alt_2773 = glam_release!(_unvisited_alt_2773, glam_args)
                        _unvisited_alt_2773 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(unvisited, 0), ))
                        (__G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_use_dense_2777, G, frontier, level, level_idx, unvisited, ) = kernel_9fe415143044490e8fbd36374ed81de8(unvisited, __G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_use_dense_2777, G, frontier, level, level_idx, _unvisited_alt_2773, finch_size(unvisited, 0))
                    else
                        _unvisited_to_sparse_2785 = glam_release!(_unvisited_to_sparse_2785, glam_args)
                    end
                else
                    (__G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_use_dense_2777, G, frontier, level, level_idx, unvisited, ) = kernel_b1d3147559454c0ba772be7c3422f206(level, _frontier_alt_2764, level_idx, _unvisited_alt_2773, __G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _unvisited_use_dense_2777, G, frontier, unvisited, finch_size(level, 0))
                end
            end
            _unvisited_in_dense_2775 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (__G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_in_dense_2775, _unvisited_use_dense_2777, G, frontier, level, level_idx, unvisited, ) = kernel_1dc3bceb9f504288aa79c050e7a77b20(_unvisited_use_dense_2777, __G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, G, frontier, level, level_idx, unvisited, _unvisited_in_dense_2775)
            _frontier_stored_2757 = glam_nnz(_frontier_alt_2764, __frontier_alt_2764_nnz_count_2767, 0)
            if _unvisited_use_dense_2777[]
                _unvisited_use_dense_2777 = glam_release!(_unvisited_use_dense_2777, glam_args)
                _unvisited_stored_2759 = glam_nnz(unvisited, _unvisited_nnz_count_2776, 0)
                _push_pull_cost_2761 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _push_pull_cost_2762 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _push_pull_condition_2763 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _push_pull_condition_2763, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, ) = kernel_d9434dc68b1c4441b37a30f391b1c790(_frontier_stored_2757, G, _G_stored_2758, _unvisited_stored_2759, _G_T_2756, __G_T_2756_stored_2760, _frontier_alt_2764, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _unvisited_alt_2773, _unvisited_in_dense_2775, frontier, level, level_idx, unvisited, _push_pull_cost_2761, _push_pull_cost_2762, _push_pull_condition_2763)
                _frontier_stored_2757 = glam_release!(_frontier_stored_2757, glam_args)
                _push_pull_cost_2761 = glam_release!(_push_pull_cost_2761, glam_args)
                _push_pull_cost_2762 = glam_release!(_push_pull_cost_2762, glam_args)
                _unvisited_stored_2759 = glam_release!(_unvisited_stored_2759, glam_args)
                if _push_pull_condition_2763[]
                    _push_pull_condition_2763 = glam_release!(_push_pull_condition_2763, glam_args)
                    _unvisited_stored_2802 = glam_nnz(unvisited, _unvisited_nnz_count_2776, 0)
                    __frontier_2748_est_2803 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __frontier_2748_use_dense_2800 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, __frontier_2748_use_dense_2800, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, ) = kernel_cd5fecd10ce44b6c97b561af4a3ecccf(_frontier_alt_2764, G, _G_stored_2801, _unvisited_stored_2802, __frontier_2748_alt_2796, __G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, _G_T_2756, _G_stored_2758, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _unvisited_alt_2773, _unvisited_in_dense_2775, frontier, level, level_idx, unvisited, __frontier_2748_est_2803, __frontier_2748_use_dense_2800)
                    __frontier_2748_est_2803 = glam_release!(__frontier_2748_est_2803, glam_args)
                    _unvisited_stored_2802 = glam_release!(_unvisited_stored_2802, glam_args)
                    if __frontier_2748_use_dense_2800[]
                        ___frontier_2748_alt_2796_nnz_count_2799 = glam_release!(___frontier_2748_alt_2796_nnz_count_2799, glam_args)
                        __frontier_2748_alt_2796 = glam_release!(__frontier_2748_alt_2796, glam_args)
                        __frontier_2748_alt_2796 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(G, 1), ))
                        ___frontier_2748_alt_2796_nnz_count_2799 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        (__G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, ___frontier_2748_alt_2796_nnz_count_2799, ) = kernel_771b7a6112a745f4ae75e2253c60201f(_frontier_alt_2764, G, unvisited, __G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _unvisited_alt_2773, _unvisited_in_dense_2775, frontier, level, level_idx, __frontier_2748_alt_2796, ___frontier_2748_alt_2796_nnz_count_2799, finch_size(_frontier_alt_2764, 0), finch_size(G, 1))
                        __frontier_2748_use_dense_2800 = glam_release!(__frontier_2748_use_dense_2800, glam_args)
                        ___frontier_2748_alt_2796_stored_2804 = glam_nnz(__frontier_2748_alt_2796, ___frontier_2748_alt_2796_nnz_count_2799, 0)
                        __frontier_2748_use_dense_2800 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        __frontier_2748_to_sparse_2805 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (__G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, __frontier_2748_to_sparse_2805, __frontier_2748_use_dense_2800, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, ) = kernel_8b7fe16de7e14352875d5deb888dc237(___frontier_2748_alt_2796_stored_2804, __frontier_2748_alt_2796, __G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, __frontier_2748_use_dense_2800, __frontier_2748_to_sparse_2805)
                        ___frontier_2748_alt_2796_stored_2804 = glam_release!(___frontier_2748_alt_2796_stored_2804, glam_args)
                        if __frontier_2748_to_sparse_2805[]
                            __frontier_2748_to_sparse_2805 = glam_release!(__frontier_2748_to_sparse_2805, glam_args)
                            _frontier_2748 = glam_release!(_frontier_2748, glam_args)
                            _frontier_2748 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(__frontier_2748_alt_2796, 0), ))
                            (__G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, __frontier_2748_use_dense_2800, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, ) = kernel_767693b3f7864606a9f938af18f51cb8(__frontier_2748_alt_2796, __G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_use_dense_2800, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, _frontier_2748, finch_size(__frontier_2748_alt_2796, 0))
                        else
                            __frontier_2748_to_sparse_2805 = glam_release!(__frontier_2748_to_sparse_2805, glam_args)
                        end
                    else
                        _frontier_2748 = glam_release!(_frontier_2748, glam_args)
                        _frontier_2748 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(G, 1), ))
                        (__G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, __frontier_2748_use_dense_2800, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, ) = kernel_ce25f38d158843d9ad650453921ff438(_frontier_alt_2764, G, unvisited, __G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, __frontier_2748_use_dense_2800, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _unvisited_alt_2773, _unvisited_in_dense_2775, frontier, level, level_idx, _frontier_2748, finch_size(_frontier_alt_2764, 0), finch_size(G, 1))
                    end
                    __frontier_2748_in_dense_2798 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, __frontier_2748_in_dense_2798, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, ) = kernel_5f955a4f9f2f42dd9761279216934150(__frontier_2748_use_dense_2800, __G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, __frontier_2748_in_dense_2798)
                    __frontier_2748_use_dense_2800 = glam_release!(__frontier_2748_use_dense_2800, glam_args)
                else
                    _push_pull_condition_2763 = glam_release!(_push_pull_condition_2763, glam_args)
                    _unvisited_stored_2807 = glam_nnz(unvisited, _unvisited_nnz_count_2776, 0)
                    __frontier_2748_est_2809 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __frontier_2748_use_dense_2806 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, __frontier_2748_use_dense_2806, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, ) = kernel_70d43a9f05f74504a739ed2c22a812ab(_G_T_2756, _unvisited_stored_2807, _frontier_alt_2764, __G_T_2756_stored_2808, __frontier_2748_alt_2796, __G_T_2756_stored_2760, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, __frontier_2748_est_2809, __frontier_2748_use_dense_2806)
                    __frontier_2748_est_2809 = glam_release!(__frontier_2748_est_2809, glam_args)
                    _unvisited_stored_2807 = glam_release!(_unvisited_stored_2807, glam_args)
                    if __frontier_2748_use_dense_2806[]
                        ___frontier_2748_alt_2796_nnz_count_2799 = glam_release!(___frontier_2748_alt_2796_nnz_count_2799, glam_args)
                        __frontier_2748_alt_2796 = glam_release!(__frontier_2748_alt_2796, glam_args)
                        __frontier_2748_alt_2796 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_G_T_2756, 0), ))
                        ___frontier_2748_alt_2796_nnz_count_2799 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        _short_circuit_4143 = Finch.ShortCircuitScalar{false, Bool}()
                        (__G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, ___frontier_2748_alt_2796_nnz_count_2799, ) = kernel_cc29e7775758431bb3238f54dd7c8294(_frontier_alt_2764, _G_T_2756, unvisited, __G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, __frontier_2748_alt_2796, ___frontier_2748_alt_2796_nnz_count_2799, _short_circuit_4143, finch_size(_frontier_alt_2764, 0), finch_size(_G_T_2756, 0))
                        __frontier_2748_use_dense_2806 = glam_release!(__frontier_2748_use_dense_2806, glam_args)
                        _short_circuit_4143 = glam_release!(_short_circuit_4143, glam_args)
                        ___frontier_2748_alt_2796_stored_2810 = glam_nnz(__frontier_2748_alt_2796, ___frontier_2748_alt_2796_nnz_count_2799, 0)
                        __frontier_2748_use_dense_2806 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        __frontier_2748_to_sparse_2811 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (__G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, __frontier_2748_to_sparse_2811, __frontier_2748_use_dense_2806, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, ) = kernel_8b7fe16de7e14352875d5deb888dc237(___frontier_2748_alt_2796_stored_2810, __frontier_2748_alt_2796, __G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, __frontier_2748_use_dense_2806, __frontier_2748_to_sparse_2811)
                        ___frontier_2748_alt_2796_stored_2810 = glam_release!(___frontier_2748_alt_2796_stored_2810, glam_args)
                        if __frontier_2748_to_sparse_2811[]
                            __frontier_2748_to_sparse_2811 = glam_release!(__frontier_2748_to_sparse_2811, glam_args)
                            _frontier_2748 = glam_release!(_frontier_2748, glam_args)
                            _frontier_2748 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(__frontier_2748_alt_2796, 0), ))
                            (__G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, __frontier_2748_use_dense_2806, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, ) = kernel_767693b3f7864606a9f938af18f51cb8(__frontier_2748_alt_2796, __G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_use_dense_2806, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, _frontier_2748, finch_size(__frontier_2748_alt_2796, 0))
                        else
                            __frontier_2748_to_sparse_2811 = glam_release!(__frontier_2748_to_sparse_2811, glam_args)
                        end
                    else
                        _frontier_2748 = glam_release!(_frontier_2748, glam_args)
                        _frontier_2748 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_G_T_2756, 0), ))
                        _short_circuit_4203 = Finch.ShortCircuitScalar{false, Bool}()
                        (__G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, __frontier_2748_use_dense_2806, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, ) = kernel_e1ed6319718e476faaa0e04cdeb0971d(_frontier_alt_2764, _G_T_2756, unvisited, __G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, __frontier_2748_use_dense_2806, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, _frontier_2748, _short_circuit_4203, finch_size(_frontier_alt_2764, 0), finch_size(_G_T_2756, 0))
                        _short_circuit_4203 = glam_release!(_short_circuit_4203, glam_args)
                    end
                    __frontier_2748_in_dense_2798 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, __frontier_2748_in_dense_2798, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, ) = kernel_5f955a4f9f2f42dd9761279216934150(__frontier_2748_use_dense_2806, __G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, __frontier_2748_in_dense_2798)
                    __frontier_2748_use_dense_2806 = glam_release!(__frontier_2748_use_dense_2806, glam_args)
                end
            else
                _unvisited_use_dense_2777 = glam_release!(_unvisited_use_dense_2777, glam_args)
                _unvisited_stored_2759 = glam_dimension_size(_unvisited_alt_2773, 0)
                _push_pull_cost_2761 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _push_pull_cost_2762 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _push_pull_condition_2763 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _push_pull_condition_2763, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, ) = kernel_d9434dc68b1c4441b37a30f391b1c790(_frontier_stored_2757, G, _G_stored_2758, _unvisited_stored_2759, _G_T_2756, __G_T_2756_stored_2760, _frontier_alt_2764, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _unvisited_alt_2773, _unvisited_in_dense_2775, frontier, level, level_idx, unvisited, _push_pull_cost_2761, _push_pull_cost_2762, _push_pull_condition_2763)
                _frontier_stored_2757 = glam_release!(_frontier_stored_2757, glam_args)
                _push_pull_cost_2761 = glam_release!(_push_pull_cost_2761, glam_args)
                _push_pull_cost_2762 = glam_release!(_push_pull_cost_2762, glam_args)
                _unvisited_stored_2759 = glam_release!(_unvisited_stored_2759, glam_args)
                if _push_pull_condition_2763[]
                    _push_pull_condition_2763 = glam_release!(_push_pull_condition_2763, glam_args)
                    __unvisited_alt_2773_stored_2814 = glam_dimension_size(_unvisited_alt_2773, 0)
                    __frontier_2748_est_2815 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __frontier_2748_use_dense_2812 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, __frontier_2748_use_dense_2812, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, ) = kernel_f16e41b57b8a4efb90416a92f241faaa(_frontier_alt_2764, G, _G_stored_2813, __unvisited_alt_2773_stored_2814, __frontier_2748_alt_2796, __G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2826, _G_stored_2840, _frontier_2748, _unvisited_alt_2773, _unvisited_in_dense_2775, frontier, level, level_idx, unvisited, __frontier_2748_est_2815, __frontier_2748_use_dense_2812)
                    __frontier_2748_est_2815 = glam_release!(__frontier_2748_est_2815, glam_args)
                    __unvisited_alt_2773_stored_2814 = glam_release!(__unvisited_alt_2773_stored_2814, glam_args)
                    if __frontier_2748_use_dense_2812[]
                        ___frontier_2748_alt_2796_nnz_count_2799 = glam_release!(___frontier_2748_alt_2796_nnz_count_2799, glam_args)
                        __frontier_2748_alt_2796 = glam_release!(__frontier_2748_alt_2796, glam_args)
                        __frontier_2748_alt_2796 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(G, 1), ))
                        ___frontier_2748_alt_2796_nnz_count_2799 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        (__G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, ___frontier_2748_alt_2796_nnz_count_2799, ) = kernel_753dc5ad35bf40069bd47c51aeab0fae(_frontier_alt_2764, G, _unvisited_alt_2773, __G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _unvisited_in_dense_2775, frontier, level, level_idx, unvisited, __frontier_2748_alt_2796, ___frontier_2748_alt_2796_nnz_count_2799, finch_size(_frontier_alt_2764, 0), finch_size(G, 1))
                        __frontier_2748_use_dense_2812 = glam_release!(__frontier_2748_use_dense_2812, glam_args)
                        ___frontier_2748_alt_2796_stored_2816 = glam_nnz(__frontier_2748_alt_2796, ___frontier_2748_alt_2796_nnz_count_2799, 0)
                        __frontier_2748_use_dense_2812 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        __frontier_2748_to_sparse_2817 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (__G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, __frontier_2748_to_sparse_2817, __frontier_2748_use_dense_2812, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, ) = kernel_8b7fe16de7e14352875d5deb888dc237(___frontier_2748_alt_2796_stored_2816, __frontier_2748_alt_2796, __G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, __frontier_2748_use_dense_2812, __frontier_2748_to_sparse_2817)
                        ___frontier_2748_alt_2796_stored_2816 = glam_release!(___frontier_2748_alt_2796_stored_2816, glam_args)
                        if __frontier_2748_to_sparse_2817[]
                            __frontier_2748_to_sparse_2817 = glam_release!(__frontier_2748_to_sparse_2817, glam_args)
                            _frontier_2748 = glam_release!(_frontier_2748, glam_args)
                            _frontier_2748 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(__frontier_2748_alt_2796, 0), ))
                            (__G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, __frontier_2748_use_dense_2812, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, ) = kernel_767693b3f7864606a9f938af18f51cb8(__frontier_2748_alt_2796, __G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_use_dense_2812, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, _frontier_2748, finch_size(__frontier_2748_alt_2796, 0))
                        else
                            __frontier_2748_to_sparse_2817 = glam_release!(__frontier_2748_to_sparse_2817, glam_args)
                        end
                    else
                        _frontier_2748 = glam_release!(_frontier_2748, glam_args)
                        _frontier_2748 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(G, 1), ))
                        (__G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, __frontier_2748_use_dense_2812, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, ) = kernel_5e47e44c26194cf69b4cef753ece97a2(_frontier_alt_2764, G, _unvisited_alt_2773, __G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, __frontier_2748_use_dense_2812, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _unvisited_in_dense_2775, frontier, level, level_idx, unvisited, _frontier_2748, finch_size(_frontier_alt_2764, 0), finch_size(G, 1))
                    end
                    __frontier_2748_in_dense_2798 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, __frontier_2748_in_dense_2798, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, ) = kernel_5f955a4f9f2f42dd9761279216934150(__frontier_2748_use_dense_2812, __G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, __frontier_2748_in_dense_2798)
                    __frontier_2748_use_dense_2812 = glam_release!(__frontier_2748_use_dense_2812, glam_args)
                else
                    _push_pull_condition_2763 = glam_release!(_push_pull_condition_2763, glam_args)
                    __unvisited_alt_2773_stored_2819 = glam_dimension_size(_unvisited_alt_2773, 0)
                    __frontier_2748_est_2821 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __frontier_2748_use_dense_2818 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, __frontier_2748_use_dense_2818, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, ) = kernel_da782cdaf255429a8eba771fd3439ef0(_G_T_2756, __unvisited_alt_2773_stored_2819, _frontier_alt_2764, __G_T_2756_stored_2820, __frontier_2748_alt_2796, __G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2834, __G_T_2756_stored_2848, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, __frontier_2748_est_2821, __frontier_2748_use_dense_2818)
                    __frontier_2748_est_2821 = glam_release!(__frontier_2748_est_2821, glam_args)
                    __unvisited_alt_2773_stored_2819 = glam_release!(__unvisited_alt_2773_stored_2819, glam_args)
                    if __frontier_2748_use_dense_2818[]
                        ___frontier_2748_alt_2796_nnz_count_2799 = glam_release!(___frontier_2748_alt_2796_nnz_count_2799, glam_args)
                        __frontier_2748_alt_2796 = glam_release!(__frontier_2748_alt_2796, glam_args)
                        __frontier_2748_alt_2796 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_G_T_2756, 0), ))
                        ___frontier_2748_alt_2796_nnz_count_2799 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        _short_circuit_4903 = Finch.ShortCircuitScalar{false, Bool}()
                        (__G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, ___frontier_2748_alt_2796_nnz_count_2799, ) = kernel_8778ec3a09f64143bc31c394969b06cb(_frontier_alt_2764, _G_T_2756, _unvisited_alt_2773, __G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, __frontier_2748_alt_2796, ___frontier_2748_alt_2796_nnz_count_2799, _short_circuit_4903, finch_size(_frontier_alt_2764, 0), finch_size(_G_T_2756, 0))
                        __frontier_2748_use_dense_2818 = glam_release!(__frontier_2748_use_dense_2818, glam_args)
                        _short_circuit_4903 = glam_release!(_short_circuit_4903, glam_args)
                        ___frontier_2748_alt_2796_stored_2822 = glam_nnz(__frontier_2748_alt_2796, ___frontier_2748_alt_2796_nnz_count_2799, 0)
                        __frontier_2748_use_dense_2818 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        __frontier_2748_to_sparse_2823 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (__G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, __frontier_2748_to_sparse_2823, __frontier_2748_use_dense_2818, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, ) = kernel_8b7fe16de7e14352875d5deb888dc237(___frontier_2748_alt_2796_stored_2822, __frontier_2748_alt_2796, __G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, __frontier_2748_use_dense_2818, __frontier_2748_to_sparse_2823)
                        ___frontier_2748_alt_2796_stored_2822 = glam_release!(___frontier_2748_alt_2796_stored_2822, glam_args)
                        if __frontier_2748_to_sparse_2823[]
                            __frontier_2748_to_sparse_2823 = glam_release!(__frontier_2748_to_sparse_2823, glam_args)
                            _frontier_2748 = glam_release!(_frontier_2748, glam_args)
                            _frontier_2748 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(__frontier_2748_alt_2796, 0), ))
                            (__G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, __frontier_2748_use_dense_2818, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, ) = kernel_767693b3f7864606a9f938af18f51cb8(__frontier_2748_alt_2796, __G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_use_dense_2818, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, _frontier_2748, finch_size(__frontier_2748_alt_2796, 0))
                        else
                            __frontier_2748_to_sparse_2823 = glam_release!(__frontier_2748_to_sparse_2823, glam_args)
                        end
                    else
                        _frontier_2748 = glam_release!(_frontier_2748, glam_args)
                        _frontier_2748 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_G_T_2756, 0), ))
                        _short_circuit_4963 = Finch.ShortCircuitScalar{false, Bool}()
                        (__G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, __frontier_2748_use_dense_2818, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, ) = kernel_65465defc3d042c18db1b4f9404a325f(_frontier_alt_2764, _G_T_2756, _unvisited_alt_2773, __G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, __frontier_2748_use_dense_2818, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, _frontier_2748, _short_circuit_4963, finch_size(_frontier_alt_2764, 0), finch_size(_G_T_2756, 0))
                        _short_circuit_4963 = glam_release!(_short_circuit_4963, glam_args)
                    end
                    __frontier_2748_in_dense_2798 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, __frontier_2748_in_dense_2798, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, ) = kernel_5f955a4f9f2f42dd9761279216934150(__frontier_2748_use_dense_2818, __G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, __frontier_2748_in_dense_2798)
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
                (__G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_use_dense_2786, G, frontier, level, level_idx, unvisited, ) = kernel_86106af76fcb407c91f5f8eb291fa93a(_unvisited_stored_2787, frontier, _frontier_stored_2852, unvisited, __G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, G, level, level_idx, _unvisited_est_2788, _unvisited_use_dense_2786)
                _frontier_stored_2852 = glam_release!(_frontier_stored_2852, glam_args)
                _unvisited_est_2788 = glam_release!(_unvisited_est_2788, glam_args)
                _unvisited_stored_2787 = glam_release!(_unvisited_stored_2787, glam_args)
                if _unvisited_use_dense_2786[]
                    _unvisited_nnz_delta_5309 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    (__G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, G, frontier, level, level_idx, unvisited, _unvisited_nnz_count_2776, ) = kernel_ea8734c1bc4d4687bed3ebfeb625fdd6(level, frontier, level_idx, unvisited, __G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, G, _unvisited_nnz_count_2776, _unvisited_nnz_delta_5309, finch_size(level, 0))
                    _unvisited_nnz_delta_5309 = glam_release!(_unvisited_nnz_delta_5309, glam_args)
                    _unvisited_use_dense_2786 = glam_release!(_unvisited_use_dense_2786, glam_args)
                    _unvisited_stored_2789 = glam_nnz(unvisited, _unvisited_nnz_count_2776, 0)
                    _unvisited_use_dense_2786 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    _unvisited_to_sparse_2790 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_to_sparse_2790, _unvisited_use_dense_2786, G, frontier, level, level_idx, unvisited, ) = kernel_5b997abad1504a0d88ff867845b8a24c(_unvisited_stored_2789, unvisited, __G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, G, frontier, level, level_idx, _unvisited_use_dense_2786, _unvisited_to_sparse_2790)
                    _unvisited_stored_2789 = glam_release!(_unvisited_stored_2789, glam_args)
                    if _unvisited_to_sparse_2790[]
                        _unvisited_to_sparse_2790 = glam_release!(_unvisited_to_sparse_2790, glam_args)
                        _unvisited_alt_2773 = glam_release!(_unvisited_alt_2773, glam_args)
                        _unvisited_alt_2773 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(unvisited, 0), ))
                        (__G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_use_dense_2786, G, frontier, level, level_idx, unvisited, ) = kernel_9fe415143044490e8fbd36374ed81de8(unvisited, __G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_use_dense_2786, G, frontier, level, level_idx, _unvisited_alt_2773, finch_size(unvisited, 0))
                    else
                        _unvisited_to_sparse_2790 = glam_release!(_unvisited_to_sparse_2790, glam_args)
                    end
                else
                    _unvisited_alt_2773 = glam_release!(_unvisited_alt_2773, glam_args)
                    _unvisited_alt_2773 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(level, 0), ))
                    (__G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_use_dense_2786, G, frontier, level, level_idx, unvisited, ) = kernel_6ca86c004f6741a69e28ceb0bff3a0a6(level, frontier, level_idx, unvisited, __G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_use_dense_2786, G, _unvisited_alt_2773, finch_size(level, 0))
                end
            else
                _unvisited_in_dense_2775 = glam_release!(_unvisited_in_dense_2775, glam_args)
                __unvisited_alt_2773_stored_2791 = glam_dimension_size(_unvisited_alt_2773, 0)
                _unvisited_est_2792 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _unvisited_use_dense_2786 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_use_dense_2786, G, frontier, level, level_idx, unvisited, ) = kernel_86106af76fcb407c91f5f8eb291fa93a(__unvisited_alt_2773_stored_2791, frontier, _frontier_stored_2852, unvisited, __G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, G, level, level_idx, _unvisited_est_2792, _unvisited_use_dense_2786)
                __unvisited_alt_2773_stored_2791 = glam_release!(__unvisited_alt_2773_stored_2791, glam_args)
                _frontier_stored_2852 = glam_release!(_frontier_stored_2852, glam_args)
                _unvisited_est_2792 = glam_release!(_unvisited_est_2792, glam_args)
                if _unvisited_use_dense_2786[]
                    _unvisited_nnz_count_2776 = glam_release!(_unvisited_nnz_count_2776, glam_args)
                    unvisited = glam_release!(unvisited, glam_args)
                    unvisited = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(level, 0), ))
                    _unvisited_nnz_count_2776 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    (__G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, G, frontier, level, level_idx, unvisited, _unvisited_nnz_count_2776, ) = kernel_b77aac6d33094801bdda78f1cc3b132e(level, frontier, level_idx, _unvisited_alt_2773, __G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, G, unvisited, _unvisited_nnz_count_2776, finch_size(level, 0))
                    _unvisited_use_dense_2786 = glam_release!(_unvisited_use_dense_2786, glam_args)
                    _unvisited_stored_2793 = glam_nnz(unvisited, _unvisited_nnz_count_2776, 0)
                    _unvisited_use_dense_2786 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    _unvisited_to_sparse_2794 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_to_sparse_2794, _unvisited_use_dense_2786, G, frontier, level, level_idx, unvisited, ) = kernel_5b997abad1504a0d88ff867845b8a24c(_unvisited_stored_2793, unvisited, __G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, G, frontier, level, level_idx, _unvisited_use_dense_2786, _unvisited_to_sparse_2794)
                    _unvisited_stored_2793 = glam_release!(_unvisited_stored_2793, glam_args)
                    if _unvisited_to_sparse_2794[]
                        _unvisited_to_sparse_2794 = glam_release!(_unvisited_to_sparse_2794, glam_args)
                        _unvisited_alt_2773 = glam_release!(_unvisited_alt_2773, glam_args)
                        _unvisited_alt_2773 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(unvisited, 0), ))
                        (__G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_use_dense_2786, G, frontier, level, level_idx, unvisited, ) = kernel_9fe415143044490e8fbd36374ed81de8(unvisited, __G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_use_dense_2786, G, frontier, level, level_idx, _unvisited_alt_2773, finch_size(unvisited, 0))
                    else
                        _unvisited_to_sparse_2794 = glam_release!(_unvisited_to_sparse_2794, glam_args)
                    end
                else
                    (__G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_use_dense_2786, G, frontier, level, level_idx, unvisited, ) = kernel_3fef0ad36c124d849c4ed87de1923097(level, frontier, level_idx, _unvisited_alt_2773, __G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_use_dense_2786, G, unvisited, finch_size(level, 0))
                end
            end
            _unvisited_in_dense_2775 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (__G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_in_dense_2775, _unvisited_use_dense_2786, G, frontier, level, level_idx, unvisited, ) = kernel_1dc3bceb9f504288aa79c050e7a77b20(_unvisited_use_dense_2786, __G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, G, frontier, level, level_idx, unvisited, _unvisited_in_dense_2775)
            _frontier_stored_2757 = glam_dimension_size(frontier, 0)
            if _unvisited_use_dense_2786[]
                _unvisited_use_dense_2786 = glam_release!(_unvisited_use_dense_2786, glam_args)
                _unvisited_stored_2759 = glam_nnz(unvisited, _unvisited_nnz_count_2776, 0)
                _push_pull_cost_2761 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _push_pull_cost_2762 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _push_pull_condition_2763 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _push_pull_condition_2763, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, ) = kernel_4a535d5eb0f04a13abfa32d7eb90c84e(_frontier_stored_2757, G, _G_stored_2758, _unvisited_stored_2759, _G_T_2756, __G_T_2756_stored_2760, frontier, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_in_dense_2775, level, level_idx, unvisited, _push_pull_cost_2761, _push_pull_cost_2762, _push_pull_condition_2763)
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
                    (__G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, __frontier_2748_use_dense_2824, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, ) = kernel_45726cd1a14547f28e669628dee3d99d(_frontier_stored_2825, G, _G_stored_2826, _unvisited_stored_2827, __frontier_2748_alt_2796, __G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_in_dense_2775, frontier, level, level_idx, unvisited, __frontier_2748_est_2828, __frontier_2748_use_dense_2824)
                    __frontier_2748_est_2828 = glam_release!(__frontier_2748_est_2828, glam_args)
                    _frontier_stored_2825 = glam_release!(_frontier_stored_2825, glam_args)
                    _unvisited_stored_2827 = glam_release!(_unvisited_stored_2827, glam_args)
                    if __frontier_2748_use_dense_2824[]
                        ___frontier_2748_alt_2796_nnz_count_2799 = glam_release!(___frontier_2748_alt_2796_nnz_count_2799, glam_args)
                        __frontier_2748_alt_2796 = glam_release!(__frontier_2748_alt_2796, glam_args)
                        __frontier_2748_alt_2796 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(G, 1), ))
                        ___frontier_2748_alt_2796_nnz_count_2799 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        (__G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, ___frontier_2748_alt_2796_nnz_count_2799, ) = kernel_7222cc9a522f4286bef362187ff9169f(frontier, G, unvisited, __G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_in_dense_2775, level, level_idx, __frontier_2748_alt_2796, ___frontier_2748_alt_2796_nnz_count_2799, finch_size(frontier, 0), finch_size(G, 1))
                        __frontier_2748_use_dense_2824 = glam_release!(__frontier_2748_use_dense_2824, glam_args)
                        ___frontier_2748_alt_2796_stored_2829 = glam_nnz(__frontier_2748_alt_2796, ___frontier_2748_alt_2796_nnz_count_2799, 0)
                        __frontier_2748_use_dense_2824 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        __frontier_2748_to_sparse_2830 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (__G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, __frontier_2748_to_sparse_2830, __frontier_2748_use_dense_2824, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, ) = kernel_8b7fe16de7e14352875d5deb888dc237(___frontier_2748_alt_2796_stored_2829, __frontier_2748_alt_2796, __G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, __frontier_2748_use_dense_2824, __frontier_2748_to_sparse_2830)
                        ___frontier_2748_alt_2796_stored_2829 = glam_release!(___frontier_2748_alt_2796_stored_2829, glam_args)
                        if __frontier_2748_to_sparse_2830[]
                            __frontier_2748_to_sparse_2830 = glam_release!(__frontier_2748_to_sparse_2830, glam_args)
                            _frontier_2748 = glam_release!(_frontier_2748, glam_args)
                            _frontier_2748 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(__frontier_2748_alt_2796, 0), ))
                            (__G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, __frontier_2748_use_dense_2824, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, ) = kernel_767693b3f7864606a9f938af18f51cb8(__frontier_2748_alt_2796, __G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_use_dense_2824, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, _frontier_2748, finch_size(__frontier_2748_alt_2796, 0))
                        else
                            __frontier_2748_to_sparse_2830 = glam_release!(__frontier_2748_to_sparse_2830, glam_args)
                        end
                    else
                        _frontier_2748 = glam_release!(_frontier_2748, glam_args)
                        _frontier_2748 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(G, 1), ))
                        (__G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, __frontier_2748_use_dense_2824, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, ) = kernel_e4703a72932f4363bf694a2fc5b8827a(frontier, G, unvisited, __G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, __frontier_2748_use_dense_2824, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_in_dense_2775, level, level_idx, _frontier_2748, finch_size(frontier, 0), finch_size(G, 1))
                    end
                    __frontier_2748_in_dense_2798 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, __frontier_2748_in_dense_2798, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, ) = kernel_5f955a4f9f2f42dd9761279216934150(__frontier_2748_use_dense_2824, __G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, __frontier_2748_in_dense_2798)
                    __frontier_2748_use_dense_2824 = glam_release!(__frontier_2748_use_dense_2824, glam_args)
                else
                    _push_pull_condition_2763 = glam_release!(_push_pull_condition_2763, glam_args)
                    _unvisited_stored_2832 = glam_nnz(unvisited, _unvisited_nnz_count_2776, 0)
                    _frontier_stored_2833 = glam_dimension_size(frontier, 0)
                    __frontier_2748_est_2835 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __frontier_2748_use_dense_2831 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, __frontier_2748_use_dense_2831, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, ) = kernel_f4a94cde6bce40418f1b73ca2d18e61b(_G_T_2756, _unvisited_stored_2832, _frontier_stored_2833, __G_T_2756_stored_2834, frontier, __frontier_2748_alt_2796, __G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2848, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_in_dense_2775, G, level, level_idx, unvisited, __frontier_2748_est_2835, __frontier_2748_use_dense_2831)
                    __frontier_2748_est_2835 = glam_release!(__frontier_2748_est_2835, glam_args)
                    _frontier_stored_2833 = glam_release!(_frontier_stored_2833, glam_args)
                    _unvisited_stored_2832 = glam_release!(_unvisited_stored_2832, glam_args)
                    if __frontier_2748_use_dense_2831[]
                        ___frontier_2748_alt_2796_nnz_count_2799 = glam_release!(___frontier_2748_alt_2796_nnz_count_2799, glam_args)
                        __frontier_2748_alt_2796 = glam_release!(__frontier_2748_alt_2796, glam_args)
                        __frontier_2748_alt_2796 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_G_T_2756, 0), ))
                        ___frontier_2748_alt_2796_nnz_count_2799 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        _short_circuit_6286 = Finch.ShortCircuitScalar{false, Bool}()
                        (__G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, ___frontier_2748_alt_2796_nnz_count_2799, ) = kernel_f6d4c796919648adbdcd8d864562b81f(frontier, _G_T_2756, unvisited, __G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_in_dense_2775, G, level, level_idx, __frontier_2748_alt_2796, ___frontier_2748_alt_2796_nnz_count_2799, _short_circuit_6286, finch_size(frontier, 0), finch_size(_G_T_2756, 0))
                        __frontier_2748_use_dense_2831 = glam_release!(__frontier_2748_use_dense_2831, glam_args)
                        _short_circuit_6286 = glam_release!(_short_circuit_6286, glam_args)
                        ___frontier_2748_alt_2796_stored_2836 = glam_nnz(__frontier_2748_alt_2796, ___frontier_2748_alt_2796_nnz_count_2799, 0)
                        __frontier_2748_use_dense_2831 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        __frontier_2748_to_sparse_2837 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (__G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, __frontier_2748_to_sparse_2837, __frontier_2748_use_dense_2831, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, ) = kernel_8b7fe16de7e14352875d5deb888dc237(___frontier_2748_alt_2796_stored_2836, __frontier_2748_alt_2796, __G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, __frontier_2748_use_dense_2831, __frontier_2748_to_sparse_2837)
                        ___frontier_2748_alt_2796_stored_2836 = glam_release!(___frontier_2748_alt_2796_stored_2836, glam_args)
                        if __frontier_2748_to_sparse_2837[]
                            __frontier_2748_to_sparse_2837 = glam_release!(__frontier_2748_to_sparse_2837, glam_args)
                            _frontier_2748 = glam_release!(_frontier_2748, glam_args)
                            _frontier_2748 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(__frontier_2748_alt_2796, 0), ))
                            (__G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, __frontier_2748_use_dense_2831, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, ) = kernel_767693b3f7864606a9f938af18f51cb8(__frontier_2748_alt_2796, __G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_use_dense_2831, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, _frontier_2748, finch_size(__frontier_2748_alt_2796, 0))
                        else
                            __frontier_2748_to_sparse_2837 = glam_release!(__frontier_2748_to_sparse_2837, glam_args)
                        end
                    else
                        _frontier_2748 = glam_release!(_frontier_2748, glam_args)
                        _frontier_2748 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_G_T_2756, 0), ))
                        _short_circuit_6346 = Finch.ShortCircuitScalar{false, Bool}()
                        (__G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, __frontier_2748_use_dense_2831, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, ) = kernel_4b2661ffe9e44245a18194554ccb502f(frontier, _G_T_2756, unvisited, __G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, __frontier_2748_use_dense_2831, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_in_dense_2775, G, level, level_idx, _frontier_2748, _short_circuit_6346, finch_size(frontier, 0), finch_size(_G_T_2756, 0))
                        _short_circuit_6346 = glam_release!(_short_circuit_6346, glam_args)
                    end
                    __frontier_2748_in_dense_2798 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, __frontier_2748_in_dense_2798, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, ) = kernel_5f955a4f9f2f42dd9761279216934150(__frontier_2748_use_dense_2831, __G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, __frontier_2748_in_dense_2798)
                    __frontier_2748_use_dense_2831 = glam_release!(__frontier_2748_use_dense_2831, glam_args)
                end
            else
                _unvisited_use_dense_2786 = glam_release!(_unvisited_use_dense_2786, glam_args)
                _unvisited_stored_2759 = glam_dimension_size(_unvisited_alt_2773, 0)
                _push_pull_cost_2761 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _push_pull_cost_2762 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _push_pull_condition_2763 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _push_pull_condition_2763, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, ) = kernel_4a535d5eb0f04a13abfa32d7eb90c84e(_frontier_stored_2757, G, _G_stored_2758, _unvisited_stored_2759, _G_T_2756, __G_T_2756_stored_2760, frontier, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_in_dense_2775, level, level_idx, unvisited, _push_pull_cost_2761, _push_pull_cost_2762, _push_pull_condition_2763)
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
                    (__G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, __frontier_2748_use_dense_2838, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, ) = kernel_8f3d1132e557425ab21846081e858392(_frontier_stored_2839, G, _G_stored_2840, __unvisited_alt_2773_stored_2841, __frontier_2748_alt_2796, __G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_in_dense_2775, frontier, level, level_idx, unvisited, __frontier_2748_est_2842, __frontier_2748_use_dense_2838)
                    __frontier_2748_est_2842 = glam_release!(__frontier_2748_est_2842, glam_args)
                    __unvisited_alt_2773_stored_2841 = glam_release!(__unvisited_alt_2773_stored_2841, glam_args)
                    _frontier_stored_2839 = glam_release!(_frontier_stored_2839, glam_args)
                    if __frontier_2748_use_dense_2838[]
                        ___frontier_2748_alt_2796_nnz_count_2799 = glam_release!(___frontier_2748_alt_2796_nnz_count_2799, glam_args)
                        __frontier_2748_alt_2796 = glam_release!(__frontier_2748_alt_2796, glam_args)
                        __frontier_2748_alt_2796 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(G, 1), ))
                        ___frontier_2748_alt_2796_nnz_count_2799 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        (__G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, ___frontier_2748_alt_2796_nnz_count_2799, ) = kernel_f9ce66b1e0ba462280e719f6b0fcaf6f(frontier, G, _unvisited_alt_2773, __G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_in_dense_2775, level, level_idx, unvisited, __frontier_2748_alt_2796, ___frontier_2748_alt_2796_nnz_count_2799, finch_size(frontier, 0), finch_size(G, 1))
                        __frontier_2748_use_dense_2838 = glam_release!(__frontier_2748_use_dense_2838, glam_args)
                        ___frontier_2748_alt_2796_stored_2843 = glam_nnz(__frontier_2748_alt_2796, ___frontier_2748_alt_2796_nnz_count_2799, 0)
                        __frontier_2748_use_dense_2838 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        __frontier_2748_to_sparse_2844 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (__G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, __frontier_2748_to_sparse_2844, __frontier_2748_use_dense_2838, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, ) = kernel_8b7fe16de7e14352875d5deb888dc237(___frontier_2748_alt_2796_stored_2843, __frontier_2748_alt_2796, __G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, __frontier_2748_use_dense_2838, __frontier_2748_to_sparse_2844)
                        ___frontier_2748_alt_2796_stored_2843 = glam_release!(___frontier_2748_alt_2796_stored_2843, glam_args)
                        if __frontier_2748_to_sparse_2844[]
                            __frontier_2748_to_sparse_2844 = glam_release!(__frontier_2748_to_sparse_2844, glam_args)
                            _frontier_2748 = glam_release!(_frontier_2748, glam_args)
                            _frontier_2748 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(__frontier_2748_alt_2796, 0), ))
                            (__G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, __frontier_2748_use_dense_2838, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, ) = kernel_767693b3f7864606a9f938af18f51cb8(__frontier_2748_alt_2796, __G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_use_dense_2838, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, _frontier_2748, finch_size(__frontier_2748_alt_2796, 0))
                        else
                            __frontier_2748_to_sparse_2844 = glam_release!(__frontier_2748_to_sparse_2844, glam_args)
                        end
                    else
                        _frontier_2748 = glam_release!(_frontier_2748, glam_args)
                        _frontier_2748 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(G, 1), ))
                        (__G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, __frontier_2748_use_dense_2838, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, ) = kernel_578d6c8b18fb4316b8829f43c71bb9be(frontier, G, _unvisited_alt_2773, __G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, __frontier_2748_use_dense_2838, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_alt_2764, _unvisited_in_dense_2775, level, level_idx, unvisited, _frontier_2748, finch_size(frontier, 0), finch_size(G, 1))
                    end
                    __frontier_2748_in_dense_2798 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, __frontier_2748_in_dense_2798, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, ) = kernel_5f955a4f9f2f42dd9761279216934150(__frontier_2748_use_dense_2838, __G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, __frontier_2748_in_dense_2798)
                    __frontier_2748_use_dense_2838 = glam_release!(__frontier_2748_use_dense_2838, glam_args)
                else
                    _push_pull_condition_2763 = glam_release!(_push_pull_condition_2763, glam_args)
                    __unvisited_alt_2773_stored_2846 = glam_dimension_size(_unvisited_alt_2773, 0)
                    _frontier_stored_2847 = glam_dimension_size(frontier, 0)
                    __frontier_2748_est_2849 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __frontier_2748_use_dense_2845 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, __frontier_2748_use_dense_2845, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, ) = kernel_c2390b8ebf1040468299c6ebb51f5467(_G_T_2756, __unvisited_alt_2773_stored_2846, _frontier_stored_2847, __G_T_2756_stored_2848, frontier, __frontier_2748_alt_2796, __G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_in_dense_2775, G, level, level_idx, unvisited, __frontier_2748_est_2849, __frontier_2748_use_dense_2845)
                    __frontier_2748_est_2849 = glam_release!(__frontier_2748_est_2849, glam_args)
                    __unvisited_alt_2773_stored_2846 = glam_release!(__unvisited_alt_2773_stored_2846, glam_args)
                    _frontier_stored_2847 = glam_release!(_frontier_stored_2847, glam_args)
                    if __frontier_2748_use_dense_2845[]
                        ___frontier_2748_alt_2796_nnz_count_2799 = glam_release!(___frontier_2748_alt_2796_nnz_count_2799, glam_args)
                        __frontier_2748_alt_2796 = glam_release!(__frontier_2748_alt_2796, glam_args)
                        __frontier_2748_alt_2796 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_G_T_2756, 0), ))
                        ___frontier_2748_alt_2796_nnz_count_2799 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        _short_circuit_7050 = Finch.ShortCircuitScalar{false, Bool}()
                        (__G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, ___frontier_2748_alt_2796_nnz_count_2799, ) = kernel_a53294d8793440df85fb7299e1174bff(frontier, _G_T_2756, _unvisited_alt_2773, __G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_in_dense_2775, G, level, level_idx, unvisited, __frontier_2748_alt_2796, ___frontier_2748_alt_2796_nnz_count_2799, _short_circuit_7050, finch_size(frontier, 0), finch_size(_G_T_2756, 0))
                        __frontier_2748_use_dense_2845 = glam_release!(__frontier_2748_use_dense_2845, glam_args)
                        _short_circuit_7050 = glam_release!(_short_circuit_7050, glam_args)
                        ___frontier_2748_alt_2796_stored_2850 = glam_nnz(__frontier_2748_alt_2796, ___frontier_2748_alt_2796_nnz_count_2799, 0)
                        __frontier_2748_use_dense_2845 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        __frontier_2748_to_sparse_2851 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (__G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, __frontier_2748_to_sparse_2851, __frontier_2748_use_dense_2845, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, ) = kernel_8b7fe16de7e14352875d5deb888dc237(___frontier_2748_alt_2796_stored_2850, __frontier_2748_alt_2796, __G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, __frontier_2748_use_dense_2845, __frontier_2748_to_sparse_2851)
                        ___frontier_2748_alt_2796_stored_2850 = glam_release!(___frontier_2748_alt_2796_stored_2850, glam_args)
                        if __frontier_2748_to_sparse_2851[]
                            __frontier_2748_to_sparse_2851 = glam_release!(__frontier_2748_to_sparse_2851, glam_args)
                            _frontier_2748 = glam_release!(_frontier_2748, glam_args)
                            _frontier_2748 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(__frontier_2748_alt_2796, 0), ))
                            (__G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, __frontier_2748_use_dense_2845, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, ) = kernel_767693b3f7864606a9f938af18f51cb8(__frontier_2748_alt_2796, __G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_use_dense_2845, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, _frontier_2748, finch_size(__frontier_2748_alt_2796, 0))
                        else
                            __frontier_2748_to_sparse_2851 = glam_release!(__frontier_2748_to_sparse_2851, glam_args)
                        end
                    else
                        _frontier_2748 = glam_release!(_frontier_2748, glam_args)
                        _frontier_2748 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_G_T_2756, 0), ))
                        _short_circuit_7110 = Finch.ShortCircuitScalar{false, Bool}()
                        (__G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, __frontier_2748_use_dense_2845, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, ) = kernel_4e494642df79485fb5853298440bbf3d(frontier, _G_T_2756, _unvisited_alt_2773, __G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, __frontier_2748_use_dense_2845, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_alt_2764, _unvisited_in_dense_2775, G, level, level_idx, unvisited, _frontier_2748, _short_circuit_7110, finch_size(frontier, 0), finch_size(_G_T_2756, 0))
                        _short_circuit_7110 = glam_release!(_short_circuit_7110, glam_args)
                    end
                    __frontier_2748_in_dense_2798 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, __frontier_2748_in_dense_2798, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, ) = kernel_5f955a4f9f2f42dd9761279216934150(__frontier_2748_use_dense_2845, __G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, __frontier_2748_in_dense_2798)
                    __frontier_2748_use_dense_2845 = glam_release!(__frontier_2748_use_dense_2845, glam_args)
                end
            end
        end
        if __frontier_2748_in_dense_2798[]
            __frontier_2748_stored_2769 = glam_nnz(__frontier_2748_alt_2796, ___frontier_2748_alt_2796_nnz_count_2799, 0)
            _frontier_est_2770 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            _frontier_use_dense_2768 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (__G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, __frontier_2748_in_dense_2798, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _frontier_use_dense_2768, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, ) = kernel_4586cb99cbb144ea97f8c8f5847b5fa0(__frontier_2748_stored_2769, _frontier_alt_2764, __G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, __frontier_2748_in_dense_2798, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, _frontier_est_2770, _frontier_use_dense_2768)
            __frontier_2748_stored_2769 = glam_release!(__frontier_2748_stored_2769, glam_args)
            _frontier_est_2770 = glam_release!(_frontier_est_2770, glam_args)
            if _frontier_use_dense_2768[]
                __frontier_alt_2764_nnz_count_2767 = glam_release!(__frontier_alt_2764_nnz_count_2767, glam_args)
                _frontier_alt_2764 = glam_release!(_frontier_alt_2764, glam_args)
                _frontier_alt_2764 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(__frontier_2748_alt_2796, 0), ))
                __frontier_alt_2764_nnz_count_2767 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                (__G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, __frontier_2748_in_dense_2798, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, __frontier_alt_2764_nnz_count_2767, ) = kernel_f0278084f3944a82b1dd42b20cde540e(__frontier_2748_alt_2796, __G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_in_dense_2798, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, _frontier_alt_2764, __frontier_alt_2764_nnz_count_2767, finch_size(__frontier_2748_alt_2796, 0))
                _frontier_use_dense_2768 = glam_release!(_frontier_use_dense_2768, glam_args)
                __frontier_alt_2764_stored_2771 = glam_nnz(_frontier_alt_2764, __frontier_alt_2764_nnz_count_2767, 0)
                _frontier_use_dense_2768 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                _frontier_to_sparse_2772 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, __frontier_2748_in_dense_2798, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _frontier_to_sparse_2772, _frontier_use_dense_2768, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, ) = kernel_9cb0257c83424a30a3c3c2d07cd6d775(__frontier_alt_2764_stored_2771, _frontier_alt_2764, __G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, __frontier_2748_in_dense_2798, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, _frontier_use_dense_2768, _frontier_to_sparse_2772)
                __frontier_alt_2764_stored_2771 = glam_release!(__frontier_alt_2764_stored_2771, glam_args)
                if _frontier_to_sparse_2772[]
                    _frontier_to_sparse_2772 = glam_release!(_frontier_to_sparse_2772, glam_args)
                    frontier = glam_release!(frontier, glam_args)
                    frontier = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(__frontier_2748_alt_2796, 0), ))
                    (__G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, __frontier_2748_in_dense_2798, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _frontier_use_dense_2768, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, ) = kernel_e9fd7aafe1f14067887f1e5019721171(__frontier_2748_alt_2796, __G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_in_dense_2798, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _frontier_use_dense_2768, _unvisited_alt_2773, _unvisited_in_dense_2775, G, level, level_idx, unvisited, frontier, finch_size(__frontier_2748_alt_2796, 0))
                else
                    _frontier_to_sparse_2772 = glam_release!(_frontier_to_sparse_2772, glam_args)
                end
            else
                frontier = glam_release!(frontier, glam_args)
                frontier = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(__frontier_2748_alt_2796, 0), ))
                (__G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, __frontier_2748_in_dense_2798, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _frontier_use_dense_2768, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, ) = kernel_e9fd7aafe1f14067887f1e5019721171(__frontier_2748_alt_2796, __G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_in_dense_2798, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _frontier_use_dense_2768, _unvisited_alt_2773, _unvisited_in_dense_2775, G, level, level_idx, unvisited, frontier, finch_size(__frontier_2748_alt_2796, 0))
            end
        else
            __frontier_2748_stored_2769 = glam_dimension_size(_frontier_2748, 0)
            _frontier_est_2770 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            _frontier_use_dense_2768 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (__G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, __frontier_2748_in_dense_2798, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _frontier_use_dense_2768, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, ) = kernel_4586cb99cbb144ea97f8c8f5847b5fa0(__frontier_2748_stored_2769, _frontier_alt_2764, __G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, __frontier_2748_in_dense_2798, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, _frontier_est_2770, _frontier_use_dense_2768)
            __frontier_2748_stored_2769 = glam_release!(__frontier_2748_stored_2769, glam_args)
            _frontier_est_2770 = glam_release!(_frontier_est_2770, glam_args)
            if _frontier_use_dense_2768[]
                __frontier_alt_2764_nnz_count_2767 = glam_release!(__frontier_alt_2764_nnz_count_2767, glam_args)
                _frontier_alt_2764 = glam_release!(_frontier_alt_2764, glam_args)
                _frontier_alt_2764 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_frontier_2748, 0), ))
                __frontier_alt_2764_nnz_count_2767 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                (__G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, __frontier_2748_in_dense_2798, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, __frontier_alt_2764_nnz_count_2767, ) = kernel_78b6aed8463848cb810dd15649bab6d3(_frontier_2748, __G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, __frontier_2748_in_dense_2798, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, _frontier_alt_2764, __frontier_alt_2764_nnz_count_2767, finch_size(_frontier_2748, 0))
                _frontier_use_dense_2768 = glam_release!(_frontier_use_dense_2768, glam_args)
                __frontier_alt_2764_stored_2771 = glam_nnz(_frontier_alt_2764, __frontier_alt_2764_nnz_count_2767, 0)
                _frontier_use_dense_2768 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                _frontier_to_sparse_2772 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, __frontier_2748_in_dense_2798, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _frontier_to_sparse_2772, _frontier_use_dense_2768, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, ) = kernel_9cb0257c83424a30a3c3c2d07cd6d775(__frontier_alt_2764_stored_2771, _frontier_alt_2764, __G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, __frontier_2748_in_dense_2798, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, _frontier_use_dense_2768, _frontier_to_sparse_2772)
                __frontier_alt_2764_stored_2771 = glam_release!(__frontier_alt_2764_stored_2771, glam_args)
                if _frontier_to_sparse_2772[]
                    _frontier_to_sparse_2772 = glam_release!(_frontier_to_sparse_2772, glam_args)
                    frontier = glam_release!(frontier, glam_args)
                    frontier = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_frontier_alt_2764, 0), ))
                    (__G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, __frontier_2748_in_dense_2798, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _frontier_use_dense_2768, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, ) = kernel_8d8eb18148bd46ddb55c52986446d516(_frontier_alt_2764, __G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, __frontier_2748_in_dense_2798, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_use_dense_2768, _unvisited_alt_2773, _unvisited_in_dense_2775, G, level, level_idx, unvisited, frontier, finch_size(_frontier_alt_2764, 0))
                else
                    _frontier_to_sparse_2772 = glam_release!(_frontier_to_sparse_2772, glam_args)
                end
            else
                frontier = glam_release!(frontier, glam_args)
                frontier = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_frontier_2748, 0), ))
                (__G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, __frontier_2748_in_dense_2798, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _frontier_use_dense_2768, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, ) = kernel_f338118aa5734e2f924fbbf1e51e6bc6(_frontier_2748, __G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, __frontier_2748_in_dense_2798, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_alt_2764, _frontier_use_dense_2768, _unvisited_alt_2773, _unvisited_in_dense_2775, G, level, level_idx, unvisited, frontier, finch_size(_frontier_2748, 0))
            end
        end
        _frontier_in_dense_2766 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        (__G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, __frontier_2748_in_dense_2798, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _frontier_in_dense_2766, _frontier_use_dense_2768, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, ) = kernel_5ff305a7ed814e3f98fab9e7e12554b4(_frontier_use_dense_2768, level_idx, __G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, __frontier_2748_in_dense_2798, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, unvisited, _frontier_in_dense_2766)
        if _frontier_use_dense_2768[]
            _frontier_use_dense_2768 = glam_release!(_frontier_use_dense_2768, glam_args)
            __frontier_alt_2764_stored_2853 = glam_nnz(_frontier_alt_2764, __frontier_alt_2764_nnz_count_2767, 0)
            nonempty = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (__G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, __frontier_2748_in_dense_2798, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _frontier_in_dense_2766, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, nonempty, unvisited, ) = kernel_99f94657755740219869e2346209d70a(__frontier_alt_2764_stored_2853, __G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, __frontier_2748_in_dense_2798, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _frontier_in_dense_2766, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, nonempty)
            __frontier_alt_2764_stored_2853 = glam_release!(__frontier_alt_2764_stored_2853, glam_args)
        else
            _frontier_use_dense_2768 = glam_release!(_frontier_use_dense_2768, glam_args)
            _frontier_stored_2854 = glam_dimension_size(frontier, 0)
            nonempty = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (__G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, __frontier_2748_in_dense_2798, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _frontier_in_dense_2766, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, nonempty, unvisited, ) = kernel_99f94657755740219869e2346209d70a(_frontier_stored_2854, __G_T_2756_stored_2760, __G_T_2756_stored_2808, __G_T_2756_stored_2820, __G_T_2756_stored_2834, __G_T_2756_stored_2848, __frontier_2748_alt_2796, __frontier_2748_in_dense_2798, _G_T_2756, _G_stored_2758, _G_stored_2801, _G_stored_2813, _G_stored_2826, _G_stored_2840, _frontier_2748, _frontier_alt_2764, _frontier_in_dense_2766, _unvisited_alt_2773, _unvisited_in_dense_2775, G, frontier, level, level_idx, unvisited, nonempty)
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
    (__frontier_2748_in_dense_2798, _unvisited_in_alt_2795, level, ) = kernel_99b62300c70d4c0890cce7dc6c2f61a3(_unvisited_in_dense_2775, __frontier_2748_in_dense_2798, level, _unvisited_in_alt_2795)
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
