module Glam_multi_source_bfs

using Finch

const GLAM_ARG_NAMES = ("G", "S", )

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
# arguments: S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #init_arg#9462 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#9463 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#9462, #init_arg#9463, G, S
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Scalar{0, Int64}(0)
        v3 = Finch.Scalar{0, Int64}(0)
    Finch.@finch_kernel function kernel_9f4080b5983a4740b33589766add8b80_scalars(v0,v1,v2,v3)
        v2[] := finch_size(v0,0)
        v3[] := finch_size(v1,0)
        return v2,v3,v1,v0
    end
end)

function kernel_9f4080b5983a4740b33589766add8b80(v0, v1, v2, v3)
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0, Int64}(glam_scalar_value(v3))
    glam_results = kernel_9f4080b5983a4740b33589766add8b80_scalars(v0, v1, glam_s_v2, glam_s_v3)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    return map(x -> x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 1
# arguments: S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), #init_arg#9464 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#9465 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#9464, #init_arg#9465, G, S, level
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v3 = Finch.Scalar{0, Int64}(0)
        v4 = Finch.Scalar{0, Int64}(0)
    Finch.@finch_kernel function kernel_18a304fc37bd42bc92c6bdeb8d58f11a_scalars(v0,v1,v2,v3,v4)
        v3[] := finch_size(v0,0)
        v4[] := finch_size(v1,0)
        return v3,v4,v1,v0,v2
    end
end)

function kernel_18a304fc37bd42bc92c6bdeb8d58f11a(v0, v1, v2, v3, v4)
    glam_s_v3 = Finch.Scalar{0, Int64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0, Int64}(glam_scalar_value(v4))
    glam_results = kernel_18a304fc37bd42bc92c6bdeb8d58f11a_scalars(v0, v1, v2, glam_s_v3, glam_s_v4)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    return map(x -> x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 2
# arguments: S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#9466 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#9467 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_nnz_count#9476 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#9466, #init_arg#9467, G, frontier, level, level_idx, nonempty, unvisited, #unvisited_nnz_count#9476
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Scalar{0, Int64}(0)
        v6 = Finch.Scalar{false, Bool}(false)
        v7 = Finch.Scalar{0, Int64}(0)
        v8 = Finch.Scalar{0, Int64}(0)
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = 1
        v11 = 1
        v12 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_697ad95f61164994b510c519a0c78cad_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v4 .= false
        for v20 = 1:v10
            for v21 = 1:v11
                let v22 = v0[v21,v20]
                    if !isequal(v22,false)
                        v4[v21,v20] <<Finch.initwrite(false)>>= v22
                    end
                end
            end
        end
        v9 .= 0
        for v23 = 1:v12
            for v24 = 1:v13
                v1[v24,v23] := true
                v9[] += !isequal(true,false)
            end
        end
        v5[] := 1
        v6[] := true
        v7[] := finch_size(v4,0)
        v8[] := finch_size(v4,1)
        return v7,v8,v2,v4,v3,v5,v6,v1,v9
    end
end)

function kernel_697ad95f61164994b510c519a0c78cad(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13)
    glam_s_v5 = Finch.Scalar{0, Int64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0, Int64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_results = kernel_697ad95f61164994b510c519a0c78cad_scalars(v0, v1, v2, v3, v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, v10, v11, v12, v13)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    return map(x -> x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x, glam_results)
end

# block kernel 3
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#9472_stored#9478 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#9472 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#9475 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#9459 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #init_arg#9483 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#9484 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#9472_stored#9478, #G_T#9472, #G_stored#9475, #frontier#9459, #init_arg#9483, #init_arg#9484, G, frontier, level, level_idx, nonempty, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v7 = Finch.Scalar{0, Int64}(0)
        v8 = Finch.Scalar{false, Bool}(false)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = Finch.Scalar{0, Int64}(0)
    Finch.@finch_kernel function kernel_da89a9c69b4a4be488d869c33d3e251a_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v10[] := finch_size(v0,0)
        v11[] := finch_size(v0,1)
        return v1,v2,v3,v4,v10,v11,v5,v0,v6,v7,v8,v9
    end
end)

function kernel_da89a9c69b4a4be488d869c33d3e251a(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11)
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v7 = Finch.Scalar{0, Int64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{false, Bool}(glam_scalar_value(v8))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_results = kernel_da89a9c69b4a4be488d869c33d3e251a_scalars(v0, glam_s_v1, v2, glam_s_v3, v4, v5, v6, glam_s_v7, glam_s_v8, v9, glam_s_v10, glam_s_v11)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    return map(x -> x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v3 ? v3 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 4
# arguments: #frontier#9459 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#9472_stored#9478 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#9472 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#9475 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#9482 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#9485 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#9495 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#9496 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#9472_stored#9478, #G_T#9472, #G_stored#9475, #frontier#9459, #frontier_alt#9482, #frontier_in_dense#9485, #init_arg#9495, #init_arg#9496, G, frontier, level, level_idx, nonempty, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v8 = Finch.Scalar{0, Int64}(0)
        v9 = Finch.Scalar{false, Bool}(false)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v11 = Finch.Scalar{false, Bool}(false)
        v12 = Finch.Scalar{0, Int64}(0)
        v13 = Finch.Scalar{0, Int64}(0)
    Finch.@finch_kernel function kernel_5626784b1d2e4587ac1993a198dfcb16_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v11[] := false
        v12[] := finch_size(v0,0)
        v13[] := finch_size(v0,1)
        return v1,v2,v3,v0,v4,v11,v12,v13,v5,v6,v7,v8,v9,v10
    end
end)

function kernel_5626784b1d2e4587ac1993a198dfcb16(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13)
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{false, Bool}(glam_scalar_value(v9))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_results = kernel_5626784b1d2e4587ac1993a198dfcb16_scalars(v0, glam_s_v1, v2, glam_s_v3, v4, v5, v6, v7, glam_s_v8, glam_s_v9, v10, glam_s_v11, glam_s_v12, glam_s_v13)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    return map(x -> x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v3 ? v3 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 5
# arguments: ##G_T#9472_stored#9478 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#9459_alt#9494 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#9472 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#9475 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#9459 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#9482 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#9485 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#9459_in_dense#9497 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#9472_stored#9478, ##frontier#9459_alt#9494, ##frontier#9459_in_dense#9497, #G_T#9472, #G_stored#9475, #frontier#9459, #frontier_alt#9482, #frontier_in_dense#9485, G, frontier, level, level_idx, nonempty, unvisited
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v6 = Finch.Scalar{false, Bool}(false)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = Finch.Scalar{false, Bool}(false)
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v13 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_bd051d08bdc04c539dc7b63fb71491ac_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v13[] := false
        return v0,v1,v13,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12
    end
end)

function kernel_bd051d08bdc04c539dc7b63fb71491ac(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_s_v13 = Finch.Scalar{false, Bool}(glam_scalar_value(v13))
    glam_results = kernel_bd051d08bdc04c539dc7b63fb71491ac_scalars(glam_s_v0, v1, v2, glam_s_v3, v4, v5, glam_s_v6, v7, v8, v9, glam_s_v10, glam_s_v11, v12, glam_s_v13)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v13, glam_s_v13)
    return map(x -> x === glam_s_v13 ? v13 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v6 ? v6 : x === glam_s_v3 ? v3 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 6
# arguments: level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), #frontier_alt#9482 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#9472_stored#9478 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9472_stored#9506 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9472_stored#9522 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#9459_alt#9494 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#9472 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#9475 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9500 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9514 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#9459 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_nnz_count#9476 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_nnz_delta#9713 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#9472_stored#9478, ##G_T#9472_stored#9506, ##G_T#9472_stored#9522, ##frontier#9459_alt#9494, #G_T#9472, #G_stored#9475, #G_stored#9500, #G_stored#9514, #frontier#9459, #frontier_alt#9482, G, frontier, level, level_idx, unvisited, #unvisited_nnz_count#9476
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v2 = Finch.Scalar{0, Int64}(0)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Scalar{0, Int64}(0)
        v16 = Finch.Scalar{0, Int64}(0)
        v17 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_cc921f36b5ec466fabac9174f5180852_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v16 .= 0
        for v33 = 1:v17
            for v34 = 1:v18
                let v35 = v1[v34,v33]
                    v0[v34,v33] |= (v35 * v2[])
                    v16[] += Finch.and(v3[v34,v33],v35)
                end
            end
        end
        v15[] += -(v16[])
        for v36 = 1:v17
            for v37 = 1:v18
                v3[v37,v36] &= !(v1[v37,v36])
            end
        end
        return v4,v5,v6,v7,v8,v9,v10,v11,v12,v1,v13,v14,v0,v2,v3,v15
    end
end)

function kernel_cc921f36b5ec466fabac9174f5180852(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18)
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v15 = Finch.Scalar{0, Int64}(glam_scalar_value(v15))
    glam_s_v16 = Finch.Scalar{0, Int64}(glam_scalar_value(v16))
    glam_results = kernel_cc921f36b5ec466fabac9174f5180852_scalars(v0, v1, glam_s_v2, v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, v12, v13, v14, glam_s_v15, glam_s_v16, v17, v18)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v16, glam_s_v16)
    return map(x -> x === glam_s_v16 ? v16 : x === glam_s_v15 ? v15 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 7
# arguments: #frontier_stored#9473 :: FiberTensorFType(ElementLevelFType(fv=0.0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_stored#9474 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#9475 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#9477 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#9472 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_T#9472_stored#9478 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#9482 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#9472_stored#9506 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9472_stored#9522 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#9459_alt#9494 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_stored#9500 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9514 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#9459 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_cost#9479 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#9480 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#9481 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#9472_stored#9478, ##G_T#9472_stored#9506, ##G_T#9472_stored#9522, ##frontier#9459_alt#9494, #G_T#9472, #G_stored#9475, #G_stored#9500, #G_stored#9514, #frontier#9459, #frontier_alt#9482, #push_pull_condition#9481, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v17 = Finch.Scalar{0, Int64}(0)
        v18 = Finch.Scalar{0.0, Float64}(0.0)
        v19 = Finch.Scalar{0.0, Float64}(0.0)
        v20 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_e06bdcaed9b14d9baff9c15a382d4913_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v18[] := ((max(min(v0[],finch_size(v1,0)),1) * max(min(v2[],finch_size(v3,0)),1)) * max(min(v4[],v5[]),1))
        v19[] := ((max(min(v0[],finch_size(v1,0)),1) * max(min(finch_size(v6,0),v5[]),1)) * max(min(min(v2[],v7[]),(finch_size(v8,1) / max(max(v2[],v7[]),1))),1))
        v20[] := (v18[] <= v19[])
        return v7,v9,v10,v11,v6,v4,v12,v13,v14,v8,v20,v3,v15,v16,v17,v1
    end
end)

function kernel_e06bdcaed9b14d9baff9c15a382d4913(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v17 = Finch.Scalar{0, Int64}(glam_scalar_value(v17))
    glam_s_v18 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v18))
    glam_s_v19 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v19))
    glam_s_v20 = Finch.Scalar{false, Bool}(glam_scalar_value(v20))
    glam_results = kernel_e06bdcaed9b14d9baff9c15a382d4913_scalars(glam_s_v0, v1, glam_s_v2, v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, v11, glam_s_v12, glam_s_v13, v14, v15, v16, glam_s_v17, glam_s_v18, glam_s_v19, glam_s_v20)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v17, glam_s_v17)
    glam_scalar_store!(v18, glam_s_v18)
    glam_scalar_store!(v19, glam_s_v19)
    glam_scalar_store!(v20, glam_s_v20)
    return map(x -> x === glam_s_v20 ? v20 : x === glam_s_v19 ? v19 : x === glam_s_v18 ? v18 : x === glam_s_v17 ? v17 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v7 ? v7 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v2 ? v2 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 8
# arguments: #frontier_alt#9482 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#9500 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#9459_alt#9494 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#9472_stored#9478 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9472_stored#9506 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9472_stored#9522 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#9472 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#9475 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9514 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#9459 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#9459_est#9501 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#9459_use_dense#9499 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#9472_stored#9478, ##G_T#9472_stored#9506, ##G_T#9472_stored#9522, ##frontier#9459_alt#9494, ##frontier#9459_use_dense#9499, #G_T#9472, #G_stored#9475, #G_stored#9500, #G_stored#9514, #frontier#9459, #frontier_alt#9482, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v14 = Finch.Scalar{0, Int64}(0)
        v15 = Finch.Scalar{0.0, Float64}(0.0)
        v16 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_112b8a6e8aab4e77b03d4290e166ed7d_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v15[] := min(((max(min(finch_size(v0,0),finch_size(v1,0)),1) * max(min(finch_size(v0,1),finch_size(v2,0)),1)) * max(min(v3[],finch_size(v1,1)),1)),(finch_size(v4,0) * finch_size(v4,1)))
        v16[] := (v15[] > (0.04 * (finch_size(v4,0) * finch_size(v4,1))))
        return v5,v6,v7,v4,v16,v8,v9,v3,v10,v11,v0,v2,v12,v13,v14,v1
    end
end)

function kernel_112b8a6e8aab4e77b03d4290e166ed7d(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v14 = Finch.Scalar{0, Int64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v15))
    glam_s_v16 = Finch.Scalar{false, Bool}(glam_scalar_value(v16))
    glam_results = kernel_112b8a6e8aab4e77b03d4290e166ed7d_scalars(v0, v1, v2, glam_s_v3, v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, v11, v12, v13, glam_s_v14, glam_s_v15, glam_s_v16)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v16, glam_s_v16)
    return map(x -> x === glam_s_v16 ? v16 : x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 9
# arguments: #frontier_alt#9482 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#9472_stored#9478 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9472_stored#9506 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9472_stored#9522 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#9472 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#9475 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9500 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9514 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#9459 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#9459_alt#9494 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ###frontier#9459_alt#9494_nnz_count#9498 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#9472_stored#9478, ##G_T#9472_stored#9506, ##G_T#9472_stored#9522, ##frontier#9459_alt#9494, #G_T#9472, #G_stored#9475, #G_stored#9500, #G_stored#9514, #frontier#9459, #frontier_alt#9482, G, frontier, level, level_idx, unvisited, ###frontier#9459_alt#9494_nnz_count#9498
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v15 = Finch.Scalar{0, Int64}(0)
        v16 = 1
        v17 = 1
        v19 = 1
    Finch.@finch_kernel function kernel_318f609e8f0f4ad2a54cfd74e9d64174_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v19)
        v14 .= false
        for v32 = 1:v16
            for v33 = 1:v17
                let v34 = v0[v33,v32]
                    if !isequal(v34,false)
                        for v35 = 1:v19
                            v14[v35,v32] |= Finch.and(Finch.and(v34,v1[v35,v33]),v2[v35,v32])
                        end
                    end
                end
            end
        end
        v15 .= 0
        for v36 = 1:v16
            for v37 = 1:v19
                v15[] += !isequal(v14[v37,v36],false)
            end
        end
        return v3,v4,v5,v14,v6,v7,v8,v9,v10,v0,v1,v11,v12,v13,v2,v15
    end
end)

function kernel_318f609e8f0f4ad2a54cfd74e9d64174(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v19)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_s_v15 = Finch.Scalar{0, Int64}(glam_scalar_value(v15))
    glam_results = kernel_318f609e8f0f4ad2a54cfd74e9d64174_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, glam_s_v8, glam_s_v9, v10, v11, v12, glam_s_v13, v14, glam_s_v15, v16, v17, v19)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v15, glam_s_v15)
    return map(x -> x === glam_s_v15 ? v15 : x === glam_s_v13 ? v13 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 10
# arguments: ###frontier#9459_alt#9494_stored#9502 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#9459_alt#9494_stored#9503 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#9459_alt#9494 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#9472_stored#9478 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9472_stored#9506 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9472_stored#9522 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#9472 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#9475 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9500 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9514 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#9459 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#9482 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#9459_use_dense#9499 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#9459_to_sparse#9504 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#9472_stored#9478, ##G_T#9472_stored#9506, ##G_T#9472_stored#9522, ##frontier#9459_alt#9494, ##frontier#9459_to_sparse#9504, ##frontier#9459_use_dense#9499, #G_T#9472, #G_stored#9475, #G_stored#9500, #G_stored#9514, #frontier#9459, #frontier_alt#9482, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v15 = Finch.Scalar{0, Int64}(0)
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v17 = Finch.Scalar{false, Bool}(false)
        v18 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_cc266590afbd405fa40ea9dc08e12475_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v17[] := ((v0[] * v1[]) > (0.04 * (finch_size(v2,0) * finch_size(v2,1))))
        v18 .= false
        v18[] <<Finch.initwrite(false)>>= !(v17[])
        return v3,v4,v5,v2,v18,v17,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16
    end
end)

function kernel_cc266590afbd405fa40ea9dc08e12475(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v15 = Finch.Scalar{0, Int64}(glam_scalar_value(v15))
    glam_s_v17 = Finch.Scalar{false, Bool}(glam_scalar_value(v17))
    glam_s_v18 = Finch.Scalar{false, Bool}(glam_scalar_value(v18))
    glam_results = kernel_cc266590afbd405fa40ea9dc08e12475_scalars(glam_s_v0, glam_s_v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, glam_s_v8, glam_s_v9, v10, v11, v12, v13, v14, glam_s_v15, v16, glam_s_v17, glam_s_v18)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v17, glam_s_v17)
    glam_scalar_store!(v18, glam_s_v18)
    return map(x -> x === glam_s_v18 ? v18 : x === glam_s_v17 ? v17 : x === glam_s_v15 ? v15 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 11
# arguments: ##frontier#9459_alt#9494 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#9472_stored#9478 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9472_stored#9506 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9472_stored#9522 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#9459_use_dense#9499 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#9472 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#9475 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9500 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9514 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#9482 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier#9459 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#9472_stored#9478, ##G_T#9472_stored#9506, ##G_T#9472_stored#9522, ##frontier#9459_alt#9494, ##frontier#9459_use_dense#9499, #G_T#9472, #G_stored#9475, #G_stored#9500, #G_stored#9514, #frontier#9459, #frontier_alt#9482, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{false, Bool}(false)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = 1
        v17 = 1
    Finch.@finch_kernel function kernel_1575c43a7d1344a0a3b62f58ccb8ed06_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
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

function kernel_1575c43a7d1344a0a3b62f58ccb8ed06(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17)
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_results = kernel_1575c43a7d1344a0a3b62f58ccb8ed06_scalars(v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, v5, glam_s_v6, glam_s_v7, glam_s_v8, v9, v10, v11, v12, glam_s_v13, v14, v15, v16, v17)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v13, glam_s_v13)
    return map(x -> x === glam_s_v13 ? v13 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 12
# arguments: #frontier_alt#9482 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#9472_stored#9478 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9472_stored#9506 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9472_stored#9522 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#9459_alt#9494 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#9459_use_dense#9499 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#9472 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#9475 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9500 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9514 :: FiberTensorFType(ElementLevelFType(fv=0.0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier#9459 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#9472_stored#9478, ##G_T#9472_stored#9506, ##G_T#9472_stored#9522, ##frontier#9459_alt#9494, ##frontier#9459_use_dense#9499, #G_T#9472, #G_stored#9475, #G_stored#9500, #G_stored#9514, #frontier#9459, #frontier_alt#9482, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v7 = Finch.Scalar{false, Bool}(false)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v14 = Finch.Scalar{0, Int64}(0)
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = 1
        v17 = 1
        v19 = 1
    Finch.@finch_kernel function kernel_45121531747b446ca4ab15218c03d9e3_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v19)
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

function kernel_45121531747b446ca4ab15218c03d9e3(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v19)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{false, Bool}(glam_scalar_value(v7))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v14 = Finch.Scalar{0, Int64}(glam_scalar_value(v14))
    glam_results = kernel_45121531747b446ca4ab15218c03d9e3_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, v12, v13, glam_s_v14, v15, v16, v17, v19)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v14, glam_s_v14)
    return map(x -> x === glam_s_v14 ? v14 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v7 ? v7 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 13
# arguments: ##frontier#9459_use_dense#9499 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#9472_stored#9478 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9472_stored#9506 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9472_stored#9522 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#9459_alt#9494 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#9472 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#9475 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9500 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9514 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#9459 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#9482 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#9459_in_dense#9497 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#9472_stored#9478, ##G_T#9472_stored#9506, ##G_T#9472_stored#9522, ##frontier#9459_alt#9494, ##frontier#9459_in_dense#9497, #G_T#9472, #G_stored#9475, #G_stored#9500, #G_stored#9514, #frontier#9459, #frontier_alt#9482, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Scalar{false, Bool}(false)
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v14 = Finch.Scalar{0, Int64}(0)
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v16 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_ce4ccabf26cb48e9a3f23dc5c2997c9f_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v16,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

function kernel_ce4ccabf26cb48e9a3f23dc5c2997c9f(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v14 = Finch.Scalar{0, Int64}(glam_scalar_value(v14))
    glam_s_v16 = Finch.Scalar{false, Bool}(glam_scalar_value(v16))
    glam_results = kernel_ce4ccabf26cb48e9a3f23dc5c2997c9f_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, v4, v5, glam_s_v6, glam_s_v7, glam_s_v8, v9, v10, v11, v12, v13, glam_s_v14, v15, glam_s_v16)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v16, glam_s_v16)
    return map(x -> x === glam_s_v16 ? v16 : x === glam_s_v14 ? v14 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 14
# arguments: #frontier_alt#9482 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#9472 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_T#9472_stored#9506 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#9459_alt#9494 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#9472_stored#9478 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9472_stored#9522 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9475 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9500 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9514 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#9459 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#9459_est#9507 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#9459_use_dense#9505 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#9472_stored#9478, ##G_T#9472_stored#9506, ##G_T#9472_stored#9522, ##frontier#9459_alt#9494, ##frontier#9459_use_dense#9505, #G_T#9472, #G_stored#9475, #G_stored#9500, #G_stored#9514, #frontier#9459, #frontier_alt#9482, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v14 = Finch.Scalar{0, Int64}(0)
        v15 = Finch.Scalar{0.0, Float64}(0.0)
        v16 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_8659b18aec1f4e388d50d9566449e974_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v15[] := min(((max(min(finch_size(v0,0),finch_size(v1,0)),1) * max(min(finch_size(v2,0),finch_size(v1,1)),1)) * max(min(min(finch_size(v0,1),v3[]),(finch_size(v0,1) / max(max(finch_size(v0,1),v3[]),1))),1)),(finch_size(v4,0) * finch_size(v4,1)))
        v16[] := (v15[] > (0.04 * (finch_size(v4,0) * finch_size(v4,1))))
        return v5,v3,v6,v4,v16,v2,v7,v8,v9,v10,v0,v11,v12,v13,v14,v1
    end
end)

function kernel_8659b18aec1f4e388d50d9566449e974(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v14 = Finch.Scalar{0, Int64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v15))
    glam_s_v16 = Finch.Scalar{false, Bool}(glam_scalar_value(v16))
    glam_results = kernel_8659b18aec1f4e388d50d9566449e974_scalars(v0, v1, v2, glam_s_v3, v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, v10, v11, v12, v13, glam_s_v14, glam_s_v15, glam_s_v16)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v16, glam_s_v16)
    return map(x -> x === glam_s_v16 ? v16 : x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 15
# arguments: #frontier_alt#9482 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#9472 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#9472_stored#9478 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9472_stored#9506 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9472_stored#9522 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9475 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9500 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9514 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#9459 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#9459_alt#9494 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ###frontier#9459_alt#9494_nnz_count#9498 :: FiberTensorFType(ElementLevelFType(fv=0)), #short_circuit#10243 :: ShortCircuitScalarFType(_fill_value=StaticFill(False), _element_type=finch.bool)
# produces: ##G_T#9472_stored#9478, ##G_T#9472_stored#9506, ##G_T#9472_stored#9522, ##frontier#9459_alt#9494, #G_T#9472, #G_stored#9475, #G_stored#9500, #G_stored#9514, #frontier#9459, #frontier_alt#9482, G, frontier, level, level_idx, unvisited, ###frontier#9459_alt#9494_nnz_count#9498
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v15 = Finch.Scalar{0, Int64}(0)
        v16 = Finch.ShortCircuitScalar{false, Bool}()
        v17 = 1
        v18 = 1
        v19 = 1
    Finch.@finch_kernel function kernel_93f5d6a3def949e0b3acaa3cc76e2152_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v14 .= false
        v15 .= 0
        for v33 = 1:v17
            for v34 = 1:v19
                let v35 = v2[v34,v33]
                    if !isequal(v35,false)
                        v16 .= false
                        for v36 = 1:v18
                            v16[] |= Finch.and(Finch.and(v0[v36,v33],v1[v36,v34]),v35)
                        end
                        v14[v34,v33] |= v16[]
                        v15[] += !isequal(v16[],false)
                    end
                end
            end
        end
        return v3,v4,v5,v14,v1,v6,v7,v8,v9,v0,v10,v11,v12,v13,v2,v15
    end
end)

function kernel_93f5d6a3def949e0b3acaa3cc76e2152(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_s_v15 = Finch.Scalar{0, Int64}(glam_scalar_value(v15))
    glam_results = kernel_93f5d6a3def949e0b3acaa3cc76e2152_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, v9, v10, v11, v12, glam_s_v13, v14, glam_s_v15, v16, v17, v18, v19)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v15, glam_s_v15)
    return map(x -> x === glam_s_v15 ? v15 : x === glam_s_v13 ? v13 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 16
# arguments: ###frontier#9459_alt#9494_stored#9508 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#9459_alt#9494_stored#9509 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#9459_alt#9494 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#9472_stored#9478 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9472_stored#9506 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9472_stored#9522 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#9472 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#9475 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9500 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9514 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#9459 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#9482 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#9459_use_dense#9505 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#9459_to_sparse#9510 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#9472_stored#9478, ##G_T#9472_stored#9506, ##G_T#9472_stored#9522, ##frontier#9459_alt#9494, ##frontier#9459_to_sparse#9510, ##frontier#9459_use_dense#9505, #G_T#9472, #G_stored#9475, #G_stored#9500, #G_stored#9514, #frontier#9459, #frontier_alt#9482, G, frontier, level, level_idx, unvisited
# reuses kernel_cc266590afbd405fa40ea9dc08e12475

# block kernel 17
# arguments: ##frontier#9459_alt#9494 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#9472_stored#9478 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9472_stored#9506 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9472_stored#9522 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#9459_use_dense#9505 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#9472 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#9475 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9500 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9514 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#9482 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier#9459 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#9472_stored#9478, ##G_T#9472_stored#9506, ##G_T#9472_stored#9522, ##frontier#9459_alt#9494, ##frontier#9459_use_dense#9505, #G_T#9472, #G_stored#9475, #G_stored#9500, #G_stored#9514, #frontier#9459, #frontier_alt#9482, G, frontier, level, level_idx, unvisited
# reuses kernel_1575c43a7d1344a0a3b62f58ccb8ed06

# block kernel 18
# arguments: #frontier_alt#9482 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#9472 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#9472_stored#9478 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9472_stored#9506 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9472_stored#9522 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#9459_alt#9494 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#9459_use_dense#9505 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#9475 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9500 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9514 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier#9459 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #short_circuit#10297 :: ShortCircuitScalarFType(_fill_value=StaticFill(False), _element_type=finch.bool)
# produces: ##G_T#9472_stored#9478, ##G_T#9472_stored#9506, ##G_T#9472_stored#9522, ##frontier#9459_alt#9494, ##frontier#9459_use_dense#9505, #G_T#9472, #G_stored#9475, #G_stored#9500, #G_stored#9514, #frontier#9459, #frontier_alt#9482, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v7 = Finch.Scalar{false, Bool}(false)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v14 = Finch.Scalar{0, Int64}(0)
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.ShortCircuitScalar{false, Bool}()
        v17 = 1
        v18 = 1
        v19 = 1
    Finch.@finch_kernel function kernel_45eb292ff6784a189a25e784a7936280_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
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

function kernel_45eb292ff6784a189a25e784a7936280(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{false, Bool}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v14 = Finch.Scalar{0, Int64}(glam_scalar_value(v14))
    glam_results = kernel_45eb292ff6784a189a25e784a7936280_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10, v11, v12, v13, glam_s_v14, v15, v16, v17, v18, v19)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v14, glam_s_v14)
    return map(x -> x === glam_s_v14 ? v14 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 19
# arguments: ##frontier#9459_use_dense#9505 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#9472_stored#9478 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9472_stored#9506 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9472_stored#9522 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#9459_alt#9494 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#9472 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#9475 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9500 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9514 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#9459 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#9482 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#9459_in_dense#9497 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#9472_stored#9478, ##G_T#9472_stored#9506, ##G_T#9472_stored#9522, ##frontier#9459_alt#9494, ##frontier#9459_in_dense#9497, #G_T#9472, #G_stored#9475, #G_stored#9500, #G_stored#9514, #frontier#9459, #frontier_alt#9482, G, frontier, level, level_idx, unvisited
# reuses kernel_ce4ccabf26cb48e9a3f23dc5c2997c9f

# block kernel 20
# arguments: level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#9472_stored#9478 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9472_stored#9506 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9472_stored#9522 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#9459_alt#9494 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#9472 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#9475 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9500 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9514 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#9459 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#9482 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_nnz_count#9476 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_nnz_delta#9770 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#9472_stored#9478, ##G_T#9472_stored#9506, ##G_T#9472_stored#9522, ##frontier#9459_alt#9494, #G_T#9472, #G_stored#9475, #G_stored#9500, #G_stored#9514, #frontier#9459, #frontier_alt#9482, G, frontier, level, level_idx, unvisited, #unvisited_nnz_count#9476
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Scalar{0, Int64}(0)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Scalar{0, Int64}(0)
        v16 = Finch.Scalar{0, Int64}(0)
        v17 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_cc73b1b1fad4490ab31ece78999d9252_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v16 .= 0
        for v33 = 1:v17
            for v34 = 1:v18
                let v35 = v1[v34,v33]
                    v0[v34,v33] |= (v35 * v2[])
                    v16[] += Finch.and(v3[v34,v33],v35)
                end
            end
        end
        v15[] += -(v16[])
        for v36 = 1:v17
            for v37 = 1:v18
                v3[v37,v36] &= !(v1[v37,v36])
            end
        end
        return v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v1,v0,v2,v3,v15
    end
end)

function kernel_cc73b1b1fad4490ab31ece78999d9252(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18)
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v15 = Finch.Scalar{0, Int64}(glam_scalar_value(v15))
    glam_s_v16 = Finch.Scalar{0, Int64}(glam_scalar_value(v16))
    glam_results = kernel_cc73b1b1fad4490ab31ece78999d9252_scalars(v0, v1, glam_s_v2, v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, v12, v13, v14, glam_s_v15, glam_s_v16, v17, v18)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v16, glam_s_v16)
    return map(x -> x === glam_s_v16 ? v16 : x === glam_s_v15 ? v15 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 21
# arguments: #frontier_stored#9473 :: FiberTensorFType(ElementLevelFType(fv=0.0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_stored#9474 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#9475 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#9477 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#9472 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_T#9472_stored#9478 :: FiberTensorFType(ElementLevelFType(fv=0.0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#9472_stored#9506 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9472_stored#9522 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#9459_alt#9494 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_stored#9500 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9514 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#9459 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#9482 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_cost#9479 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#9480 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#9481 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#9472_stored#9478, ##G_T#9472_stored#9506, ##G_T#9472_stored#9522, ##frontier#9459_alt#9494, #G_T#9472, #G_stored#9475, #G_stored#9500, #G_stored#9514, #frontier#9459, #frontier_alt#9482, #push_pull_condition#9481, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v17 = Finch.Scalar{0, Int64}(0)
        v18 = Finch.Scalar{0.0, Float64}(0.0)
        v19 = Finch.Scalar{0.0, Float64}(0.0)
        v20 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_92f21961d6e84e8c8f5fe9792a942d59_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v18[] := ((max(min(v0[],finch_size(v1,0)),1) * max(min(v2[],finch_size(v3,0)),1)) * max(min(v4[],v5[]),1))
        v19[] := ((max(min(v0[],finch_size(v1,0)),1) * max(min(finch_size(v6,0),v5[]),1)) * max(min(min(v2[],v7[]),(finch_size(v8,1) / max(max(v2[],v7[]),1))),1))
        v20[] := (v18[] <= v19[])
        return v7,v9,v10,v11,v6,v4,v12,v13,v14,v15,v20,v3,v8,v16,v17,v1
    end
end)

function kernel_92f21961d6e84e8c8f5fe9792a942d59(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v17 = Finch.Scalar{0, Int64}(glam_scalar_value(v17))
    glam_s_v18 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v18))
    glam_s_v19 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v19))
    glam_s_v20 = Finch.Scalar{false, Bool}(glam_scalar_value(v20))
    glam_results = kernel_92f21961d6e84e8c8f5fe9792a942d59_scalars(glam_s_v0, v1, glam_s_v2, v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, v11, glam_s_v12, glam_s_v13, v14, v15, v16, glam_s_v17, glam_s_v18, glam_s_v19, glam_s_v20)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v17, glam_s_v17)
    glam_scalar_store!(v18, glam_s_v18)
    glam_scalar_store!(v19, glam_s_v19)
    glam_scalar_store!(v20, glam_s_v20)
    return map(x -> x === glam_s_v20 ? v20 : x === glam_s_v19 ? v19 : x === glam_s_v18 ? v18 : x === glam_s_v17 ? v17 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v7 ? v7 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v2 ? v2 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 22
# arguments: #frontier_stored#9512 :: FiberTensorFType(ElementLevelFType(fv=0.0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_stored#9513 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#9514 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#9459_alt#9494 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#9472_stored#9478 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9472_stored#9506 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9472_stored#9522 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#9472 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#9475 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9500 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#9459 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#9482 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#9459_est#9515 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#9459_use_dense#9511 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#9472_stored#9478, ##G_T#9472_stored#9506, ##G_T#9472_stored#9522, ##frontier#9459_alt#9494, ##frontier#9459_use_dense#9511, #G_T#9472, #G_stored#9475, #G_stored#9500, #G_stored#9514, #frontier#9459, #frontier_alt#9482, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v16 = Finch.Scalar{0, Int64}(0)
        v17 = Finch.Scalar{0.0, Float64}(0.0)
        v18 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_6615f81f7aa44cf3ae48df48b6f8d9e9_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v17[] := min(((max(min(v0[],finch_size(v1,0)),1) * max(min(v2[],finch_size(v3,0)),1)) * max(min(v4[],finch_size(v1,1)),1)),(finch_size(v5,0) * finch_size(v5,1)))
        v18[] := (v17[] > (0.04 * (finch_size(v5,0) * finch_size(v5,1))))
        return v6,v7,v8,v5,v18,v9,v10,v11,v4,v12,v13,v3,v14,v15,v16,v1
    end
end)

function kernel_6615f81f7aa44cf3ae48df48b6f8d9e9(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v16 = Finch.Scalar{0, Int64}(glam_scalar_value(v16))
    glam_s_v17 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v17))
    glam_s_v18 = Finch.Scalar{false, Bool}(glam_scalar_value(v18))
    glam_results = kernel_6615f81f7aa44cf3ae48df48b6f8d9e9_scalars(glam_s_v0, v1, glam_s_v2, v3, glam_s_v4, v5, glam_s_v6, glam_s_v7, glam_s_v8, v9, glam_s_v10, glam_s_v11, v12, v13, v14, v15, glam_s_v16, glam_s_v17, glam_s_v18)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v16, glam_s_v16)
    glam_scalar_store!(v17, glam_s_v17)
    glam_scalar_store!(v18, glam_s_v18)
    return map(x -> x === glam_s_v18 ? v18 : x === glam_s_v17 ? v17 : x === glam_s_v16 ? v16 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v4 ? v4 : x === glam_s_v2 ? v2 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 23
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#9472_stored#9478 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9472_stored#9506 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9472_stored#9522 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#9472 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#9475 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9500 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9514 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#9459 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#9482 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#9459_alt#9494 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ###frontier#9459_alt#9494_nnz_count#9498 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#9472_stored#9478, ##G_T#9472_stored#9506, ##G_T#9472_stored#9522, ##frontier#9459_alt#9494, #G_T#9472, #G_stored#9475, #G_stored#9500, #G_stored#9514, #frontier#9459, #frontier_alt#9482, G, frontier, level, level_idx, unvisited, ###frontier#9459_alt#9494_nnz_count#9498
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v15 = Finch.Scalar{0, Int64}(0)
        v16 = 1
        v17 = 1
        v19 = 1
    Finch.@finch_kernel function kernel_921469e9907e4dc7a00c554c1d7e42be_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v19)
        v14 .= false
        for v32 = 1:v16
            for v33 = 1:v17
                let v34 = v0[v33,v32]
                    if !isequal(v34,false)
                        for v35 = 1:v19
                            v14[v35,v32] |= Finch.and(Finch.and(v34,v1[v35,v33]),v2[v35,v32])
                        end
                    end
                end
            end
        end
        v15 .= 0
        for v36 = 1:v16
            for v37 = 1:v19
                v15[] += !isequal(v14[v37,v36],false)
            end
        end
        return v3,v4,v5,v14,v6,v7,v8,v9,v10,v11,v1,v0,v12,v13,v2,v15
    end
end)

function kernel_921469e9907e4dc7a00c554c1d7e42be(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v19)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_s_v15 = Finch.Scalar{0, Int64}(glam_scalar_value(v15))
    glam_results = kernel_921469e9907e4dc7a00c554c1d7e42be_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, glam_s_v8, glam_s_v9, v10, v11, v12, glam_s_v13, v14, glam_s_v15, v16, v17, v19)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v15, glam_s_v15)
    return map(x -> x === glam_s_v15 ? v15 : x === glam_s_v13 ? v13 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 24
# arguments: ###frontier#9459_alt#9494_stored#9516 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#9459_alt#9494_stored#9517 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#9459_alt#9494 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#9472_stored#9478 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9472_stored#9506 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9472_stored#9522 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#9472 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#9475 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9500 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9514 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#9459 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#9482 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#9459_use_dense#9511 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#9459_to_sparse#9518 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#9472_stored#9478, ##G_T#9472_stored#9506, ##G_T#9472_stored#9522, ##frontier#9459_alt#9494, ##frontier#9459_to_sparse#9518, ##frontier#9459_use_dense#9511, #G_T#9472, #G_stored#9475, #G_stored#9500, #G_stored#9514, #frontier#9459, #frontier_alt#9482, G, frontier, level, level_idx, unvisited
# reuses kernel_cc266590afbd405fa40ea9dc08e12475

# block kernel 25
# arguments: ##frontier#9459_alt#9494 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#9472_stored#9478 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9472_stored#9506 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9472_stored#9522 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#9459_use_dense#9511 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#9472 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#9475 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9500 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9514 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#9482 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier#9459 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#9472_stored#9478, ##G_T#9472_stored#9506, ##G_T#9472_stored#9522, ##frontier#9459_alt#9494, ##frontier#9459_use_dense#9511, #G_T#9472, #G_stored#9475, #G_stored#9500, #G_stored#9514, #frontier#9459, #frontier_alt#9482, G, frontier, level, level_idx, unvisited
# reuses kernel_1575c43a7d1344a0a3b62f58ccb8ed06

# block kernel 26
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#9472_stored#9478 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9472_stored#9506 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9472_stored#9522 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#9459_alt#9494 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#9459_use_dense#9511 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#9472 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#9475 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9500 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9514 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#9482 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier#9459 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#9472_stored#9478, ##G_T#9472_stored#9506, ##G_T#9472_stored#9522, ##frontier#9459_alt#9494, ##frontier#9459_use_dense#9511, #G_T#9472, #G_stored#9475, #G_stored#9500, #G_stored#9514, #frontier#9459, #frontier_alt#9482, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v7 = Finch.Scalar{false, Bool}(false)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v14 = Finch.Scalar{0, Int64}(0)
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = 1
        v17 = 1
        v19 = 1
    Finch.@finch_kernel function kernel_5a4e3b7124814168acbfadccb2c5098e_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v19)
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

function kernel_5a4e3b7124814168acbfadccb2c5098e(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v19)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{false, Bool}(glam_scalar_value(v7))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v14 = Finch.Scalar{0, Int64}(glam_scalar_value(v14))
    glam_results = kernel_5a4e3b7124814168acbfadccb2c5098e_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, v12, v13, glam_s_v14, v15, v16, v17, v19)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v14, glam_s_v14)
    return map(x -> x === glam_s_v14 ? v14 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v7 ? v7 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 27
# arguments: ##frontier#9459_use_dense#9511 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#9472_stored#9478 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9472_stored#9506 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9472_stored#9522 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#9459_alt#9494 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#9472 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#9475 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9500 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9514 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#9459 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#9482 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#9459_in_dense#9497 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#9472_stored#9478, ##G_T#9472_stored#9506, ##G_T#9472_stored#9522, ##frontier#9459_alt#9494, ##frontier#9459_in_dense#9497, #G_T#9472, #G_stored#9475, #G_stored#9500, #G_stored#9514, #frontier#9459, #frontier_alt#9482, G, frontier, level, level_idx, unvisited
# reuses kernel_ce4ccabf26cb48e9a3f23dc5c2997c9f

# block kernel 28
# arguments: #frontier_stored#9520 :: FiberTensorFType(ElementLevelFType(fv=0.0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#9472 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #frontier_stored#9521 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9472_stored#9522 :: FiberTensorFType(ElementLevelFType(fv=0.0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#9459_alt#9494 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#9472_stored#9478 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9472_stored#9506 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9475 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9500 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9514 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#9459 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#9482 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#9459_est#9523 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#9459_use_dense#9519 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#9472_stored#9478, ##G_T#9472_stored#9506, ##G_T#9472_stored#9522, ##frontier#9459_alt#9494, ##frontier#9459_use_dense#9519, #G_T#9472, #G_stored#9475, #G_stored#9500, #G_stored#9514, #frontier#9459, #frontier_alt#9482, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v16 = Finch.Scalar{0, Int64}(0)
        v17 = Finch.Scalar{0.0, Float64}(0.0)
        v18 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_37746134af744e8fb1975d8392d5c57f_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v17[] := min(((max(min(v0[],finch_size(v1,0)),1) * max(min(finch_size(v2,0),finch_size(v1,1)),1)) * max(min(min(v3[],v4[]),(finch_size(v5,1) / max(max(v3[],v4[]),1))),1)),(finch_size(v6,0) * finch_size(v6,1)))
        v18[] := (v17[] > (0.04 * (finch_size(v6,0) * finch_size(v6,1))))
        return v7,v8,v4,v6,v18,v2,v9,v10,v11,v12,v13,v14,v5,v15,v16,v1
    end
end)

function kernel_37746134af744e8fb1975d8392d5c57f(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v16 = Finch.Scalar{0, Int64}(glam_scalar_value(v16))
    glam_s_v17 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v17))
    glam_s_v18 = Finch.Scalar{false, Bool}(glam_scalar_value(v18))
    glam_results = kernel_37746134af744e8fb1975d8392d5c57f_scalars(glam_s_v0, v1, v2, glam_s_v3, glam_s_v4, v5, v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, v12, v13, v14, v15, glam_s_v16, glam_s_v17, glam_s_v18)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v16, glam_s_v16)
    glam_scalar_store!(v17, glam_s_v17)
    glam_scalar_store!(v18, glam_s_v18)
    return map(x -> x === glam_s_v18 ? v18 : x === glam_s_v17 ? v17 : x === glam_s_v16 ? v16 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 29
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #G_T#9472 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#9472_stored#9478 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9472_stored#9506 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9472_stored#9522 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9475 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9500 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9514 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#9459 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#9482 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#9459_alt#9494 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ###frontier#9459_alt#9494_nnz_count#9498 :: FiberTensorFType(ElementLevelFType(fv=0)), #short_circuit#10929 :: ShortCircuitScalarFType(_fill_value=StaticFill(False), _element_type=finch.bool)
# produces: ##G_T#9472_stored#9478, ##G_T#9472_stored#9506, ##G_T#9472_stored#9522, ##frontier#9459_alt#9494, #G_T#9472, #G_stored#9475, #G_stored#9500, #G_stored#9514, #frontier#9459, #frontier_alt#9482, G, frontier, level, level_idx, unvisited, ###frontier#9459_alt#9494_nnz_count#9498
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v15 = Finch.Scalar{0, Int64}(0)
        v16 = Finch.ShortCircuitScalar{false, Bool}()
        v17 = 1
        v18 = 1
        v19 = 1
    Finch.@finch_kernel function kernel_3b94f86275814f00826771d0a10d27ce_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v14 .= false
        v15 .= 0
        for v33 = 1:v17
            for v34 = 1:v19
                let v35 = v2[v34,v33]
                    if !isequal(v35,false)
                        v16 .= false
                        for v36 = 1:v18
                            v16[] |= Finch.and(Finch.and(v0[Finch.follow(v36),v33],v1[v36,v34]),v35)
                        end
                        v14[v34,v33] |= v16[]
                        v15[] += !isequal(v16[],false)
                    end
                end
            end
        end
        return v3,v4,v5,v14,v1,v6,v7,v8,v9,v10,v11,v0,v12,v13,v2,v15
    end
end)

function kernel_3b94f86275814f00826771d0a10d27ce(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_s_v15 = Finch.Scalar{0, Int64}(glam_scalar_value(v15))
    glam_results = kernel_3b94f86275814f00826771d0a10d27ce_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, v9, v10, v11, v12, glam_s_v13, v14, glam_s_v15, v16, v17, v18, v19)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v15, glam_s_v15)
    return map(x -> x === glam_s_v15 ? v15 : x === glam_s_v13 ? v13 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 30
# arguments: ###frontier#9459_alt#9494_stored#9524 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#9459_alt#9494_stored#9525 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#9459_alt#9494 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#9472_stored#9478 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9472_stored#9506 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9472_stored#9522 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#9472 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#9475 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9500 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9514 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#9459 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#9482 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#9459_use_dense#9519 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#9459_to_sparse#9526 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#9472_stored#9478, ##G_T#9472_stored#9506, ##G_T#9472_stored#9522, ##frontier#9459_alt#9494, ##frontier#9459_to_sparse#9526, ##frontier#9459_use_dense#9519, #G_T#9472, #G_stored#9475, #G_stored#9500, #G_stored#9514, #frontier#9459, #frontier_alt#9482, G, frontier, level, level_idx, unvisited
# reuses kernel_cc266590afbd405fa40ea9dc08e12475

# block kernel 31
# arguments: ##frontier#9459_alt#9494 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#9472_stored#9478 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9472_stored#9506 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9472_stored#9522 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#9459_use_dense#9519 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#9472 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#9475 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9500 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9514 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#9482 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier#9459 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#9472_stored#9478, ##G_T#9472_stored#9506, ##G_T#9472_stored#9522, ##frontier#9459_alt#9494, ##frontier#9459_use_dense#9519, #G_T#9472, #G_stored#9475, #G_stored#9500, #G_stored#9514, #frontier#9459, #frontier_alt#9482, G, frontier, level, level_idx, unvisited
# reuses kernel_1575c43a7d1344a0a3b62f58ccb8ed06

# block kernel 32
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #G_T#9472 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#9472_stored#9478 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9472_stored#9506 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9472_stored#9522 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#9459_alt#9494 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#9459_use_dense#9519 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#9475 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9500 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9514 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#9482 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier#9459 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #short_circuit#10983 :: ShortCircuitScalarFType(_fill_value=StaticFill(False), _element_type=finch.bool)
# produces: ##G_T#9472_stored#9478, ##G_T#9472_stored#9506, ##G_T#9472_stored#9522, ##frontier#9459_alt#9494, ##frontier#9459_use_dense#9519, #G_T#9472, #G_stored#9475, #G_stored#9500, #G_stored#9514, #frontier#9459, #frontier_alt#9482, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v7 = Finch.Scalar{false, Bool}(false)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v14 = Finch.Scalar{0, Int64}(0)
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.ShortCircuitScalar{false, Bool}()
        v17 = 1
        v18 = 1
        v19 = 1
    Finch.@finch_kernel function kernel_8e86bb77f76a44fbad7147a78027eba9_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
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

function kernel_8e86bb77f76a44fbad7147a78027eba9(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{false, Bool}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v14 = Finch.Scalar{0, Int64}(glam_scalar_value(v14))
    glam_results = kernel_8e86bb77f76a44fbad7147a78027eba9_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10, v11, v12, v13, glam_s_v14, v15, v16, v17, v18, v19)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v14, glam_s_v14)
    return map(x -> x === glam_s_v14 ? v14 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 33
# arguments: ##frontier#9459_use_dense#9519 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#9472_stored#9478 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9472_stored#9506 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9472_stored#9522 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#9459_alt#9494 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#9472 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#9475 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9500 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9514 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#9459 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#9482 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#9459_in_dense#9497 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#9472_stored#9478, ##G_T#9472_stored#9506, ##G_T#9472_stored#9522, ##frontier#9459_alt#9494, ##frontier#9459_in_dense#9497, #G_T#9472, #G_stored#9475, #G_stored#9500, #G_stored#9514, #frontier#9459, #frontier_alt#9482, G, frontier, level, level_idx, unvisited
# reuses kernel_ce4ccabf26cb48e9a3f23dc5c2997c9f

# block kernel 34
# arguments: ##frontier#9459_stored#9488 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#9459_stored#9489 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#9482 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#9472_stored#9478 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9472_stored#9506 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9472_stored#9522 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#9459_alt#9494 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#9459_in_dense#9497 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#9472 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#9475 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9500 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9514 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#9459 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_est#9490 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_use_dense#9487 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#9472_stored#9478, ##G_T#9472_stored#9506, ##G_T#9472_stored#9522, ##frontier#9459_alt#9494, ##frontier#9459_in_dense#9497, #G_T#9472, #G_stored#9475, #G_stored#9500, #G_stored#9514, #frontier#9459, #frontier_alt#9482, #frontier_use_dense#9487, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v7 = Finch.Scalar{false, Bool}(false)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v16 = Finch.Scalar{0, Int64}(0)
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v18 = Finch.Scalar{0.0, Float64}(0.0)
        v19 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_0c82be7c53eb4cc1a68cccb9c46e4913_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v18[] := min((max(v0[],1) * max(v1[],1)),(finch_size(v2,0) * finch_size(v2,1)))
        v19[] := (v18[] > (0.04 * (finch_size(v2,0) * finch_size(v2,1))))
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v2,v19,v13,v14,v15,v16,v17
    end
end)

function kernel_0c82be7c53eb4cc1a68cccb9c46e4913(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{false, Bool}(glam_scalar_value(v7))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v16 = Finch.Scalar{0, Int64}(glam_scalar_value(v16))
    glam_s_v18 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v18))
    glam_s_v19 = Finch.Scalar{false, Bool}(glam_scalar_value(v19))
    glam_results = kernel_0c82be7c53eb4cc1a68cccb9c46e4913_scalars(glam_s_v0, glam_s_v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, v12, v13, v14, v15, glam_s_v16, v17, glam_s_v18, glam_s_v19)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v16, glam_s_v16)
    glam_scalar_store!(v18, glam_s_v18)
    glam_scalar_store!(v19, glam_s_v19)
    return map(x -> x === glam_s_v19 ? v19 : x === glam_s_v18 ? v18 : x === glam_s_v16 ? v16 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v7 ? v7 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 35
# arguments: ##frontier#9459_alt#9494 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#9472_stored#9478 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9472_stored#9506 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9472_stored#9522 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#9459_in_dense#9497 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#9472 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#9475 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9500 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9514 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#9459 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#9482 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier_alt#9482_nnz_count#9486 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#9472_stored#9478, ##G_T#9472_stored#9506, ##G_T#9472_stored#9522, ##frontier#9459_alt#9494, ##frontier#9459_in_dense#9497, #G_T#9472, #G_stored#9475, #G_stored#9500, #G_stored#9514, #frontier#9459, #frontier_alt#9482, G, frontier, level, level_idx, unvisited, ##frontier_alt#9482_nnz_count#9486
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{false, Bool}(false)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v16 = Finch.Scalar{0, Int64}(0)
        v17 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_1509f609de08493eb5f50e9e75a3be73_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v15 .= false
        v16 .= 0
        for v33 = 1:v17
            for v34 = 1:v18
                let v35 = v0[v34,v33]
                    v15[v34,v33] <<Finch.initwrite(false)>>= v35
                    v16[] += !isequal(v35,false)
                end
            end
        end
        return v1,v2,v3,v0,v4,v5,v6,v7,v8,v9,v15,v10,v11,v12,v13,v14,v16
    end
end)

function kernel_1509f609de08493eb5f50e9e75a3be73(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18)
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_s_v16 = Finch.Scalar{0, Int64}(glam_scalar_value(v16))
    glam_results = kernel_1509f609de08493eb5f50e9e75a3be73_scalars(v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, v5, glam_s_v6, glam_s_v7, glam_s_v8, v9, v10, v11, v12, glam_s_v13, v14, v15, glam_s_v16, v17, v18)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v16, glam_s_v16)
    return map(x -> x === glam_s_v16 ? v16 : x === glam_s_v13 ? v13 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 36
# arguments: ##frontier_alt#9482_stored#9491 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#9482_stored#9492 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#9482 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#9472_stored#9478 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9472_stored#9506 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9472_stored#9522 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#9459_alt#9494 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#9459_in_dense#9497 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#9472 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#9475 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9500 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9514 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#9459 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_use_dense#9487 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_to_sparse#9493 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#9472_stored#9478, ##G_T#9472_stored#9506, ##G_T#9472_stored#9522, ##frontier#9459_alt#9494, ##frontier#9459_in_dense#9497, #G_T#9472, #G_stored#9475, #G_stored#9500, #G_stored#9514, #frontier#9459, #frontier_alt#9482, #frontier_to_sparse#9493, #frontier_use_dense#9487, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v7 = Finch.Scalar{false, Bool}(false)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v16 = Finch.Scalar{0, Int64}(0)
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v18 = Finch.Scalar{false, Bool}(false)
        v19 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_56698793a9b74d76a17a333a33e02f22_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v18[] := ((v0[] * v1[]) > (0.04 * (finch_size(v2,0) * finch_size(v2,1))))
        v19 .= false
        v19[] <<Finch.initwrite(false)>>= !(v18[])
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v2,v19,v18,v13,v14,v15,v16,v17
    end
end)

function kernel_56698793a9b74d76a17a333a33e02f22(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{false, Bool}(glam_scalar_value(v7))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v16 = Finch.Scalar{0, Int64}(glam_scalar_value(v16))
    glam_s_v18 = Finch.Scalar{false, Bool}(glam_scalar_value(v18))
    glam_s_v19 = Finch.Scalar{false, Bool}(glam_scalar_value(v19))
    glam_results = kernel_56698793a9b74d76a17a333a33e02f22_scalars(glam_s_v0, glam_s_v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, v12, v13, v14, v15, glam_s_v16, v17, glam_s_v18, glam_s_v19)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v16, glam_s_v16)
    glam_scalar_store!(v18, glam_s_v18)
    glam_scalar_store!(v19, glam_s_v19)
    return map(x -> x === glam_s_v19 ? v19 : x === glam_s_v18 ? v18 : x === glam_s_v16 ? v16 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v7 ? v7 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 37
# arguments: ##frontier#9459_alt#9494 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#9472_stored#9478 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9472_stored#9506 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9472_stored#9522 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#9459_in_dense#9497 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#9472 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#9475 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9500 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9514 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#9459 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#9482 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_use_dense#9487 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#9472_stored#9478, ##G_T#9472_stored#9506, ##G_T#9472_stored#9522, ##frontier#9459_alt#9494, ##frontier#9459_in_dense#9497, #G_T#9472, #G_stored#9475, #G_stored#9500, #G_stored#9514, #frontier#9459, #frontier_alt#9482, #frontier_use_dense#9487, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{false, Bool}(false)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v11 = Finch.Scalar{false, Bool}(false)
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v14 = Finch.Scalar{0, Int64}(0)
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v17 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_4aea44b5688647b78dc4435a6e205b26_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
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

function kernel_4aea44b5688647b78dc4435a6e205b26(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18)
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_s_v14 = Finch.Scalar{0, Int64}(glam_scalar_value(v14))
    glam_results = kernel_4aea44b5688647b78dc4435a6e205b26_scalars(v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, v5, glam_s_v6, glam_s_v7, glam_s_v8, v9, v10, glam_s_v11, v12, v13, glam_s_v14, v15, v16, v17, v18)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v14, glam_s_v14)
    return map(x -> x === glam_s_v14 ? v14 : x === glam_s_v11 ? v11 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 38
# arguments: ##frontier#9459_alt#9494 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#9472_stored#9478 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9472_stored#9506 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9472_stored#9522 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#9459_in_dense#9497 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#9472 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#9475 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9500 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9514 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#9459 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#9482 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_use_dense#9487 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#9472_stored#9478, ##G_T#9472_stored#9506, ##G_T#9472_stored#9522, ##frontier#9459_alt#9494, ##frontier#9459_in_dense#9497, #G_T#9472, #G_stored#9475, #G_stored#9500, #G_stored#9514, #frontier#9459, #frontier_alt#9482, #frontier_use_dense#9487, G, frontier, level, level_idx, unvisited
# reuses kernel_4aea44b5688647b78dc4435a6e205b26

# block kernel 39
# arguments: ##frontier#9459_stored#9488 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#9459_stored#9489 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#9482 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#9472_stored#9478 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9472_stored#9506 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9472_stored#9522 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#9459_alt#9494 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#9459_in_dense#9497 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#9472 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#9475 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9500 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9514 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#9459 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_est#9490 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_use_dense#9487 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#9472_stored#9478, ##G_T#9472_stored#9506, ##G_T#9472_stored#9522, ##frontier#9459_alt#9494, ##frontier#9459_in_dense#9497, #G_T#9472, #G_stored#9475, #G_stored#9500, #G_stored#9514, #frontier#9459, #frontier_alt#9482, #frontier_use_dense#9487, G, frontier, level, level_idx, unvisited
# reuses kernel_0c82be7c53eb4cc1a68cccb9c46e4913

# block kernel 40
# arguments: #frontier#9459 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#9472_stored#9478 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9472_stored#9506 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9472_stored#9522 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#9459_alt#9494 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#9459_in_dense#9497 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#9472 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#9475 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9500 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9514 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#9482 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier_alt#9482_nnz_count#9486 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#9472_stored#9478, ##G_T#9472_stored#9506, ##G_T#9472_stored#9522, ##frontier#9459_alt#9494, ##frontier#9459_in_dense#9497, #G_T#9472, #G_stored#9475, #G_stored#9500, #G_stored#9514, #frontier#9459, #frontier_alt#9482, G, frontier, level, level_idx, unvisited, ##frontier_alt#9482_nnz_count#9486
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v5 = Finch.Scalar{false, Bool}(false)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v16 = Finch.Scalar{0, Int64}(0)
        v17 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_0ca4706807c641ca92af25612d5c9ea7_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v15 .= false
        v16 .= 0
        for v33 = 1:v17
            for v34 = 1:v18
                let v35 = v0[v34,v33]
                    v15[v34,v33] <<Finch.initwrite(false)>>= v35
                    v16[] += !isequal(v35,false)
                end
            end
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v0,v15,v10,v11,v12,v13,v14,v16
    end
end)

function kernel_0ca4706807c641ca92af25612d5c9ea7(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18)
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_s_v16 = Finch.Scalar{0, Int64}(glam_scalar_value(v16))
    glam_results = kernel_0ca4706807c641ca92af25612d5c9ea7_scalars(v0, glam_s_v1, glam_s_v2, glam_s_v3, v4, glam_s_v5, v6, glam_s_v7, glam_s_v8, glam_s_v9, v10, v11, v12, glam_s_v13, v14, v15, glam_s_v16, v17, v18)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v16, glam_s_v16)
    return map(x -> x === glam_s_v16 ? v16 : x === glam_s_v13 ? v13 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v5 ? v5 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 41
# arguments: ##frontier_alt#9482_stored#9491 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#9482_stored#9492 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#9482 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#9472_stored#9478 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9472_stored#9506 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9472_stored#9522 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#9459_alt#9494 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#9459_in_dense#9497 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#9472 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#9475 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9500 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9514 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#9459 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_use_dense#9487 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_to_sparse#9493 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#9472_stored#9478, ##G_T#9472_stored#9506, ##G_T#9472_stored#9522, ##frontier#9459_alt#9494, ##frontier#9459_in_dense#9497, #G_T#9472, #G_stored#9475, #G_stored#9500, #G_stored#9514, #frontier#9459, #frontier_alt#9482, #frontier_to_sparse#9493, #frontier_use_dense#9487, G, frontier, level, level_idx, unvisited
# reuses kernel_56698793a9b74d76a17a333a33e02f22

# block kernel 42
# arguments: #frontier_alt#9482 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#9472_stored#9478 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9472_stored#9506 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9472_stored#9522 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#9459_alt#9494 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#9459_in_dense#9497 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#9472 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#9475 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9500 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9514 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#9459 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_use_dense#9487 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#9472_stored#9478, ##G_T#9472_stored#9506, ##G_T#9472_stored#9522, ##frontier#9459_alt#9494, ##frontier#9459_in_dense#9497, #G_T#9472, #G_stored#9475, #G_stored#9500, #G_stored#9514, #frontier#9459, #frontier_alt#9482, #frontier_use_dense#9487, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v5 = Finch.Scalar{false, Bool}(false)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Scalar{false, Bool}(false)
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v14 = Finch.Scalar{0, Int64}(0)
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v17 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_3230d36ac4a7469c80df07fd00537899_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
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

function kernel_3230d36ac4a7469c80df07fd00537899(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18)
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_s_v14 = Finch.Scalar{0, Int64}(glam_scalar_value(v14))
    glam_results = kernel_3230d36ac4a7469c80df07fd00537899_scalars(v0, glam_s_v1, glam_s_v2, glam_s_v3, v4, glam_s_v5, v6, glam_s_v7, glam_s_v8, glam_s_v9, v10, glam_s_v11, v12, v13, glam_s_v14, v15, v16, v17, v18)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v14, glam_s_v14)
    return map(x -> x === glam_s_v14 ? v14 : x === glam_s_v11 ? v11 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v5 ? v5 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 43
# arguments: #frontier#9459 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#9472_stored#9478 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9472_stored#9506 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9472_stored#9522 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#9459_alt#9494 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#9459_in_dense#9497 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#9472 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#9475 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9500 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9514 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#9482 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_use_dense#9487 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#9472_stored#9478, ##G_T#9472_stored#9506, ##G_T#9472_stored#9522, ##frontier#9459_alt#9494, ##frontier#9459_in_dense#9497, #G_T#9472, #G_stored#9475, #G_stored#9500, #G_stored#9514, #frontier#9459, #frontier_alt#9482, #frontier_use_dense#9487, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v5 = Finch.Scalar{false, Bool}(false)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v11 = Finch.Scalar{false, Bool}(false)
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v14 = Finch.Scalar{0, Int64}(0)
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v17 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_f10268ba681941af8f81957758b24231_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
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

function kernel_f10268ba681941af8f81957758b24231(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18)
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_s_v14 = Finch.Scalar{0, Int64}(glam_scalar_value(v14))
    glam_results = kernel_f10268ba681941af8f81957758b24231_scalars(v0, glam_s_v1, glam_s_v2, glam_s_v3, v4, glam_s_v5, v6, glam_s_v7, glam_s_v8, glam_s_v9, v10, glam_s_v11, v12, v13, glam_s_v14, v15, v16, v17, v18)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v14, glam_s_v14)
    return map(x -> x === glam_s_v14 ? v14 : x === glam_s_v11 ? v11 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v5 ? v5 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 44
# arguments: #frontier_use_dense#9487 :: FiberTensorFType(ElementLevelFType(fv=False)), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#9472_stored#9478 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9472_stored#9506 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9472_stored#9522 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#9459_alt#9494 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#9459_in_dense#9497 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#9472 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#9475 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9500 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9514 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#9459 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#9482 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#9485 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#9472_stored#9478, ##G_T#9472_stored#9506, ##G_T#9472_stored#9522, ##frontier#9459_alt#9494, ##frontier#9459_in_dense#9497, #G_T#9472, #G_stored#9475, #G_stored#9500, #G_stored#9514, #frontier#9459, #frontier_alt#9482, #frontier_in_dense#9485, #frontier_use_dense#9487, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Scalar{false, Bool}(false)
        v1 = Finch.Scalar{0, Int64}(0)
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v6 = Finch.Scalar{false, Bool}(false)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v17 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_9f0112397def4b29a5a3dd1941b3227c_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v17 .= false
        v17[] <<Finch.initwrite(false)>>= v0[]
        v1[] += 1
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v17,v0,v13,v14,v15,v1,v16
    end
end)

function kernel_9f0112397def4b29a5a3dd1941b3227c(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0, Int64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v17 = Finch.Scalar{false, Bool}(glam_scalar_value(v17))
    glam_results = kernel_9f0112397def4b29a5a3dd1941b3227c_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, v5, glam_s_v6, v7, glam_s_v8, glam_s_v9, glam_s_v10, v11, v12, v13, v14, v15, v16, glam_s_v17)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v17, glam_s_v17)
    return map(x -> x === glam_s_v17 ? v17 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v6 ? v6 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 45
# arguments: ##frontier_alt#9482_stored#9528 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9472_stored#9478 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9472_stored#9506 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9472_stored#9522 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#9459_alt#9494 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#9459_in_dense#9497 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#9472 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#9475 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9500 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9514 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#9459 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#9482 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#9485 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), nonempty :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#9472_stored#9478, ##G_T#9472_stored#9506, ##G_T#9472_stored#9522, ##frontier#9459_alt#9494, ##frontier#9459_in_dense#9497, #G_T#9472, #G_stored#9475, #G_stored#9500, #G_stored#9514, #frontier#9459, #frontier_alt#9482, #frontier_in_dense#9485, G, frontier, level, level_idx, nonempty, unvisited
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v5 = Finch.Scalar{false, Bool}(false)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v12 = Finch.Scalar{false, Bool}(false)
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v16 = Finch.Scalar{0, Int64}(0)
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v18 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_f6aece7925ef4de99ce66264fd6a9c6e_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v18 .= false
        v18[] <<Finch.initwrite(false)>>= (v0[] > 0.0)
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v18,v17
    end
end)

function kernel_f6aece7925ef4de99ce66264fd6a9c6e(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v12 = Finch.Scalar{false, Bool}(glam_scalar_value(v12))
    glam_s_v16 = Finch.Scalar{0, Int64}(glam_scalar_value(v16))
    glam_s_v18 = Finch.Scalar{false, Bool}(glam_scalar_value(v18))
    glam_results = kernel_f6aece7925ef4de99ce66264fd6a9c6e_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, v4, glam_s_v5, v6, glam_s_v7, glam_s_v8, glam_s_v9, v10, v11, glam_s_v12, v13, v14, v15, glam_s_v16, v17, glam_s_v18)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v16, glam_s_v16)
    glam_scalar_store!(v18, glam_s_v18)
    return map(x -> x === glam_s_v18 ? v18 : x === glam_s_v16 ? v16 : x === glam_s_v12 ? v12 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v5 ? v5 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 46
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#9472_stored#9478 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9472_stored#9506 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9472_stored#9522 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#9459_alt#9494 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#9459_in_dense#9497 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#9472 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#9475 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9500 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9514 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#9459 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#9482 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#9485 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), nonempty :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#9472_stored#9478, ##G_T#9472_stored#9506, ##G_T#9472_stored#9522, ##frontier#9459_alt#9494, ##frontier#9459_in_dense#9497, #G_T#9472, #G_stored#9475, #G_stored#9500, #G_stored#9514, #frontier#9459, #frontier_alt#9482, #frontier_in_dense#9485, G, frontier, level, level_idx, nonempty, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v5 = Finch.Scalar{false, Bool}(false)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v12 = Finch.Scalar{false, Bool}(false)
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v15 = Finch.Scalar{0, Int64}(0)
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v17 = Finch.Scalar{false, Bool}(false)
        v18 = 1
        v19 = 1
    Finch.@finch_kernel function kernel_9fac76a97fba46e2bb72f72979436f0f_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v17 .= false
        for v34 = 1:v18
            for v35 = 1:v19
                v17[] |= v0[v35,v34]
            end
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v0,v14,v15,v17,v16
    end
end)

function kernel_9fac76a97fba46e2bb72f72979436f0f(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19)
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v12 = Finch.Scalar{false, Bool}(glam_scalar_value(v12))
    glam_s_v15 = Finch.Scalar{0, Int64}(glam_scalar_value(v15))
    glam_s_v17 = Finch.Scalar{false, Bool}(glam_scalar_value(v17))
    glam_results = kernel_9fac76a97fba46e2bb72f72979436f0f_scalars(v0, glam_s_v1, glam_s_v2, glam_s_v3, v4, glam_s_v5, v6, glam_s_v7, glam_s_v8, glam_s_v9, v10, v11, glam_s_v12, v13, v14, glam_s_v15, v16, glam_s_v17, v18, v19)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v17, glam_s_v17)
    return map(x -> x === glam_s_v17 ? v17 : x === glam_s_v15 ? v15 : x === glam_s_v12 ? v12 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v5 ? v5 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x, glam_results)
end

glam_alloc_1() = Finch.Tensor(Finch.ElementLevel(0, Vector{Int64}(undef, 1)))
const GLAM_POOL_1 = glam_pool(typeof(glam_alloc_1()))
glam_alloc_2(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), d1 * d2)), d2, Finch.PlusOneVector(zeros(Int64, d1 + 1)), zeros(Bool, d1 * d2), Finch.PlusOneVector(Int64[])), d1))
const GLAM_POOL_2 = glam_pool(typeof(glam_alloc_2(1, 1)))
glam_alloc_3() = Finch.Tensor(Finch.ElementLevel(false, Vector{Bool}(undef, 1)))
const GLAM_POOL_3 = glam_pool(typeof(glam_alloc_3()))
glam_alloc_4() = Finch.Tensor(Finch.ElementLevel(0.0, Vector{Float64}(undef, 1)))
const GLAM_POOL_4 = glam_pool(typeof(glam_alloc_4()))
glam_alloc_5(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Vector{Bool}(undef, d1 * d2)), d2), d1))
const GLAM_POOL_5 = glam_pool(typeof(glam_alloc_5(1, 1)))

function multi_source_bfs(G, S)
    local _init_arg_9462, _init_arg_9463, level, _init_arg_9464, _init_arg_9465, unvisited, _unvisited_nnz_count_9476, frontier, level_idx, nonempty, _init_arg_9466, _init_arg_9467, _frontier_9459, _G_T_9472, _G_stored_9475, __G_T_9472_stored_9478, _init_arg_9483, _init_arg_9484, _frontier_alt_9482, __frontier_alt_9482_nnz_count_9486, _frontier_in_dense_9485, _init_arg_9495, _init_arg_9496, __frontier_9459_alt_9494, ___frontier_9459_alt_9494_nnz_count_9498, __frontier_9459_in_dense_9497, _G_stored_9500, __G_T_9472_stored_9506, _G_stored_9514, __G_T_9472_stored_9522, _unvisited_nnz_delta_9713, _frontier_stored_9473, _frontier_stored_9474, _unvisited_stored_9477, _push_pull_cost_9479, _push_pull_cost_9480, _push_pull_condition_9481, __frontier_9459_est_9501, __frontier_9459_use_dense_9499, ___frontier_9459_alt_9494_stored_9502, ___frontier_9459_alt_9494_stored_9503, __frontier_9459_to_sparse_9504, __frontier_9459_est_9507, __frontier_9459_use_dense_9505, _short_circuit_10243, ___frontier_9459_alt_9494_stored_9508, ___frontier_9459_alt_9494_stored_9509, __frontier_9459_to_sparse_9510, _short_circuit_10297, _unvisited_nnz_delta_9770, _frontier_stored_9512, _frontier_stored_9513, __frontier_9459_est_9515, __frontier_9459_use_dense_9511, ___frontier_9459_alt_9494_stored_9516, ___frontier_9459_alt_9494_stored_9517, __frontier_9459_to_sparse_9518, _frontier_stored_9520, _frontier_stored_9521, __frontier_9459_est_9523, __frontier_9459_use_dense_9519, _short_circuit_10929, ___frontier_9459_alt_9494_stored_9524, ___frontier_9459_alt_9494_stored_9525, __frontier_9459_to_sparse_9526, _short_circuit_10983, __frontier_9459_stored_9488, __frontier_9459_stored_9489, _frontier_est_9490, _frontier_use_dense_9487, __frontier_alt_9482_stored_9491, __frontier_alt_9482_stored_9492, _frontier_to_sparse_9493, __frontier_alt_9482_stored_9528
    glam_args = (G, S, )
    _init_arg_9462 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _init_arg_9463 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_9462, _init_arg_9463, G, S, ) = kernel_9f4080b5983a4740b33589766add8b80(S, G, _init_arg_9462, _init_arg_9463)
    level = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, fill(Int64(0), Int(_init_arg_9462[]) * Int(_init_arg_9463[]))), Int(_init_arg_9463[])), Int(_init_arg_9462[])))
    _init_arg_9462 = glam_release!(_init_arg_9462, glam_args)
    _init_arg_9463 = glam_release!(_init_arg_9463, glam_args)
    _init_arg_9464 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _init_arg_9465 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_9464, _init_arg_9465, G, S, level, ) = kernel_18a304fc37bd42bc92c6bdeb8d58f11a(S, G, level, _init_arg_9464, _init_arg_9465)
    unvisited = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_9464[]) * Int(_init_arg_9465[]))), Int(_init_arg_9465[])), Int(_init_arg_9464[])))
    _init_arg_9464 = glam_release!(_init_arg_9464, glam_args)
    _init_arg_9465 = glam_release!(_init_arg_9465, glam_args)
    _unvisited_nnz_count_9476 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
    _unvisited_nnz_count_9476 = glam_release!(_unvisited_nnz_count_9476, glam_args)
    frontier = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(S, 0), finch_size(S, 1), ))
    level_idx = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    nonempty = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    _init_arg_9466 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _init_arg_9467 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _unvisited_nnz_count_9476 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_9466, _init_arg_9467, G, frontier, level, level_idx, nonempty, unvisited, _unvisited_nnz_count_9476, ) = kernel_697ad95f61164994b510c519a0c78cad(S, unvisited, G, level, frontier, level_idx, nonempty, _init_arg_9466, _init_arg_9467, _unvisited_nnz_count_9476, finch_size(S, 0), finch_size(S, 1), finch_size(unvisited, 0), finch_size(unvisited, 1))
    _frontier_9459 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_9466[]) * Int(_init_arg_9467[]))), Int(_init_arg_9467[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_9466[]) + 1)), zeros(Bool, Int(_init_arg_9466[]) * Int(_init_arg_9467[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_9466[])))
    _init_arg_9466 = glam_release!(_init_arg_9466, glam_args)
    _init_arg_9467 = glam_release!(_init_arg_9467, glam_args)
    _G_T_9472 = glam_transpose(G, (1, 0,))
    _G_stored_9475 = glam_dimension_size(G, 1)
    __G_T_9472_stored_9478 = glam_dimension_size(_G_T_9472, 1)
    _init_arg_9483 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _init_arg_9484 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (__G_T_9472_stored_9478, _G_T_9472, _G_stored_9475, _frontier_9459, _init_arg_9483, _init_arg_9484, G, frontier, level, level_idx, nonempty, unvisited, ) = kernel_da89a9c69b4a4be488d869c33d3e251a(frontier, __G_T_9472_stored_9478, _G_T_9472, _G_stored_9475, _frontier_9459, G, level, level_idx, nonempty, unvisited, _init_arg_9483, _init_arg_9484)
    _frontier_alt_9482 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_9483[]) * Int(_init_arg_9484[]))), Int(_init_arg_9484[])), Int(_init_arg_9483[])))
    _init_arg_9483 = glam_release!(_init_arg_9483, glam_args)
    _init_arg_9484 = glam_release!(_init_arg_9484, glam_args)
    __frontier_alt_9482_nnz_count_9486 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
    _frontier_in_dense_9485 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    _init_arg_9495 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _init_arg_9496 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (__G_T_9472_stored_9478, _G_T_9472, _G_stored_9475, _frontier_9459, _frontier_alt_9482, _frontier_in_dense_9485, _init_arg_9495, _init_arg_9496, G, frontier, level, level_idx, nonempty, unvisited, ) = kernel_5626784b1d2e4587ac1993a198dfcb16(_frontier_9459, __G_T_9472_stored_9478, _G_T_9472, _G_stored_9475, _frontier_alt_9482, G, frontier, level, level_idx, nonempty, unvisited, _frontier_in_dense_9485, _init_arg_9495, _init_arg_9496)
    __frontier_9459_alt_9494 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_9495[]) * Int(_init_arg_9496[]))), Int(_init_arg_9496[])), Int(_init_arg_9495[])))
    _init_arg_9495 = glam_release!(_init_arg_9495, glam_args)
    _init_arg_9496 = glam_release!(_init_arg_9496, glam_args)
    ___frontier_9459_alt_9494_nnz_count_9498 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
    __frontier_9459_in_dense_9497 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (__G_T_9472_stored_9478, __frontier_9459_alt_9494, __frontier_9459_in_dense_9497, _G_T_9472, _G_stored_9475, _frontier_9459, _frontier_alt_9482, _frontier_in_dense_9485, G, frontier, level, level_idx, nonempty, unvisited, ) = kernel_bd051d08bdc04c539dc7b63fb71491ac(__G_T_9472_stored_9478, __frontier_9459_alt_9494, _G_T_9472, _G_stored_9475, _frontier_9459, _frontier_alt_9482, _frontier_in_dense_9485, G, frontier, level, level_idx, nonempty, unvisited, __frontier_9459_in_dense_9497)
    _G_stored_9500 = glam_dimension_size(G, 1)
    __G_T_9472_stored_9506 = glam_dimension_size(_G_T_9472, 1)
    _G_stored_9514 = glam_dimension_size(G, 1)
    __G_T_9472_stored_9522 = glam_dimension_size(_G_T_9472, 1)
    while nonempty[]
        nonempty = glam_release!(nonempty, glam_args)
        __frontier_9459_in_dense_9497 = glam_release!(__frontier_9459_in_dense_9497, glam_args)
        if _frontier_in_dense_9485[]
            _frontier_in_dense_9485 = glam_release!(_frontier_in_dense_9485, glam_args)
            _unvisited_nnz_delta_9713 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            (__G_T_9472_stored_9478, __G_T_9472_stored_9506, __G_T_9472_stored_9522, __frontier_9459_alt_9494, _G_T_9472, _G_stored_9475, _G_stored_9500, _G_stored_9514, _frontier_9459, _frontier_alt_9482, G, frontier, level, level_idx, unvisited, _unvisited_nnz_count_9476, ) = kernel_cc921f36b5ec466fabac9174f5180852(level, _frontier_alt_9482, level_idx, unvisited, __G_T_9472_stored_9478, __G_T_9472_stored_9506, __G_T_9472_stored_9522, __frontier_9459_alt_9494, _G_T_9472, _G_stored_9475, _G_stored_9500, _G_stored_9514, _frontier_9459, G, frontier, _unvisited_nnz_count_9476, _unvisited_nnz_delta_9713, finch_size(level, 0), finch_size(level, 1))
            _unvisited_nnz_delta_9713 = glam_release!(_unvisited_nnz_delta_9713, glam_args)
            _frontier_stored_9473 = glam_nnz(_frontier_alt_9482, __frontier_alt_9482_nnz_count_9486, 0)
            _frontier_stored_9474 = glam_nnz(_frontier_alt_9482, __frontier_alt_9482_nnz_count_9486, 1)
            _unvisited_stored_9477 = glam_nnz(unvisited, _unvisited_nnz_count_9476, 1)
            _push_pull_cost_9479 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _push_pull_cost_9480 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _push_pull_condition_9481 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__G_T_9472_stored_9478, __G_T_9472_stored_9506, __G_T_9472_stored_9522, __frontier_9459_alt_9494, _G_T_9472, _G_stored_9475, _G_stored_9500, _G_stored_9514, _frontier_9459, _frontier_alt_9482, _push_pull_condition_9481, G, frontier, level, level_idx, unvisited, ) = kernel_e06bdcaed9b14d9baff9c15a382d4913(_frontier_stored_9473, unvisited, _frontier_stored_9474, G, _G_stored_9475, _unvisited_stored_9477, _G_T_9472, __G_T_9472_stored_9478, _frontier_alt_9482, __G_T_9472_stored_9506, __G_T_9472_stored_9522, __frontier_9459_alt_9494, _G_stored_9500, _G_stored_9514, _frontier_9459, frontier, level, level_idx, _push_pull_cost_9479, _push_pull_cost_9480, _push_pull_condition_9481)
            _frontier_stored_9473 = glam_release!(_frontier_stored_9473, glam_args)
            _frontier_stored_9474 = glam_release!(_frontier_stored_9474, glam_args)
            _push_pull_cost_9479 = glam_release!(_push_pull_cost_9479, glam_args)
            _push_pull_cost_9480 = glam_release!(_push_pull_cost_9480, glam_args)
            _unvisited_stored_9477 = glam_release!(_unvisited_stored_9477, glam_args)
            if _push_pull_condition_9481[]
                _push_pull_condition_9481 = glam_release!(_push_pull_condition_9481, glam_args)
                __frontier_9459_est_9501 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                __frontier_9459_use_dense_9499 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_9472_stored_9478, __G_T_9472_stored_9506, __G_T_9472_stored_9522, __frontier_9459_alt_9494, __frontier_9459_use_dense_9499, _G_T_9472, _G_stored_9475, _G_stored_9500, _G_stored_9514, _frontier_9459, _frontier_alt_9482, G, frontier, level, level_idx, unvisited, ) = kernel_112b8a6e8aab4e77b03d4290e166ed7d(_frontier_alt_9482, unvisited, G, _G_stored_9500, __frontier_9459_alt_9494, __G_T_9472_stored_9478, __G_T_9472_stored_9506, __G_T_9472_stored_9522, _G_T_9472, _G_stored_9475, _G_stored_9514, _frontier_9459, frontier, level, level_idx, __frontier_9459_est_9501, __frontier_9459_use_dense_9499)
                __frontier_9459_est_9501 = glam_release!(__frontier_9459_est_9501, glam_args)
                if __frontier_9459_use_dense_9499[]
                    ___frontier_9459_alt_9494_nnz_count_9498 = glam_release!(___frontier_9459_alt_9494_nnz_count_9498, glam_args)
                    __frontier_9459_alt_9494 = glam_release!(__frontier_9459_alt_9494, glam_args)
                    __frontier_9459_alt_9494 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_frontier_alt_9482, 0), finch_size(G, 1), ))
                    ___frontier_9459_alt_9494_nnz_count_9498 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    (__G_T_9472_stored_9478, __G_T_9472_stored_9506, __G_T_9472_stored_9522, __frontier_9459_alt_9494, _G_T_9472, _G_stored_9475, _G_stored_9500, _G_stored_9514, _frontier_9459, _frontier_alt_9482, G, frontier, level, level_idx, unvisited, ___frontier_9459_alt_9494_nnz_count_9498, ) = kernel_318f609e8f0f4ad2a54cfd74e9d64174(_frontier_alt_9482, G, unvisited, __G_T_9472_stored_9478, __G_T_9472_stored_9506, __G_T_9472_stored_9522, _G_T_9472, _G_stored_9475, _G_stored_9500, _G_stored_9514, _frontier_9459, frontier, level, level_idx, __frontier_9459_alt_9494, ___frontier_9459_alt_9494_nnz_count_9498, finch_size(_frontier_alt_9482, 0), finch_size(_frontier_alt_9482, 1), finch_size(G, 1))
                    __frontier_9459_use_dense_9499 = glam_release!(__frontier_9459_use_dense_9499, glam_args)
                    ___frontier_9459_alt_9494_stored_9502 = glam_nnz(__frontier_9459_alt_9494, ___frontier_9459_alt_9494_nnz_count_9498, 0)
                    ___frontier_9459_alt_9494_stored_9503 = glam_nnz(__frontier_9459_alt_9494, ___frontier_9459_alt_9494_nnz_count_9498, 1)
                    __frontier_9459_use_dense_9499 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __frontier_9459_to_sparse_9504 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_9472_stored_9478, __G_T_9472_stored_9506, __G_T_9472_stored_9522, __frontier_9459_alt_9494, __frontier_9459_to_sparse_9504, __frontier_9459_use_dense_9499, _G_T_9472, _G_stored_9475, _G_stored_9500, _G_stored_9514, _frontier_9459, _frontier_alt_9482, G, frontier, level, level_idx, unvisited, ) = kernel_cc266590afbd405fa40ea9dc08e12475(___frontier_9459_alt_9494_stored_9502, ___frontier_9459_alt_9494_stored_9503, __frontier_9459_alt_9494, __G_T_9472_stored_9478, __G_T_9472_stored_9506, __G_T_9472_stored_9522, _G_T_9472, _G_stored_9475, _G_stored_9500, _G_stored_9514, _frontier_9459, _frontier_alt_9482, G, frontier, level, level_idx, unvisited, __frontier_9459_use_dense_9499, __frontier_9459_to_sparse_9504)
                    ___frontier_9459_alt_9494_stored_9502 = glam_release!(___frontier_9459_alt_9494_stored_9502, glam_args)
                    ___frontier_9459_alt_9494_stored_9503 = glam_release!(___frontier_9459_alt_9494_stored_9503, glam_args)
                    if __frontier_9459_to_sparse_9504[]
                        __frontier_9459_to_sparse_9504 = glam_release!(__frontier_9459_to_sparse_9504, glam_args)
                        _frontier_9459 = glam_release!(_frontier_9459, glam_args)
                        _frontier_9459 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(__frontier_9459_alt_9494, 0), finch_size(__frontier_9459_alt_9494, 1), ))
                        (__G_T_9472_stored_9478, __G_T_9472_stored_9506, __G_T_9472_stored_9522, __frontier_9459_alt_9494, __frontier_9459_use_dense_9499, _G_T_9472, _G_stored_9475, _G_stored_9500, _G_stored_9514, _frontier_9459, _frontier_alt_9482, G, frontier, level, level_idx, unvisited, ) = kernel_1575c43a7d1344a0a3b62f58ccb8ed06(__frontier_9459_alt_9494, __G_T_9472_stored_9478, __G_T_9472_stored_9506, __G_T_9472_stored_9522, __frontier_9459_use_dense_9499, _G_T_9472, _G_stored_9475, _G_stored_9500, _G_stored_9514, _frontier_alt_9482, G, frontier, level, level_idx, unvisited, _frontier_9459, finch_size(__frontier_9459_alt_9494, 0), finch_size(__frontier_9459_alt_9494, 1))
                    else
                        __frontier_9459_to_sparse_9504 = glam_release!(__frontier_9459_to_sparse_9504, glam_args)
                    end
                else
                    _frontier_9459 = glam_release!(_frontier_9459, glam_args)
                    _frontier_9459 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_frontier_alt_9482, 0), finch_size(G, 1), ))
                    (__G_T_9472_stored_9478, __G_T_9472_stored_9506, __G_T_9472_stored_9522, __frontier_9459_alt_9494, __frontier_9459_use_dense_9499, _G_T_9472, _G_stored_9475, _G_stored_9500, _G_stored_9514, _frontier_9459, _frontier_alt_9482, G, frontier, level, level_idx, unvisited, ) = kernel_45121531747b446ca4ab15218c03d9e3(_frontier_alt_9482, G, unvisited, __G_T_9472_stored_9478, __G_T_9472_stored_9506, __G_T_9472_stored_9522, __frontier_9459_alt_9494, __frontier_9459_use_dense_9499, _G_T_9472, _G_stored_9475, _G_stored_9500, _G_stored_9514, frontier, level, level_idx, _frontier_9459, finch_size(_frontier_alt_9482, 0), finch_size(_frontier_alt_9482, 1), finch_size(G, 1))
                end
                __frontier_9459_in_dense_9497 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_9472_stored_9478, __G_T_9472_stored_9506, __G_T_9472_stored_9522, __frontier_9459_alt_9494, __frontier_9459_in_dense_9497, _G_T_9472, _G_stored_9475, _G_stored_9500, _G_stored_9514, _frontier_9459, _frontier_alt_9482, G, frontier, level, level_idx, unvisited, ) = kernel_ce4ccabf26cb48e9a3f23dc5c2997c9f(__frontier_9459_use_dense_9499, __G_T_9472_stored_9478, __G_T_9472_stored_9506, __G_T_9472_stored_9522, __frontier_9459_alt_9494, _G_T_9472, _G_stored_9475, _G_stored_9500, _G_stored_9514, _frontier_9459, _frontier_alt_9482, G, frontier, level, level_idx, unvisited, __frontier_9459_in_dense_9497)
                __frontier_9459_use_dense_9499 = glam_release!(__frontier_9459_use_dense_9499, glam_args)
            else
                _push_pull_condition_9481 = glam_release!(_push_pull_condition_9481, glam_args)
                __frontier_9459_est_9507 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                __frontier_9459_use_dense_9505 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_9472_stored_9478, __G_T_9472_stored_9506, __G_T_9472_stored_9522, __frontier_9459_alt_9494, __frontier_9459_use_dense_9505, _G_T_9472, _G_stored_9475, _G_stored_9500, _G_stored_9514, _frontier_9459, _frontier_alt_9482, G, frontier, level, level_idx, unvisited, ) = kernel_8659b18aec1f4e388d50d9566449e974(_frontier_alt_9482, unvisited, _G_T_9472, __G_T_9472_stored_9506, __frontier_9459_alt_9494, __G_T_9472_stored_9478, __G_T_9472_stored_9522, _G_stored_9475, _G_stored_9500, _G_stored_9514, _frontier_9459, G, frontier, level, level_idx, __frontier_9459_est_9507, __frontier_9459_use_dense_9505)
                __frontier_9459_est_9507 = glam_release!(__frontier_9459_est_9507, glam_args)
                if __frontier_9459_use_dense_9505[]
                    ___frontier_9459_alt_9494_nnz_count_9498 = glam_release!(___frontier_9459_alt_9494_nnz_count_9498, glam_args)
                    __frontier_9459_alt_9494 = glam_release!(__frontier_9459_alt_9494, glam_args)
                    __frontier_9459_alt_9494 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_frontier_alt_9482, 0), finch_size(_G_T_9472, 0), ))
                    ___frontier_9459_alt_9494_nnz_count_9498 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    _short_circuit_10243 = Finch.ShortCircuitScalar{false, Bool}()
                    (__G_T_9472_stored_9478, __G_T_9472_stored_9506, __G_T_9472_stored_9522, __frontier_9459_alt_9494, _G_T_9472, _G_stored_9475, _G_stored_9500, _G_stored_9514, _frontier_9459, _frontier_alt_9482, G, frontier, level, level_idx, unvisited, ___frontier_9459_alt_9494_nnz_count_9498, ) = kernel_93f5d6a3def949e0b3acaa3cc76e2152(_frontier_alt_9482, _G_T_9472, unvisited, __G_T_9472_stored_9478, __G_T_9472_stored_9506, __G_T_9472_stored_9522, _G_stored_9475, _G_stored_9500, _G_stored_9514, _frontier_9459, G, frontier, level, level_idx, __frontier_9459_alt_9494, ___frontier_9459_alt_9494_nnz_count_9498, _short_circuit_10243, finch_size(_frontier_alt_9482, 0), finch_size(_frontier_alt_9482, 1), finch_size(_G_T_9472, 0))
                    __frontier_9459_use_dense_9505 = glam_release!(__frontier_9459_use_dense_9505, glam_args)
                    _short_circuit_10243 = glam_release!(_short_circuit_10243, glam_args)
                    ___frontier_9459_alt_9494_stored_9508 = glam_nnz(__frontier_9459_alt_9494, ___frontier_9459_alt_9494_nnz_count_9498, 0)
                    ___frontier_9459_alt_9494_stored_9509 = glam_nnz(__frontier_9459_alt_9494, ___frontier_9459_alt_9494_nnz_count_9498, 1)
                    __frontier_9459_use_dense_9505 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __frontier_9459_to_sparse_9510 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_9472_stored_9478, __G_T_9472_stored_9506, __G_T_9472_stored_9522, __frontier_9459_alt_9494, __frontier_9459_to_sparse_9510, __frontier_9459_use_dense_9505, _G_T_9472, _G_stored_9475, _G_stored_9500, _G_stored_9514, _frontier_9459, _frontier_alt_9482, G, frontier, level, level_idx, unvisited, ) = kernel_cc266590afbd405fa40ea9dc08e12475(___frontier_9459_alt_9494_stored_9508, ___frontier_9459_alt_9494_stored_9509, __frontier_9459_alt_9494, __G_T_9472_stored_9478, __G_T_9472_stored_9506, __G_T_9472_stored_9522, _G_T_9472, _G_stored_9475, _G_stored_9500, _G_stored_9514, _frontier_9459, _frontier_alt_9482, G, frontier, level, level_idx, unvisited, __frontier_9459_use_dense_9505, __frontier_9459_to_sparse_9510)
                    ___frontier_9459_alt_9494_stored_9508 = glam_release!(___frontier_9459_alt_9494_stored_9508, glam_args)
                    ___frontier_9459_alt_9494_stored_9509 = glam_release!(___frontier_9459_alt_9494_stored_9509, glam_args)
                    if __frontier_9459_to_sparse_9510[]
                        __frontier_9459_to_sparse_9510 = glam_release!(__frontier_9459_to_sparse_9510, glam_args)
                        _frontier_9459 = glam_release!(_frontier_9459, glam_args)
                        _frontier_9459 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(__frontier_9459_alt_9494, 0), finch_size(__frontier_9459_alt_9494, 1), ))
                        (__G_T_9472_stored_9478, __G_T_9472_stored_9506, __G_T_9472_stored_9522, __frontier_9459_alt_9494, __frontier_9459_use_dense_9505, _G_T_9472, _G_stored_9475, _G_stored_9500, _G_stored_9514, _frontier_9459, _frontier_alt_9482, G, frontier, level, level_idx, unvisited, ) = kernel_1575c43a7d1344a0a3b62f58ccb8ed06(__frontier_9459_alt_9494, __G_T_9472_stored_9478, __G_T_9472_stored_9506, __G_T_9472_stored_9522, __frontier_9459_use_dense_9505, _G_T_9472, _G_stored_9475, _G_stored_9500, _G_stored_9514, _frontier_alt_9482, G, frontier, level, level_idx, unvisited, _frontier_9459, finch_size(__frontier_9459_alt_9494, 0), finch_size(__frontier_9459_alt_9494, 1))
                    else
                        __frontier_9459_to_sparse_9510 = glam_release!(__frontier_9459_to_sparse_9510, glam_args)
                    end
                else
                    _frontier_9459 = glam_release!(_frontier_9459, glam_args)
                    _frontier_9459 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_frontier_alt_9482, 0), finch_size(_G_T_9472, 0), ))
                    _short_circuit_10297 = Finch.ShortCircuitScalar{false, Bool}()
                    (__G_T_9472_stored_9478, __G_T_9472_stored_9506, __G_T_9472_stored_9522, __frontier_9459_alt_9494, __frontier_9459_use_dense_9505, _G_T_9472, _G_stored_9475, _G_stored_9500, _G_stored_9514, _frontier_9459, _frontier_alt_9482, G, frontier, level, level_idx, unvisited, ) = kernel_45eb292ff6784a189a25e784a7936280(_frontier_alt_9482, _G_T_9472, unvisited, __G_T_9472_stored_9478, __G_T_9472_stored_9506, __G_T_9472_stored_9522, __frontier_9459_alt_9494, __frontier_9459_use_dense_9505, _G_stored_9475, _G_stored_9500, _G_stored_9514, G, frontier, level, level_idx, _frontier_9459, _short_circuit_10297, finch_size(_frontier_alt_9482, 0), finch_size(_frontier_alt_9482, 1), finch_size(_G_T_9472, 0))
                    _short_circuit_10297 = glam_release!(_short_circuit_10297, glam_args)
                end
                __frontier_9459_in_dense_9497 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_9472_stored_9478, __G_T_9472_stored_9506, __G_T_9472_stored_9522, __frontier_9459_alt_9494, __frontier_9459_in_dense_9497, _G_T_9472, _G_stored_9475, _G_stored_9500, _G_stored_9514, _frontier_9459, _frontier_alt_9482, G, frontier, level, level_idx, unvisited, ) = kernel_ce4ccabf26cb48e9a3f23dc5c2997c9f(__frontier_9459_use_dense_9505, __G_T_9472_stored_9478, __G_T_9472_stored_9506, __G_T_9472_stored_9522, __frontier_9459_alt_9494, _G_T_9472, _G_stored_9475, _G_stored_9500, _G_stored_9514, _frontier_9459, _frontier_alt_9482, G, frontier, level, level_idx, unvisited, __frontier_9459_in_dense_9497)
                __frontier_9459_use_dense_9505 = glam_release!(__frontier_9459_use_dense_9505, glam_args)
            end
        else
            _frontier_in_dense_9485 = glam_release!(_frontier_in_dense_9485, glam_args)
            _unvisited_nnz_delta_9770 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            (__G_T_9472_stored_9478, __G_T_9472_stored_9506, __G_T_9472_stored_9522, __frontier_9459_alt_9494, _G_T_9472, _G_stored_9475, _G_stored_9500, _G_stored_9514, _frontier_9459, _frontier_alt_9482, G, frontier, level, level_idx, unvisited, _unvisited_nnz_count_9476, ) = kernel_cc73b1b1fad4490ab31ece78999d9252(level, frontier, level_idx, unvisited, __G_T_9472_stored_9478, __G_T_9472_stored_9506, __G_T_9472_stored_9522, __frontier_9459_alt_9494, _G_T_9472, _G_stored_9475, _G_stored_9500, _G_stored_9514, _frontier_9459, _frontier_alt_9482, G, _unvisited_nnz_count_9476, _unvisited_nnz_delta_9770, finch_size(level, 0), finch_size(level, 1))
            _unvisited_nnz_delta_9770 = glam_release!(_unvisited_nnz_delta_9770, glam_args)
            _frontier_stored_9473 = glam_dimension_size(frontier, 0)
            _frontier_stored_9474 = glam_dimension_size(frontier, 1)
            _unvisited_stored_9477 = glam_nnz(unvisited, _unvisited_nnz_count_9476, 1)
            _push_pull_cost_9479 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _push_pull_cost_9480 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _push_pull_condition_9481 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__G_T_9472_stored_9478, __G_T_9472_stored_9506, __G_T_9472_stored_9522, __frontier_9459_alt_9494, _G_T_9472, _G_stored_9475, _G_stored_9500, _G_stored_9514, _frontier_9459, _frontier_alt_9482, _push_pull_condition_9481, G, frontier, level, level_idx, unvisited, ) = kernel_92f21961d6e84e8c8f5fe9792a942d59(_frontier_stored_9473, unvisited, _frontier_stored_9474, G, _G_stored_9475, _unvisited_stored_9477, _G_T_9472, __G_T_9472_stored_9478, frontier, __G_T_9472_stored_9506, __G_T_9472_stored_9522, __frontier_9459_alt_9494, _G_stored_9500, _G_stored_9514, _frontier_9459, _frontier_alt_9482, level, level_idx, _push_pull_cost_9479, _push_pull_cost_9480, _push_pull_condition_9481)
            _frontier_stored_9473 = glam_release!(_frontier_stored_9473, glam_args)
            _frontier_stored_9474 = glam_release!(_frontier_stored_9474, glam_args)
            _push_pull_cost_9479 = glam_release!(_push_pull_cost_9479, glam_args)
            _push_pull_cost_9480 = glam_release!(_push_pull_cost_9480, glam_args)
            _unvisited_stored_9477 = glam_release!(_unvisited_stored_9477, glam_args)
            if _push_pull_condition_9481[]
                _push_pull_condition_9481 = glam_release!(_push_pull_condition_9481, glam_args)
                _frontier_stored_9512 = glam_dimension_size(frontier, 0)
                _frontier_stored_9513 = glam_dimension_size(frontier, 1)
                __frontier_9459_est_9515 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                __frontier_9459_use_dense_9511 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_9472_stored_9478, __G_T_9472_stored_9506, __G_T_9472_stored_9522, __frontier_9459_alt_9494, __frontier_9459_use_dense_9511, _G_T_9472, _G_stored_9475, _G_stored_9500, _G_stored_9514, _frontier_9459, _frontier_alt_9482, G, frontier, level, level_idx, unvisited, ) = kernel_6615f81f7aa44cf3ae48df48b6f8d9e9(_frontier_stored_9512, unvisited, _frontier_stored_9513, G, _G_stored_9514, __frontier_9459_alt_9494, __G_T_9472_stored_9478, __G_T_9472_stored_9506, __G_T_9472_stored_9522, _G_T_9472, _G_stored_9475, _G_stored_9500, _frontier_9459, _frontier_alt_9482, frontier, level, level_idx, __frontier_9459_est_9515, __frontier_9459_use_dense_9511)
                __frontier_9459_est_9515 = glam_release!(__frontier_9459_est_9515, glam_args)
                _frontier_stored_9512 = glam_release!(_frontier_stored_9512, glam_args)
                _frontier_stored_9513 = glam_release!(_frontier_stored_9513, glam_args)
                if __frontier_9459_use_dense_9511[]
                    ___frontier_9459_alt_9494_nnz_count_9498 = glam_release!(___frontier_9459_alt_9494_nnz_count_9498, glam_args)
                    __frontier_9459_alt_9494 = glam_release!(__frontier_9459_alt_9494, glam_args)
                    __frontier_9459_alt_9494 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(frontier, 0), finch_size(G, 1), ))
                    ___frontier_9459_alt_9494_nnz_count_9498 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    (__G_T_9472_stored_9478, __G_T_9472_stored_9506, __G_T_9472_stored_9522, __frontier_9459_alt_9494, _G_T_9472, _G_stored_9475, _G_stored_9500, _G_stored_9514, _frontier_9459, _frontier_alt_9482, G, frontier, level, level_idx, unvisited, ___frontier_9459_alt_9494_nnz_count_9498, ) = kernel_921469e9907e4dc7a00c554c1d7e42be(frontier, G, unvisited, __G_T_9472_stored_9478, __G_T_9472_stored_9506, __G_T_9472_stored_9522, _G_T_9472, _G_stored_9475, _G_stored_9500, _G_stored_9514, _frontier_9459, _frontier_alt_9482, level, level_idx, __frontier_9459_alt_9494, ___frontier_9459_alt_9494_nnz_count_9498, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(G, 1))
                    __frontier_9459_use_dense_9511 = glam_release!(__frontier_9459_use_dense_9511, glam_args)
                    ___frontier_9459_alt_9494_stored_9516 = glam_nnz(__frontier_9459_alt_9494, ___frontier_9459_alt_9494_nnz_count_9498, 0)
                    ___frontier_9459_alt_9494_stored_9517 = glam_nnz(__frontier_9459_alt_9494, ___frontier_9459_alt_9494_nnz_count_9498, 1)
                    __frontier_9459_use_dense_9511 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __frontier_9459_to_sparse_9518 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_9472_stored_9478, __G_T_9472_stored_9506, __G_T_9472_stored_9522, __frontier_9459_alt_9494, __frontier_9459_to_sparse_9518, __frontier_9459_use_dense_9511, _G_T_9472, _G_stored_9475, _G_stored_9500, _G_stored_9514, _frontier_9459, _frontier_alt_9482, G, frontier, level, level_idx, unvisited, ) = kernel_cc266590afbd405fa40ea9dc08e12475(___frontier_9459_alt_9494_stored_9516, ___frontier_9459_alt_9494_stored_9517, __frontier_9459_alt_9494, __G_T_9472_stored_9478, __G_T_9472_stored_9506, __G_T_9472_stored_9522, _G_T_9472, _G_stored_9475, _G_stored_9500, _G_stored_9514, _frontier_9459, _frontier_alt_9482, G, frontier, level, level_idx, unvisited, __frontier_9459_use_dense_9511, __frontier_9459_to_sparse_9518)
                    ___frontier_9459_alt_9494_stored_9516 = glam_release!(___frontier_9459_alt_9494_stored_9516, glam_args)
                    ___frontier_9459_alt_9494_stored_9517 = glam_release!(___frontier_9459_alt_9494_stored_9517, glam_args)
                    if __frontier_9459_to_sparse_9518[]
                        __frontier_9459_to_sparse_9518 = glam_release!(__frontier_9459_to_sparse_9518, glam_args)
                        _frontier_9459 = glam_release!(_frontier_9459, glam_args)
                        _frontier_9459 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(__frontier_9459_alt_9494, 0), finch_size(__frontier_9459_alt_9494, 1), ))
                        (__G_T_9472_stored_9478, __G_T_9472_stored_9506, __G_T_9472_stored_9522, __frontier_9459_alt_9494, __frontier_9459_use_dense_9511, _G_T_9472, _G_stored_9475, _G_stored_9500, _G_stored_9514, _frontier_9459, _frontier_alt_9482, G, frontier, level, level_idx, unvisited, ) = kernel_1575c43a7d1344a0a3b62f58ccb8ed06(__frontier_9459_alt_9494, __G_T_9472_stored_9478, __G_T_9472_stored_9506, __G_T_9472_stored_9522, __frontier_9459_use_dense_9511, _G_T_9472, _G_stored_9475, _G_stored_9500, _G_stored_9514, _frontier_alt_9482, G, frontier, level, level_idx, unvisited, _frontier_9459, finch_size(__frontier_9459_alt_9494, 0), finch_size(__frontier_9459_alt_9494, 1))
                    else
                        __frontier_9459_to_sparse_9518 = glam_release!(__frontier_9459_to_sparse_9518, glam_args)
                    end
                else
                    _frontier_9459 = glam_release!(_frontier_9459, glam_args)
                    _frontier_9459 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(frontier, 0), finch_size(G, 1), ))
                    (__G_T_9472_stored_9478, __G_T_9472_stored_9506, __G_T_9472_stored_9522, __frontier_9459_alt_9494, __frontier_9459_use_dense_9511, _G_T_9472, _G_stored_9475, _G_stored_9500, _G_stored_9514, _frontier_9459, _frontier_alt_9482, G, frontier, level, level_idx, unvisited, ) = kernel_5a4e3b7124814168acbfadccb2c5098e(frontier, G, unvisited, __G_T_9472_stored_9478, __G_T_9472_stored_9506, __G_T_9472_stored_9522, __frontier_9459_alt_9494, __frontier_9459_use_dense_9511, _G_T_9472, _G_stored_9475, _G_stored_9500, _G_stored_9514, _frontier_alt_9482, level, level_idx, _frontier_9459, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(G, 1))
                end
                __frontier_9459_in_dense_9497 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_9472_stored_9478, __G_T_9472_stored_9506, __G_T_9472_stored_9522, __frontier_9459_alt_9494, __frontier_9459_in_dense_9497, _G_T_9472, _G_stored_9475, _G_stored_9500, _G_stored_9514, _frontier_9459, _frontier_alt_9482, G, frontier, level, level_idx, unvisited, ) = kernel_ce4ccabf26cb48e9a3f23dc5c2997c9f(__frontier_9459_use_dense_9511, __G_T_9472_stored_9478, __G_T_9472_stored_9506, __G_T_9472_stored_9522, __frontier_9459_alt_9494, _G_T_9472, _G_stored_9475, _G_stored_9500, _G_stored_9514, _frontier_9459, _frontier_alt_9482, G, frontier, level, level_idx, unvisited, __frontier_9459_in_dense_9497)
                __frontier_9459_use_dense_9511 = glam_release!(__frontier_9459_use_dense_9511, glam_args)
            else
                _push_pull_condition_9481 = glam_release!(_push_pull_condition_9481, glam_args)
                _frontier_stored_9520 = glam_dimension_size(frontier, 0)
                _frontier_stored_9521 = glam_dimension_size(frontier, 1)
                __frontier_9459_est_9523 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                __frontier_9459_use_dense_9519 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_9472_stored_9478, __G_T_9472_stored_9506, __G_T_9472_stored_9522, __frontier_9459_alt_9494, __frontier_9459_use_dense_9519, _G_T_9472, _G_stored_9475, _G_stored_9500, _G_stored_9514, _frontier_9459, _frontier_alt_9482, G, frontier, level, level_idx, unvisited, ) = kernel_37746134af744e8fb1975d8392d5c57f(_frontier_stored_9520, unvisited, _G_T_9472, _frontier_stored_9521, __G_T_9472_stored_9522, frontier, __frontier_9459_alt_9494, __G_T_9472_stored_9478, __G_T_9472_stored_9506, _G_stored_9475, _G_stored_9500, _G_stored_9514, _frontier_9459, _frontier_alt_9482, G, level, level_idx, __frontier_9459_est_9523, __frontier_9459_use_dense_9519)
                __frontier_9459_est_9523 = glam_release!(__frontier_9459_est_9523, glam_args)
                _frontier_stored_9520 = glam_release!(_frontier_stored_9520, glam_args)
                _frontier_stored_9521 = glam_release!(_frontier_stored_9521, glam_args)
                if __frontier_9459_use_dense_9519[]
                    ___frontier_9459_alt_9494_nnz_count_9498 = glam_release!(___frontier_9459_alt_9494_nnz_count_9498, glam_args)
                    __frontier_9459_alt_9494 = glam_release!(__frontier_9459_alt_9494, glam_args)
                    __frontier_9459_alt_9494 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(frontier, 0), finch_size(_G_T_9472, 0), ))
                    ___frontier_9459_alt_9494_nnz_count_9498 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    _short_circuit_10929 = Finch.ShortCircuitScalar{false, Bool}()
                    (__G_T_9472_stored_9478, __G_T_9472_stored_9506, __G_T_9472_stored_9522, __frontier_9459_alt_9494, _G_T_9472, _G_stored_9475, _G_stored_9500, _G_stored_9514, _frontier_9459, _frontier_alt_9482, G, frontier, level, level_idx, unvisited, ___frontier_9459_alt_9494_nnz_count_9498, ) = kernel_3b94f86275814f00826771d0a10d27ce(frontier, _G_T_9472, unvisited, __G_T_9472_stored_9478, __G_T_9472_stored_9506, __G_T_9472_stored_9522, _G_stored_9475, _G_stored_9500, _G_stored_9514, _frontier_9459, _frontier_alt_9482, G, level, level_idx, __frontier_9459_alt_9494, ___frontier_9459_alt_9494_nnz_count_9498, _short_circuit_10929, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(_G_T_9472, 0))
                    __frontier_9459_use_dense_9519 = glam_release!(__frontier_9459_use_dense_9519, glam_args)
                    _short_circuit_10929 = glam_release!(_short_circuit_10929, glam_args)
                    ___frontier_9459_alt_9494_stored_9524 = glam_nnz(__frontier_9459_alt_9494, ___frontier_9459_alt_9494_nnz_count_9498, 0)
                    ___frontier_9459_alt_9494_stored_9525 = glam_nnz(__frontier_9459_alt_9494, ___frontier_9459_alt_9494_nnz_count_9498, 1)
                    __frontier_9459_use_dense_9519 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __frontier_9459_to_sparse_9526 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_9472_stored_9478, __G_T_9472_stored_9506, __G_T_9472_stored_9522, __frontier_9459_alt_9494, __frontier_9459_to_sparse_9526, __frontier_9459_use_dense_9519, _G_T_9472, _G_stored_9475, _G_stored_9500, _G_stored_9514, _frontier_9459, _frontier_alt_9482, G, frontier, level, level_idx, unvisited, ) = kernel_cc266590afbd405fa40ea9dc08e12475(___frontier_9459_alt_9494_stored_9524, ___frontier_9459_alt_9494_stored_9525, __frontier_9459_alt_9494, __G_T_9472_stored_9478, __G_T_9472_stored_9506, __G_T_9472_stored_9522, _G_T_9472, _G_stored_9475, _G_stored_9500, _G_stored_9514, _frontier_9459, _frontier_alt_9482, G, frontier, level, level_idx, unvisited, __frontier_9459_use_dense_9519, __frontier_9459_to_sparse_9526)
                    ___frontier_9459_alt_9494_stored_9524 = glam_release!(___frontier_9459_alt_9494_stored_9524, glam_args)
                    ___frontier_9459_alt_9494_stored_9525 = glam_release!(___frontier_9459_alt_9494_stored_9525, glam_args)
                    if __frontier_9459_to_sparse_9526[]
                        __frontier_9459_to_sparse_9526 = glam_release!(__frontier_9459_to_sparse_9526, glam_args)
                        _frontier_9459 = glam_release!(_frontier_9459, glam_args)
                        _frontier_9459 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(__frontier_9459_alt_9494, 0), finch_size(__frontier_9459_alt_9494, 1), ))
                        (__G_T_9472_stored_9478, __G_T_9472_stored_9506, __G_T_9472_stored_9522, __frontier_9459_alt_9494, __frontier_9459_use_dense_9519, _G_T_9472, _G_stored_9475, _G_stored_9500, _G_stored_9514, _frontier_9459, _frontier_alt_9482, G, frontier, level, level_idx, unvisited, ) = kernel_1575c43a7d1344a0a3b62f58ccb8ed06(__frontier_9459_alt_9494, __G_T_9472_stored_9478, __G_T_9472_stored_9506, __G_T_9472_stored_9522, __frontier_9459_use_dense_9519, _G_T_9472, _G_stored_9475, _G_stored_9500, _G_stored_9514, _frontier_alt_9482, G, frontier, level, level_idx, unvisited, _frontier_9459, finch_size(__frontier_9459_alt_9494, 0), finch_size(__frontier_9459_alt_9494, 1))
                    else
                        __frontier_9459_to_sparse_9526 = glam_release!(__frontier_9459_to_sparse_9526, glam_args)
                    end
                else
                    _frontier_9459 = glam_release!(_frontier_9459, glam_args)
                    _frontier_9459 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(frontier, 0), finch_size(_G_T_9472, 0), ))
                    _short_circuit_10983 = Finch.ShortCircuitScalar{false, Bool}()
                    (__G_T_9472_stored_9478, __G_T_9472_stored_9506, __G_T_9472_stored_9522, __frontier_9459_alt_9494, __frontier_9459_use_dense_9519, _G_T_9472, _G_stored_9475, _G_stored_9500, _G_stored_9514, _frontier_9459, _frontier_alt_9482, G, frontier, level, level_idx, unvisited, ) = kernel_8e86bb77f76a44fbad7147a78027eba9(frontier, _G_T_9472, unvisited, __G_T_9472_stored_9478, __G_T_9472_stored_9506, __G_T_9472_stored_9522, __frontier_9459_alt_9494, __frontier_9459_use_dense_9519, _G_stored_9475, _G_stored_9500, _G_stored_9514, _frontier_alt_9482, G, level, level_idx, _frontier_9459, _short_circuit_10983, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(_G_T_9472, 0))
                    _short_circuit_10983 = glam_release!(_short_circuit_10983, glam_args)
                end
                __frontier_9459_in_dense_9497 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_9472_stored_9478, __G_T_9472_stored_9506, __G_T_9472_stored_9522, __frontier_9459_alt_9494, __frontier_9459_in_dense_9497, _G_T_9472, _G_stored_9475, _G_stored_9500, _G_stored_9514, _frontier_9459, _frontier_alt_9482, G, frontier, level, level_idx, unvisited, ) = kernel_ce4ccabf26cb48e9a3f23dc5c2997c9f(__frontier_9459_use_dense_9519, __G_T_9472_stored_9478, __G_T_9472_stored_9506, __G_T_9472_stored_9522, __frontier_9459_alt_9494, _G_T_9472, _G_stored_9475, _G_stored_9500, _G_stored_9514, _frontier_9459, _frontier_alt_9482, G, frontier, level, level_idx, unvisited, __frontier_9459_in_dense_9497)
                __frontier_9459_use_dense_9519 = glam_release!(__frontier_9459_use_dense_9519, glam_args)
            end
        end
        if __frontier_9459_in_dense_9497[]
            __frontier_9459_stored_9488 = glam_nnz(__frontier_9459_alt_9494, ___frontier_9459_alt_9494_nnz_count_9498, 0)
            __frontier_9459_stored_9489 = glam_nnz(__frontier_9459_alt_9494, ___frontier_9459_alt_9494_nnz_count_9498, 1)
            _frontier_est_9490 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _frontier_use_dense_9487 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__G_T_9472_stored_9478, __G_T_9472_stored_9506, __G_T_9472_stored_9522, __frontier_9459_alt_9494, __frontier_9459_in_dense_9497, _G_T_9472, _G_stored_9475, _G_stored_9500, _G_stored_9514, _frontier_9459, _frontier_alt_9482, _frontier_use_dense_9487, G, frontier, level, level_idx, unvisited, ) = kernel_0c82be7c53eb4cc1a68cccb9c46e4913(__frontier_9459_stored_9488, __frontier_9459_stored_9489, _frontier_alt_9482, __G_T_9472_stored_9478, __G_T_9472_stored_9506, __G_T_9472_stored_9522, __frontier_9459_alt_9494, __frontier_9459_in_dense_9497, _G_T_9472, _G_stored_9475, _G_stored_9500, _G_stored_9514, _frontier_9459, G, frontier, level, level_idx, unvisited, _frontier_est_9490, _frontier_use_dense_9487)
            __frontier_9459_stored_9488 = glam_release!(__frontier_9459_stored_9488, glam_args)
            __frontier_9459_stored_9489 = glam_release!(__frontier_9459_stored_9489, glam_args)
            _frontier_est_9490 = glam_release!(_frontier_est_9490, glam_args)
            if _frontier_use_dense_9487[]
                __frontier_alt_9482_nnz_count_9486 = glam_release!(__frontier_alt_9482_nnz_count_9486, glam_args)
                _frontier_alt_9482 = glam_release!(_frontier_alt_9482, glam_args)
                _frontier_alt_9482 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(__frontier_9459_alt_9494, 0), finch_size(__frontier_9459_alt_9494, 1), ))
                __frontier_alt_9482_nnz_count_9486 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                (__G_T_9472_stored_9478, __G_T_9472_stored_9506, __G_T_9472_stored_9522, __frontier_9459_alt_9494, __frontier_9459_in_dense_9497, _G_T_9472, _G_stored_9475, _G_stored_9500, _G_stored_9514, _frontier_9459, _frontier_alt_9482, G, frontier, level, level_idx, unvisited, __frontier_alt_9482_nnz_count_9486, ) = kernel_1509f609de08493eb5f50e9e75a3be73(__frontier_9459_alt_9494, __G_T_9472_stored_9478, __G_T_9472_stored_9506, __G_T_9472_stored_9522, __frontier_9459_in_dense_9497, _G_T_9472, _G_stored_9475, _G_stored_9500, _G_stored_9514, _frontier_9459, G, frontier, level, level_idx, unvisited, _frontier_alt_9482, __frontier_alt_9482_nnz_count_9486, finch_size(__frontier_9459_alt_9494, 0), finch_size(__frontier_9459_alt_9494, 1))
                _frontier_use_dense_9487 = glam_release!(_frontier_use_dense_9487, glam_args)
                __frontier_alt_9482_stored_9491 = glam_nnz(_frontier_alt_9482, __frontier_alt_9482_nnz_count_9486, 0)
                __frontier_alt_9482_stored_9492 = glam_nnz(_frontier_alt_9482, __frontier_alt_9482_nnz_count_9486, 1)
                _frontier_use_dense_9487 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _frontier_to_sparse_9493 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_9472_stored_9478, __G_T_9472_stored_9506, __G_T_9472_stored_9522, __frontier_9459_alt_9494, __frontier_9459_in_dense_9497, _G_T_9472, _G_stored_9475, _G_stored_9500, _G_stored_9514, _frontier_9459, _frontier_alt_9482, _frontier_to_sparse_9493, _frontier_use_dense_9487, G, frontier, level, level_idx, unvisited, ) = kernel_56698793a9b74d76a17a333a33e02f22(__frontier_alt_9482_stored_9491, __frontier_alt_9482_stored_9492, _frontier_alt_9482, __G_T_9472_stored_9478, __G_T_9472_stored_9506, __G_T_9472_stored_9522, __frontier_9459_alt_9494, __frontier_9459_in_dense_9497, _G_T_9472, _G_stored_9475, _G_stored_9500, _G_stored_9514, _frontier_9459, G, frontier, level, level_idx, unvisited, _frontier_use_dense_9487, _frontier_to_sparse_9493)
                __frontier_alt_9482_stored_9491 = glam_release!(__frontier_alt_9482_stored_9491, glam_args)
                __frontier_alt_9482_stored_9492 = glam_release!(__frontier_alt_9482_stored_9492, glam_args)
                if _frontier_to_sparse_9493[]
                    _frontier_to_sparse_9493 = glam_release!(_frontier_to_sparse_9493, glam_args)
                    frontier = glam_release!(frontier, glam_args)
                    frontier = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(__frontier_9459_alt_9494, 0), finch_size(__frontier_9459_alt_9494, 1), ))
                    (__G_T_9472_stored_9478, __G_T_9472_stored_9506, __G_T_9472_stored_9522, __frontier_9459_alt_9494, __frontier_9459_in_dense_9497, _G_T_9472, _G_stored_9475, _G_stored_9500, _G_stored_9514, _frontier_9459, _frontier_alt_9482, _frontier_use_dense_9487, G, frontier, level, level_idx, unvisited, ) = kernel_4aea44b5688647b78dc4435a6e205b26(__frontier_9459_alt_9494, __G_T_9472_stored_9478, __G_T_9472_stored_9506, __G_T_9472_stored_9522, __frontier_9459_in_dense_9497, _G_T_9472, _G_stored_9475, _G_stored_9500, _G_stored_9514, _frontier_9459, _frontier_alt_9482, _frontier_use_dense_9487, G, level, level_idx, unvisited, frontier, finch_size(__frontier_9459_alt_9494, 0), finch_size(__frontier_9459_alt_9494, 1))
                else
                    _frontier_to_sparse_9493 = glam_release!(_frontier_to_sparse_9493, glam_args)
                end
            else
                frontier = glam_release!(frontier, glam_args)
                frontier = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(__frontier_9459_alt_9494, 0), finch_size(__frontier_9459_alt_9494, 1), ))
                (__G_T_9472_stored_9478, __G_T_9472_stored_9506, __G_T_9472_stored_9522, __frontier_9459_alt_9494, __frontier_9459_in_dense_9497, _G_T_9472, _G_stored_9475, _G_stored_9500, _G_stored_9514, _frontier_9459, _frontier_alt_9482, _frontier_use_dense_9487, G, frontier, level, level_idx, unvisited, ) = kernel_4aea44b5688647b78dc4435a6e205b26(__frontier_9459_alt_9494, __G_T_9472_stored_9478, __G_T_9472_stored_9506, __G_T_9472_stored_9522, __frontier_9459_in_dense_9497, _G_T_9472, _G_stored_9475, _G_stored_9500, _G_stored_9514, _frontier_9459, _frontier_alt_9482, _frontier_use_dense_9487, G, level, level_idx, unvisited, frontier, finch_size(__frontier_9459_alt_9494, 0), finch_size(__frontier_9459_alt_9494, 1))
            end
        else
            __frontier_9459_stored_9488 = glam_dimension_size(_frontier_9459, 0)
            __frontier_9459_stored_9489 = glam_dimension_size(_frontier_9459, 1)
            _frontier_est_9490 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _frontier_use_dense_9487 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__G_T_9472_stored_9478, __G_T_9472_stored_9506, __G_T_9472_stored_9522, __frontier_9459_alt_9494, __frontier_9459_in_dense_9497, _G_T_9472, _G_stored_9475, _G_stored_9500, _G_stored_9514, _frontier_9459, _frontier_alt_9482, _frontier_use_dense_9487, G, frontier, level, level_idx, unvisited, ) = kernel_0c82be7c53eb4cc1a68cccb9c46e4913(__frontier_9459_stored_9488, __frontier_9459_stored_9489, _frontier_alt_9482, __G_T_9472_stored_9478, __G_T_9472_stored_9506, __G_T_9472_stored_9522, __frontier_9459_alt_9494, __frontier_9459_in_dense_9497, _G_T_9472, _G_stored_9475, _G_stored_9500, _G_stored_9514, _frontier_9459, G, frontier, level, level_idx, unvisited, _frontier_est_9490, _frontier_use_dense_9487)
            __frontier_9459_stored_9488 = glam_release!(__frontier_9459_stored_9488, glam_args)
            __frontier_9459_stored_9489 = glam_release!(__frontier_9459_stored_9489, glam_args)
            _frontier_est_9490 = glam_release!(_frontier_est_9490, glam_args)
            if _frontier_use_dense_9487[]
                __frontier_alt_9482_nnz_count_9486 = glam_release!(__frontier_alt_9482_nnz_count_9486, glam_args)
                _frontier_alt_9482 = glam_release!(_frontier_alt_9482, glam_args)
                _frontier_alt_9482 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_frontier_9459, 0), finch_size(_frontier_9459, 1), ))
                __frontier_alt_9482_nnz_count_9486 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                (__G_T_9472_stored_9478, __G_T_9472_stored_9506, __G_T_9472_stored_9522, __frontier_9459_alt_9494, __frontier_9459_in_dense_9497, _G_T_9472, _G_stored_9475, _G_stored_9500, _G_stored_9514, _frontier_9459, _frontier_alt_9482, G, frontier, level, level_idx, unvisited, __frontier_alt_9482_nnz_count_9486, ) = kernel_0ca4706807c641ca92af25612d5c9ea7(_frontier_9459, __G_T_9472_stored_9478, __G_T_9472_stored_9506, __G_T_9472_stored_9522, __frontier_9459_alt_9494, __frontier_9459_in_dense_9497, _G_T_9472, _G_stored_9475, _G_stored_9500, _G_stored_9514, G, frontier, level, level_idx, unvisited, _frontier_alt_9482, __frontier_alt_9482_nnz_count_9486, finch_size(_frontier_9459, 0), finch_size(_frontier_9459, 1))
                _frontier_use_dense_9487 = glam_release!(_frontier_use_dense_9487, glam_args)
                __frontier_alt_9482_stored_9491 = glam_nnz(_frontier_alt_9482, __frontier_alt_9482_nnz_count_9486, 0)
                __frontier_alt_9482_stored_9492 = glam_nnz(_frontier_alt_9482, __frontier_alt_9482_nnz_count_9486, 1)
                _frontier_use_dense_9487 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _frontier_to_sparse_9493 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_9472_stored_9478, __G_T_9472_stored_9506, __G_T_9472_stored_9522, __frontier_9459_alt_9494, __frontier_9459_in_dense_9497, _G_T_9472, _G_stored_9475, _G_stored_9500, _G_stored_9514, _frontier_9459, _frontier_alt_9482, _frontier_to_sparse_9493, _frontier_use_dense_9487, G, frontier, level, level_idx, unvisited, ) = kernel_56698793a9b74d76a17a333a33e02f22(__frontier_alt_9482_stored_9491, __frontier_alt_9482_stored_9492, _frontier_alt_9482, __G_T_9472_stored_9478, __G_T_9472_stored_9506, __G_T_9472_stored_9522, __frontier_9459_alt_9494, __frontier_9459_in_dense_9497, _G_T_9472, _G_stored_9475, _G_stored_9500, _G_stored_9514, _frontier_9459, G, frontier, level, level_idx, unvisited, _frontier_use_dense_9487, _frontier_to_sparse_9493)
                __frontier_alt_9482_stored_9491 = glam_release!(__frontier_alt_9482_stored_9491, glam_args)
                __frontier_alt_9482_stored_9492 = glam_release!(__frontier_alt_9482_stored_9492, glam_args)
                if _frontier_to_sparse_9493[]
                    _frontier_to_sparse_9493 = glam_release!(_frontier_to_sparse_9493, glam_args)
                    frontier = glam_release!(frontier, glam_args)
                    frontier = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_frontier_alt_9482, 0), finch_size(_frontier_alt_9482, 1), ))
                    (__G_T_9472_stored_9478, __G_T_9472_stored_9506, __G_T_9472_stored_9522, __frontier_9459_alt_9494, __frontier_9459_in_dense_9497, _G_T_9472, _G_stored_9475, _G_stored_9500, _G_stored_9514, _frontier_9459, _frontier_alt_9482, _frontier_use_dense_9487, G, frontier, level, level_idx, unvisited, ) = kernel_3230d36ac4a7469c80df07fd00537899(_frontier_alt_9482, __G_T_9472_stored_9478, __G_T_9472_stored_9506, __G_T_9472_stored_9522, __frontier_9459_alt_9494, __frontier_9459_in_dense_9497, _G_T_9472, _G_stored_9475, _G_stored_9500, _G_stored_9514, _frontier_9459, _frontier_use_dense_9487, G, level, level_idx, unvisited, frontier, finch_size(_frontier_alt_9482, 0), finch_size(_frontier_alt_9482, 1))
                else
                    _frontier_to_sparse_9493 = glam_release!(_frontier_to_sparse_9493, glam_args)
                end
            else
                frontier = glam_release!(frontier, glam_args)
                frontier = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_frontier_9459, 0), finch_size(_frontier_9459, 1), ))
                (__G_T_9472_stored_9478, __G_T_9472_stored_9506, __G_T_9472_stored_9522, __frontier_9459_alt_9494, __frontier_9459_in_dense_9497, _G_T_9472, _G_stored_9475, _G_stored_9500, _G_stored_9514, _frontier_9459, _frontier_alt_9482, _frontier_use_dense_9487, G, frontier, level, level_idx, unvisited, ) = kernel_f10268ba681941af8f81957758b24231(_frontier_9459, __G_T_9472_stored_9478, __G_T_9472_stored_9506, __G_T_9472_stored_9522, __frontier_9459_alt_9494, __frontier_9459_in_dense_9497, _G_T_9472, _G_stored_9475, _G_stored_9500, _G_stored_9514, _frontier_alt_9482, _frontier_use_dense_9487, G, level, level_idx, unvisited, frontier, finch_size(_frontier_9459, 0), finch_size(_frontier_9459, 1))
            end
        end
        _frontier_in_dense_9485 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (__G_T_9472_stored_9478, __G_T_9472_stored_9506, __G_T_9472_stored_9522, __frontier_9459_alt_9494, __frontier_9459_in_dense_9497, _G_T_9472, _G_stored_9475, _G_stored_9500, _G_stored_9514, _frontier_9459, _frontier_alt_9482, _frontier_in_dense_9485, _frontier_use_dense_9487, G, frontier, level, level_idx, unvisited, ) = kernel_9f0112397def4b29a5a3dd1941b3227c(_frontier_use_dense_9487, level_idx, __G_T_9472_stored_9478, __G_T_9472_stored_9506, __G_T_9472_stored_9522, __frontier_9459_alt_9494, __frontier_9459_in_dense_9497, _G_T_9472, _G_stored_9475, _G_stored_9500, _G_stored_9514, _frontier_9459, _frontier_alt_9482, G, frontier, level, unvisited, _frontier_in_dense_9485)
        if _frontier_use_dense_9487[]
            _frontier_use_dense_9487 = glam_release!(_frontier_use_dense_9487, glam_args)
            __frontier_alt_9482_stored_9528 = glam_nnz(_frontier_alt_9482, __frontier_alt_9482_nnz_count_9486, 1)
            nonempty = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__G_T_9472_stored_9478, __G_T_9472_stored_9506, __G_T_9472_stored_9522, __frontier_9459_alt_9494, __frontier_9459_in_dense_9497, _G_T_9472, _G_stored_9475, _G_stored_9500, _G_stored_9514, _frontier_9459, _frontier_alt_9482, _frontier_in_dense_9485, G, frontier, level, level_idx, nonempty, unvisited, ) = kernel_f6aece7925ef4de99ce66264fd6a9c6e(__frontier_alt_9482_stored_9528, __G_T_9472_stored_9478, __G_T_9472_stored_9506, __G_T_9472_stored_9522, __frontier_9459_alt_9494, __frontier_9459_in_dense_9497, _G_T_9472, _G_stored_9475, _G_stored_9500, _G_stored_9514, _frontier_9459, _frontier_alt_9482, _frontier_in_dense_9485, G, frontier, level, level_idx, unvisited, nonempty)
            __frontier_alt_9482_stored_9528 = glam_release!(__frontier_alt_9482_stored_9528, glam_args)
        else
            _frontier_use_dense_9487 = glam_release!(_frontier_use_dense_9487, glam_args)
            nonempty = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__G_T_9472_stored_9478, __G_T_9472_stored_9506, __G_T_9472_stored_9522, __frontier_9459_alt_9494, __frontier_9459_in_dense_9497, _G_T_9472, _G_stored_9475, _G_stored_9500, _G_stored_9514, _frontier_9459, _frontier_alt_9482, _frontier_in_dense_9485, G, frontier, level, level_idx, nonempty, unvisited, ) = kernel_9fac76a97fba46e2bb72f72979436f0f(frontier, __G_T_9472_stored_9478, __G_T_9472_stored_9506, __G_T_9472_stored_9522, __frontier_9459_alt_9494, __frontier_9459_in_dense_9497, _G_T_9472, _G_stored_9475, _G_stored_9500, _G_stored_9514, _frontier_9459, _frontier_alt_9482, _frontier_in_dense_9485, G, level, level_idx, unvisited, nonempty, finch_size(frontier, 0), finch_size(frontier, 1))
        end
    end
    nonempty = glam_release!(nonempty, glam_args)
    ___frontier_9459_alt_9494_nnz_count_9498 = glam_release!(___frontier_9459_alt_9494_nnz_count_9498, glam_args)
    __G_T_9472_stored_9478 = glam_release!(__G_T_9472_stored_9478, glam_args)
    __G_T_9472_stored_9506 = glam_release!(__G_T_9472_stored_9506, glam_args)
    __G_T_9472_stored_9522 = glam_release!(__G_T_9472_stored_9522, glam_args)
    __frontier_9459_alt_9494 = glam_release!(__frontier_9459_alt_9494, glam_args)
    __frontier_alt_9482_nnz_count_9486 = glam_release!(__frontier_alt_9482_nnz_count_9486, glam_args)
    _G_T_9472 = glam_release!(_G_T_9472, glam_args)
    _G_stored_9475 = glam_release!(_G_stored_9475, glam_args)
    _G_stored_9500 = glam_release!(_G_stored_9500, glam_args)
    _G_stored_9514 = glam_release!(_G_stored_9514, glam_args)
    _frontier_9459 = glam_release!(_frontier_9459, glam_args)
    _frontier_alt_9482 = glam_release!(_frontier_alt_9482, glam_args)
    _unvisited_nnz_count_9476 = glam_release!(_unvisited_nnz_count_9476, glam_args)
    frontier = glam_release!(frontier, glam_args)
    level_idx = glam_release!(level_idx, glam_args)
    unvisited = glam_release!(unvisited, glam_args)
    if _frontier_in_dense_9485[]
        _frontier_in_dense_9485 = glam_release!(_frontier_in_dense_9485, glam_args)
    else
        _frontier_in_dense_9485 = glam_release!(_frontier_in_dense_9485, glam_args)
    end
    if __frontier_9459_in_dense_9497[]
        __frontier_9459_in_dense_9497 = glam_release!(__frontier_9459_in_dense_9497, glam_args)
    else
        __frontier_9459_in_dense_9497 = glam_release!(__frontier_9459_in_dense_9497, glam_args)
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
