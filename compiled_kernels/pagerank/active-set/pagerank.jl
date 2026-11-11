module Glam_pagerank

using Finch

const GLAM_ARG_NAMES = ("G", "damping", "tolerance", "max_iter", )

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
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), damping :: FiberTensorFType(ElementLevelFType(fv=0.0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), #init_arg#24419 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#24419, G, damping, max_iter, tolerance
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Scalar{0, Int64}(0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0, Int64}(0)
    Finch.@finch_kernel function kernel_2f36f17c470b4680a4fee539b7bee0de_scalars(v0,v1,v2,v3,v4)
        v4[] := finch_size(v0,0)
        return v4,v0,v1,v2,v3
    end
end)

function kernel_2f36f17c470b4680a4fee539b7bee0de(v0, v1, v2, v3, v4)
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0, Int64}(glam_scalar_value(v4))
    glam_results = kernel_2f36f17c470b4680a4fee539b7bee0de_scalars(v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    return map(x -> x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 1
# arguments: degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), damping :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), #degree#24416 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), #rank#24417 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), rank_diff :: FiberTensorFType(ElementLevelFType(fv=0.0)), iter :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#24425 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #condition#24425, #degree#24416, #rank#24417, G, degree, iter, max_iter, rank, teleport, tolerance
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v4 = Finch.Scalar{0, Int64}(0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = Finch.Scalar{false, Bool}(false)
        v12 = 1
        v15 = 1
    Finch.@finch_kernel function kernel_74f94cce8cdd435597bdfcf01833483e_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v15)
        for v18 = 1:v12
            v6[v18] := (max(v0[v18],1) / v1[])
        end
        v0 .= 0.0
        for v19 = 1:v12
            v0[v19] <<Finch.initwrite(0.0)>>= v6[v19]
        end
        v7[] := ((1.0 - v1[]) / finch_size(v2,0))
        for v20 = 1:v15
            v3[v20] := 1.0
        end
        for v21 = 1:v15
            v8[v21] := (v3[v21] / finch_size(v2,0))
        end
        v3 .= 0.0
        for v22 = 1:v15
            v3[v22] <<Finch.initwrite(0.0)>>= v8[v22]
        end
        v9[] := 1.0
        v10[] := 0
        v11[] := Finch.and((v10[] < v4[]),(v9[] > v5[]))
        return v11,v6,v8,v2,v0,v10,v4,v3,v7,v5
    end
end)

function kernel_74f94cce8cdd435597bdfcf01833483e(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v15)
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v4 = Finch.Scalar{0, Int64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_results = kernel_74f94cce8cdd435597bdfcf01833483e_scalars(v0, glam_s_v1, v2, v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, v12, v15)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    return map(x -> x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v7 ? v7 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 2
# arguments: #rank#24417 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #degree#24416 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#24426 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #init_arg#24434 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#24434, #rank#24417, #weight_prev#24426, G, degree, iter, max_iter, teleport, tolerance, weight
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v4 = Finch.Scalar{0, Int64}(0)
        v5 = Finch.Scalar{0, Int64}(0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = 1
    Finch.@finch_kernel function kernel_46b7ef20254c4b6a8a04209bdd9e885c_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        for v18 = 1:v11
            v8[v18] := (v0[v18] / v1[v18])
        end
        v9 .= 0.0
        for v19 = 1:v11
            v9[v19] <<Finch.initwrite(0.0)>>= v8[v19]
        end
        v10[] := finch_size(v8,0)
        return v10,v0,v9,v2,v3,v4,v5,v6,v7,v8
    end
end)

function kernel_46b7ef20254c4b6a8a04209bdd9e885c(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11)
    glam_s_v4 = Finch.Scalar{0, Int64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0, Int64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_results = kernel_46b7ef20254c4b6a8a04209bdd9e885c_scalars(v0, v1, v2, v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, v9, glam_s_v10, v11)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v10, glam_s_v10)
    return map(x -> x === glam_s_v10 ? v10 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 3
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), #rank#24417 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#24427 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #weight_prev#24426 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), new_rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #new_rank#24418 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), rank_diff :: FiberTensorFType(ElementLevelFType(fv=0.0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #condition#24425 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#24433 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #active#24427, #condition#24425, #init_arg#24433, #new_rank#24418, #new_rank_last#24428, #weight_prev#24426, G, degree, iter, max_iter, rank, teleport, tolerance
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v4 = Finch.Scalar{0, Int64}(0)
        v5 = Finch.Scalar{0, Int64}(0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v14 = Finch.Scalar{false, Bool}(false)
        v15 = Finch.Scalar{0, Int64}(0)
        v16 = 1
        v17 = 1
    Finch.@finch_kernel function kernel_65fb0fcf06a9431893a9e88666337c7d_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v10 .= 0.0
        for v26 = 1:v16
            let v27 = v1[v26]
                if !isequal(v27,0.0)
                    for v28 = 1:v17
                        v10[v28] += (v0[v28,v26] * v27)
                    end
                end
            end
        end
        for v29 = 1:v17
            v11[v29] := (v10[v29] + v2[])
        end
        v12 .= 0.0
        v13 .= 0.0
        for v30 = 1:v17
            let v31 = v11[v30]
                v12[] += abs((v3[v30] - v31))
                v13[v30] <<Finch.initwrite(0.0)>>= v31
            end
        end
        v4[] += 1
        v14[] := Finch.and((v4[] < v5[]),(v12[] > v6[]))
        v15[] := finch_size(v11,0)
        return v7,v14,v15,v11,v10,v8,v0,v9,v4,v5,v13,v2,v6
    end
end)

function kernel_65fb0fcf06a9431893a9e88666337c7d(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17)
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v4 = Finch.Scalar{0, Int64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0, Int64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v14 = Finch.Scalar{false, Bool}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{0, Int64}(glam_scalar_value(v15))
    glam_results = kernel_65fb0fcf06a9431893a9e88666337c7d_scalars(v0, v1, glam_s_v2, v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, v8, v9, v10, v11, glam_s_v12, v13, glam_s_v14, glam_s_v15, v16, v17)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v15, glam_s_v15)
    return map(x -> x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v12 ? v12 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 4
# arguments: #active_result#24432 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active#24427 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #condition#24425 :: FiberTensorFType(ElementLevelFType(fv=False)), #new_rank#24418 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #new_rank_last#24428 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#24426 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), #init_arg#24436 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #active#24427, #active_result#24432, #condition#24425, #init_arg#24436, #new_rank#24418, #new_rank_last#24428, #weight_prev#24426, G, degree, iter, max_iter, rank, teleport, tolerance
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Scalar{false, Bool}(false)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v8 = Finch.Scalar{0, Int64}(0)
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0, Int64}(0)
    Finch.@finch_kernel function kernel_144d3d6370314bbc8673b36db9cc4303_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v13[] := finch_size(v0,0)
        return v1,v0,v2,v13,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12
    end
end)

function kernel_144d3d6370314bbc8673b36db9cc4303(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_results = kernel_144d3d6370314bbc8673b36db9cc4303_scalars(v0, v1, glam_s_v2, v3, v4, v5, v6, v7, glam_s_v8, glam_s_v9, v10, glam_s_v11, glam_s_v12, glam_s_v13)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    return map(x -> x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 5
# arguments: #active#24427 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##active_result#24432_alt#24435 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #active_result#24432 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #condition#24425 :: FiberTensorFType(ElementLevelFType(fv=False)), #new_rank#24418 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #new_rank_last#24428 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#24426 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active_result#24432_in_dense#24437 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#24447 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##active_result#24432_alt#24435, ##active_result#24432_in_dense#24437, #active#24427, #active_result#24432, #condition#24425, #init_arg#24447, #new_rank#24418, #new_rank_last#24428, #weight_prev#24426, G, degree, iter, max_iter, rank, teleport, tolerance
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Scalar{false, Bool}(false)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{false, Bool}(false)
        v15 = Finch.Scalar{0, Int64}(0)
    Finch.@finch_kernel function kernel_bdc50bedefd44d5e96951122002f38e3_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v14[] := true
        v15[] := finch_size(v0,0)
        return v1,v14,v0,v2,v3,v15,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13
    end
end)

function kernel_bdc50bedefd44d5e96951122002f38e3(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15)
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{false, Bool}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{0, Int64}(glam_scalar_value(v15))
    glam_results = kernel_bdc50bedefd44d5e96951122002f38e3_scalars(v0, v1, v2, glam_s_v3, v4, v5, v6, v7, v8, glam_s_v9, glam_s_v10, v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v15, glam_s_v15)
    return map(x -> x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 6
# arguments: ##active#24427_alt#24446 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#24432_alt#24435 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#24432_in_dense#24437 :: FiberTensorFType(ElementLevelFType(fv=False)), #active#24427 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#24432 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #condition#24425 :: FiberTensorFType(ElementLevelFType(fv=False)), #new_rank#24418 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #new_rank_last#24428 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#24426 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#24427_in_dense#24448 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#24427_alt#24446, ##active#24427_in_dense#24448, ##active_result#24432_alt#24435, ##active_result#24432_in_dense#24437, #active#24427, #active_result#24432, #condition#24425, #new_rank#24418, #new_rank_last#24428, #weight_prev#24426, G, degree, iter, max_iter, rank, teleport, tolerance
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Scalar{false, Bool}(false)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v5 = Finch.Scalar{false, Bool}(false)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v11 = Finch.Scalar{0, Int64}(0)
        v12 = Finch.Scalar{0, Int64}(0)
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Scalar{0.0, Float64}(0.0)
        v16 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_14d905edf0294266a451b94c13e8679e_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v16[] := true
        return v0,v16,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

function kernel_14d905edf0294266a451b94c13e8679e(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v15))
    glam_s_v16 = Finch.Scalar{false, Bool}(glam_scalar_value(v16))
    glam_results = kernel_14d905edf0294266a451b94c13e8679e_scalars(v0, v1, glam_s_v2, v3, v4, glam_s_v5, v6, v7, v8, v9, v10, glam_s_v11, glam_s_v12, v13, glam_s_v14, glam_s_v15, glam_s_v16)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v16, glam_s_v16)
    return map(x -> x === glam_s_v16 ? v16 : x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v5 ? v5 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 7
# arguments: #new_rank#24418 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active#24427_alt#24446 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #active#24427 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##active_result#24432_alt#24435 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #active_result#24432 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#24428 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#24426 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active#24427_est#24451 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#24427_use_dense#24450 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#24427_alt#24446, ##active#24427_use_dense#24450, ##active_result#24432_alt#24435, #active#24427, #active_result#24432, #new_rank_last#24428, #weight_prev#24426, G, degree, iter, max_iter, rank, teleport, tolerance, weight
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v15 = Finch.Scalar{0, Int64}(0)
        v16 = Finch.Scalar{false, Bool}(false)
        v17 = 1
    Finch.@finch_kernel function kernel_19ffc6b96a994cd88c031d78328031c3_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        for v29 = 1:v17
            v14[v29] := (v0[v29] / v1[v29])
        end
        v15[] := min(finch_size(v2,0),finch_size(v3,0))
        v16[] := (v15[] > (0.04 * finch_size(v3,0)))
        return v2,v16,v4,v3,v5,v6,v7,v8,v1,v9,v10,v11,v12,v13,v14
    end
end)

function kernel_19ffc6b96a994cd88c031d78328031c3(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17)
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v15 = Finch.Scalar{0, Int64}(glam_scalar_value(v15))
    glam_s_v16 = Finch.Scalar{false, Bool}(glam_scalar_value(v16))
    glam_results = kernel_19ffc6b96a994cd88c031d78328031c3_scalars(v0, v1, v2, v3, v4, v5, v6, v7, v8, glam_s_v9, glam_s_v10, v11, glam_s_v12, glam_s_v13, v14, glam_s_v15, glam_s_v16, v17)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v16, glam_s_v16)
    return map(x -> x === glam_s_v16 ? v16 : x === glam_s_v15 ? v15 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x, glam_results)
end

# block kernel 8
# arguments: #weight_prev#24426 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active#24427_alt#24446 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#24432_alt#24435 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #active_result#24432 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#24428 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#24427 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##active#24427_nnz_count#24449 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##active#24427_alt#24446, ##active_result#24432_alt#24435, #active#24427, #active_result#24432, #new_rank_last#24428, #weight_prev#24426, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ##active#24427_nnz_count#24449
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v8 = Finch.Scalar{0, Int64}(0)
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v14 = Finch.Scalar{0, Int64}(0)
        v15 = 1
    Finch.@finch_kernel function kernel_7901207b29714d94a4c933f3d8b8be5f_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v14 .= 0
        for v26 = 1:v15
            let v27 = v1[v26]
                let v28 = v0[v26]
                    v13[v26] := (abs((v28 - v27)) > (0.0001 * abs(v28)))
                    v14[] += !isequal((abs((v28 - v27)) > (0.0001 * abs(v28))),false)
                end
            end
        end
        return v2,v3,v13,v4,v5,v0,v6,v7,v8,v9,v10,v11,v12,v1,v14
    end
end)

function kernel_7901207b29714d94a4c933f3d8b8be5f(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15)
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v14 = Finch.Scalar{0, Int64}(glam_scalar_value(v14))
    glam_results = kernel_7901207b29714d94a4c933f3d8b8be5f_scalars(v0, v1, v2, v3, v4, v5, v6, v7, glam_s_v8, glam_s_v9, v10, glam_s_v11, glam_s_v12, v13, glam_s_v14, v15)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v14, glam_s_v14)
    return map(x -> x === glam_s_v14 ? v14 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x, glam_results)
end

# block kernel 9
# arguments: ##active#24427_stored#24452 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#24427 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##active#24427_alt#24446 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#24432_alt#24435 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #active_result#24432 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#24428 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#24426 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active#24427_use_dense#24450 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#24427_to_sparse#24453 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#24427_alt#24446, ##active#24427_to_sparse#24453, ##active#24427_use_dense#24450, ##active_result#24432_alt#24435, #active#24427, #active_result#24432, #new_rank_last#24428, #weight_prev#24426, G, degree, iter, max_iter, rank, teleport, tolerance, weight
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v15 = Finch.Scalar{false, Bool}(false)
        v16 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_6c66bbcb30d94fd29f909bbd718cd4b7_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v15[] := (v0[] > (0.04 * finch_size(v1,0)))
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= !(v15[])
        return v2,v16,v15,v3,v1,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14
    end
end)

function kernel_6c66bbcb30d94fd29f909bbd718cd4b7(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v15 = Finch.Scalar{false, Bool}(glam_scalar_value(v15))
    glam_s_v16 = Finch.Scalar{false, Bool}(glam_scalar_value(v16))
    glam_results = kernel_6c66bbcb30d94fd29f909bbd718cd4b7_scalars(glam_s_v0, v1, v2, v3, v4, v5, v6, v7, v8, glam_s_v9, glam_s_v10, v11, glam_s_v12, glam_s_v13, v14, glam_s_v15, glam_s_v16)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v16, glam_s_v16)
    return map(x -> x === glam_s_v16 ? v16 : x === glam_s_v15 ? v15 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 10
# arguments: #active#24427 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##active#24427_use_dense#24450 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#24432_alt#24435 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #active_result#24432 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#24428 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#24426 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active#24427_alt#24446 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##active#24427_alt#24446, ##active#24427_use_dense#24450, ##active_result#24432_alt#24435, #active#24427, #active_result#24432, #new_rank_last#24428, #weight_prev#24426, G, degree, iter, max_iter, rank, teleport, tolerance, weight
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Scalar{false, Bool}(false)
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v8 = Finch.Scalar{0, Int64}(0)
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = 1
    Finch.@finch_kernel function kernel_671fa11240c248f68dd7d0177c3a8f8d_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v14 .= false
        for v26 = 1:v15
            let v27 = v0[v26]
                if !isequal(v27,false)
                    v14[v26] <<Finch.initwrite(false)>>= v27
                end
            end
        end
        return v14,v1,v2,v0,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13
    end
end)

function kernel_671fa11240c248f68dd7d0177c3a8f8d(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15)
    glam_s_v1 = Finch.Scalar{false, Bool}(glam_scalar_value(v1))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_results = kernel_671fa11240c248f68dd7d0177c3a8f8d_scalars(v0, glam_s_v1, v2, v3, v4, v5, v6, v7, glam_s_v8, glam_s_v9, v10, glam_s_v11, glam_s_v12, v13, v14, v15)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    return map(x -> x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 11
# arguments: #weight_prev#24426 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active#24427_use_dense#24450 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#24432_alt#24435 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #active#24427 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#24432 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#24428 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#24427_alt#24446 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##active#24427_alt#24446, ##active#24427_use_dense#24450, ##active_result#24432_alt#24435, #active#24427, #active_result#24432, #new_rank_last#24428, #weight_prev#24426, G, degree, iter, max_iter, rank, teleport, tolerance, weight
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v2 = Finch.Scalar{false, Bool}(false)
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = 1
    Finch.@finch_kernel function kernel_d12e9797ae9b46ec8394a95162bc60af_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v14 .= false
        for v26 = 1:v15
            let v27 = v1[v26]
                let v28 = v0[v26]
                    if !isequal((abs((v28 - v27)) > (0.0001 * abs(v28))),false)
                        v14[v26] <<Finch.initwrite(false)>>= (abs((v28 - v27)) > (0.0001 * abs(v28)))
                    end
                end
            end
        end
        return v14,v2,v3,v4,v5,v6,v0,v7,v8,v9,v10,v11,v12,v13,v1
    end
end)

function kernel_d12e9797ae9b46ec8394a95162bc60af(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_results = kernel_d12e9797ae9b46ec8394a95162bc60af_scalars(v0, v1, glam_s_v2, v3, v4, v5, v6, v7, v8, glam_s_v9, glam_s_v10, v11, glam_s_v12, glam_s_v13, v14, v15)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    return map(x -> x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 12
# arguments: ##active#24427_use_dense#24450 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#24427_alt#24446 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#24432_alt#24435 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #active#24427 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#24432 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#24428 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#24426 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active#24427_in_dense#24448 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#24427_alt#24446, ##active#24427_in_dense#24448, ##active#24427_use_dense#24450, ##active_result#24432_alt#24435, #active#24427, #active_result#24432, #new_rank_last#24428, #weight_prev#24426, G, degree, iter, max_iter, rank, teleport, tolerance, weight
eval(let
        v0 = Finch.Scalar{false, Bool}(false)
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v15 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_21ff8f6c86174b259e8a9e33ae2c3976_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v15 .= false
        v15[] <<Finch.initwrite(false)>>= v0[]
        return v1,v15,v0,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14
    end
end)

function kernel_21ff8f6c86174b259e8a9e33ae2c3976(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v15 = Finch.Scalar{false, Bool}(glam_scalar_value(v15))
    glam_results = kernel_21ff8f6c86174b259e8a9e33ae2c3976_scalars(glam_s_v0, v1, v2, v3, v4, v5, v6, v7, v8, glam_s_v9, glam_s_v10, v11, glam_s_v12, glam_s_v13, v14, glam_s_v15)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v15, glam_s_v15)
    return map(x -> x === glam_s_v15 ? v15 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 13
# arguments: #active#24427 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#24426 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active#24427_alt#24446 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#24427_in_dense#24448 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#24432_alt#24435 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #active_result#24432 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#24428 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0))
# produces: ##active#24427_alt#24446, ##active#24427_in_dense#24448, ##active_result#24432_alt#24435, #active#24427, #active_result#24432, #new_rank_last#24428, #weight_prev#24426, G, degree, iter, max_iter, rank, teleport, tolerance, weight
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Scalar{false, Bool}(false)
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = Finch.Scalar{0, Int64}(0)
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = 1
    Finch.@finch_kernel function kernel_e42da9525c274446be614434970b8bbe_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        for v26 = 1:v15
            if v0[v26]
                v2[v26] := v1[v26]
            end
        end
        return v3,v4,v5,v0,v6,v7,v2,v8,v9,v10,v11,v12,v13,v14,v1
    end
end)

function kernel_e42da9525c274446be614434970b8bbe(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15)
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_results = kernel_e42da9525c274446be614434970b8bbe_scalars(v0, v1, v2, v3, glam_s_v4, v5, v6, v7, v8, v9, glam_s_v10, glam_s_v11, v12, glam_s_v13, glam_s_v14, v15)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    return map(x -> x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 14
# arguments: ##active#24427_stored#24440 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24441 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active_result#24432 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##active#24427_alt#24446 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#24427_in_dense#24448 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#24432_alt#24435 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #active#24427 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#24428 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#24426 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active_result#24432_est#24442 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active_result#24432_use_dense#24439 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#24427_alt#24446, ##active#24427_in_dense#24448, ##active_result#24432_alt#24435, ##active_result#24432_use_dense#24439, #active#24427, #active_result#24432, #new_rank_last#24428, #weight_prev#24426, G, degree, iter, max_iter, rank, teleport, tolerance, weight
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Scalar{false, Bool}(false)
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v11 = Finch.Scalar{0, Int64}(0)
        v12 = Finch.Scalar{0, Int64}(0)
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Scalar{0.0, Float64}(0.0)
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v17 = Finch.Scalar{0.0, Float64}(0.0)
        v18 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_d14be06ee1ea45868d7a1b6f413d14d2_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v17[] := min((max(min(v0[],finch_size(v1,0)),1) * max(v2[],1)),finch_size(v3,0))
        v18[] := (v17[] > (0.04 * finch_size(v3,0)))
        return v4,v5,v6,v18,v7,v3,v8,v9,v1,v10,v11,v12,v13,v14,v15,v16
    end
end)

function kernel_d14be06ee1ea45868d7a1b6f413d14d2(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v15))
    glam_s_v17 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v17))
    glam_s_v18 = Finch.Scalar{false, Bool}(glam_scalar_value(v18))
    glam_results = kernel_d14be06ee1ea45868d7a1b6f413d14d2_scalars(glam_s_v0, v1, glam_s_v2, v3, v4, glam_s_v5, v6, v7, v8, v9, v10, glam_s_v11, glam_s_v12, v13, glam_s_v14, glam_s_v15, v16, glam_s_v17, glam_s_v18)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v17, glam_s_v17)
    glam_scalar_store!(v18, glam_s_v18)
    return map(x -> x === glam_s_v18 ? v18 : x === glam_s_v17 ? v17 : x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v5 ? v5 : x === glam_s_v2 ? v2 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 15
# arguments: #active#24427 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##active#24427_alt#24446 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#24427_in_dense#24448 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#24432_alt#24435 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #new_rank_last#24428 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#24426 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #active_result#24432 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##active_result#24432_nnz_count#24438 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##active#24427_alt#24446, ##active#24427_in_dense#24448, ##active_result#24432_alt#24435, #active#24427, #active_result#24432, #new_rank_last#24428, #weight_prev#24426, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ##active_result#24432_nnz_count#24438
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Scalar{false, Bool}(false)
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v8 = Finch.Scalar{0, Int64}(0)
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v15 = Finch.Scalar{0, Int64}(0)
        v16 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_9fb73a5ff3a04b5db4ddae8af1618362_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v18)
        v14 .= false
        for v27 = 1:v16
            let v28 = v0[v27]
                if !isequal(v28,false)
                    for v29 = 1:v18
                        v14[v29] |= Finch.and(v28,v1[v29,v27])
                    end
                end
            end
        end
        v15 .= 0
        for v30 = 1:v18
            v15[] += !isequal(v14[v30],false)
        end
        return v2,v3,v4,v0,v14,v5,v6,v1,v7,v8,v9,v10,v11,v12,v13,v15
    end
end)

function kernel_9fb73a5ff3a04b5db4ddae8af1618362(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v18)
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v15 = Finch.Scalar{0, Int64}(glam_scalar_value(v15))
    glam_results = kernel_9fb73a5ff3a04b5db4ddae8af1618362_scalars(v0, v1, v2, glam_s_v3, v4, v5, v6, v7, glam_s_v8, glam_s_v9, v10, glam_s_v11, glam_s_v12, v13, v14, glam_s_v15, v16, v18)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v15, glam_s_v15)
    return map(x -> x === glam_s_v15 ? v15 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 16
# arguments: ##active_result#24432_stored#24443 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active_result#24432 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##active#24427_alt#24446 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#24427_in_dense#24448 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#24432_alt#24435 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #active#24427 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#24428 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#24426 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active_result#24432_use_dense#24439 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#24432_to_sparse#24444 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#24427_alt#24446, ##active#24427_in_dense#24448, ##active_result#24432_alt#24435, ##active_result#24432_to_sparse#24444, ##active_result#24432_use_dense#24439, #active#24427, #active_result#24432, #new_rank_last#24428, #weight_prev#24426, G, degree, iter, max_iter, rank, teleport, tolerance, weight
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Scalar{false, Bool}(false)
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = Finch.Scalar{0, Int64}(0)
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v16 = Finch.Scalar{false, Bool}(false)
        v17 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_2ea92aaff89b47978130084e7bd9b2f8_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v16[] := (v0[] > (0.04 * finch_size(v1,0)))
        v17 .= false
        v17[] <<Finch.initwrite(false)>>= !(v16[])
        return v2,v3,v4,v17,v16,v5,v1,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

function kernel_2ea92aaff89b47978130084e7bd9b2f8(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v16 = Finch.Scalar{false, Bool}(glam_scalar_value(v16))
    glam_s_v17 = Finch.Scalar{false, Bool}(glam_scalar_value(v17))
    glam_results = kernel_2ea92aaff89b47978130084e7bd9b2f8_scalars(glam_s_v0, v1, v2, glam_s_v3, v4, v5, v6, v7, v8, v9, glam_s_v10, glam_s_v11, v12, glam_s_v13, glam_s_v14, v15, glam_s_v16, glam_s_v17)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v16, glam_s_v16)
    glam_scalar_store!(v17, glam_s_v17)
    return map(x -> x === glam_s_v17 ? v17 : x === glam_s_v16 ? v16 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v3 ? v3 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 17
# arguments: #active_result#24432 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##active#24427_alt#24446 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#24427_in_dense#24448 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#24432_use_dense#24439 :: FiberTensorFType(ElementLevelFType(fv=False)), #active#24427 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#24428 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#24426 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active_result#24432_alt#24435 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##active#24427_alt#24446, ##active#24427_in_dense#24448, ##active_result#24432_alt#24435, ##active_result#24432_use_dense#24439, #active#24427, #active_result#24432, #new_rank_last#24428, #weight_prev#24426, G, degree, iter, max_iter, rank, teleport, tolerance, weight
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Scalar{false, Bool}(false)
        v3 = Finch.Scalar{false, Bool}(false)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v15 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v16 = 1
    Finch.@finch_kernel function kernel_7e586c99d222426e9806e300219a273b_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v15 .= false
        for v27 = 1:v16
            let v28 = v0[v27]
                if !isequal(v28,false)
                    v15[v27] <<Finch.initwrite(false)>>= v28
                end
            end
        end
        return v1,v2,v15,v3,v4,v0,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14
    end
end)

function kernel_7e586c99d222426e9806e300219a273b(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_results = kernel_7e586c99d222426e9806e300219a273b_scalars(v0, v1, glam_s_v2, glam_s_v3, v4, v5, v6, v7, v8, glam_s_v9, glam_s_v10, v11, glam_s_v12, glam_s_v13, v14, v15, v16)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    return map(x -> x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 18
# arguments: #active#24427 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##active#24427_alt#24446 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#24427_in_dense#24448 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#24432_use_dense#24439 :: FiberTensorFType(ElementLevelFType(fv=False)), #active_result#24432 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#24428 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#24426 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active_result#24432_alt#24435 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##active#24427_alt#24446, ##active#24427_in_dense#24448, ##active_result#24432_alt#24435, ##active_result#24432_use_dense#24439, #active#24427, #active_result#24432, #new_rank_last#24428, #weight_prev#24426, G, degree, iter, max_iter, rank, teleport, tolerance, weight
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Scalar{false, Bool}(false)
        v4 = Finch.Scalar{false, Bool}(false)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v15 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v16 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_8730a16d84ed4386b842b805a05bb444_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v18)
        v15 .= false
        for v27 = 1:v16
            let v28 = v0[v27]
                if !isequal(v28,false)
                    for v29 = 1:v18
                        let v30 = v1[v29,v27]
                            if !isequal(Finch.and(v28,v30),false)
                                v15[v29] |= Finch.and(v28,v30)
                            end
                        end
                    end
                end
            end
        end
        return v2,v3,v15,v4,v0,v5,v6,v7,v1,v8,v9,v10,v11,v12,v13,v14
    end
end)

function kernel_8730a16d84ed4386b842b805a05bb444(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v18)
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_results = kernel_8730a16d84ed4386b842b805a05bb444_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, v5, v6, v7, v8, glam_s_v9, glam_s_v10, v11, glam_s_v12, glam_s_v13, v14, v15, v16, v18)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    return map(x -> x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 19
# arguments: ##active#24427_alt#24446 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#24426 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active#24427_in_dense#24448 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#24432_alt#24435 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #active#24427 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#24432 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#24428 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0))
# produces: ##active#24427_alt#24446, ##active#24427_in_dense#24448, ##active_result#24432_alt#24435, #active#24427, #active_result#24432, #new_rank_last#24428, #weight_prev#24426, G, degree, iter, max_iter, rank, teleport, tolerance, weight
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v3 = Finch.Scalar{false, Bool}(false)
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = Finch.Scalar{0, Int64}(0)
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = 1
    Finch.@finch_kernel function kernel_dccf851e44c0417f82ec07158d1f67c7_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        for v26 = 1:v15
            if v0[v26]
                v2[v26] := v1[v26]
            end
        end
        return v0,v3,v4,v5,v6,v7,v2,v8,v9,v10,v11,v12,v13,v14,v1
    end
end)

function kernel_dccf851e44c0417f82ec07158d1f67c7(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15)
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_results = kernel_dccf851e44c0417f82ec07158d1f67c7_scalars(v0, v1, v2, glam_s_v3, v4, v5, v6, v7, v8, v9, glam_s_v10, glam_s_v11, v12, glam_s_v13, glam_s_v14, v15)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    return map(x -> x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 20
# arguments: ##active#24427_stored#24440 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24441 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active_result#24432 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##active#24427_alt#24446 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#24427_in_dense#24448 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#24432_alt#24435 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #active#24427 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#24428 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#24426 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active_result#24432_est#24442 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active_result#24432_use_dense#24439 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#24427_alt#24446, ##active#24427_in_dense#24448, ##active_result#24432_alt#24435, ##active_result#24432_use_dense#24439, #active#24427, #active_result#24432, #new_rank_last#24428, #weight_prev#24426, G, degree, iter, max_iter, rank, teleport, tolerance, weight
# reuses kernel_d14be06ee1ea45868d7a1b6f413d14d2

# block kernel 21
# arguments: ##active#24427_alt#24446 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##active#24427_in_dense#24448 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#24432_alt#24435 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #active#24427 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#24428 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#24426 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #active_result#24432 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##active_result#24432_nnz_count#24438 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##active#24427_alt#24446, ##active#24427_in_dense#24448, ##active_result#24432_alt#24435, #active#24427, #active_result#24432, #new_rank_last#24428, #weight_prev#24426, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ##active_result#24432_nnz_count#24438
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Scalar{false, Bool}(false)
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v8 = Finch.Scalar{0, Int64}(0)
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v15 = Finch.Scalar{0, Int64}(0)
        v16 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_51ee421306e44f64b61441e9eb2968aa_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v18)
        v14 .= false
        for v27 = 1:v16
            let v28 = v0[v27]
                if !isequal(v28,false)
                    for v29 = 1:v18
                        v14[v29] |= Finch.and(v28,v1[v29,v27])
                    end
                end
            end
        end
        v15 .= 0
        for v30 = 1:v18
            v15[] += !isequal(v14[v30],false)
        end
        return v0,v2,v3,v4,v14,v5,v6,v1,v7,v8,v9,v10,v11,v12,v13,v15
    end
end)

function kernel_51ee421306e44f64b61441e9eb2968aa(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v18)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v15 = Finch.Scalar{0, Int64}(glam_scalar_value(v15))
    glam_results = kernel_51ee421306e44f64b61441e9eb2968aa_scalars(v0, v1, glam_s_v2, v3, v4, v5, v6, v7, glam_s_v8, glam_s_v9, v10, glam_s_v11, glam_s_v12, v13, v14, glam_s_v15, v16, v18)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v15, glam_s_v15)
    return map(x -> x === glam_s_v15 ? v15 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 22
# arguments: ##active_result#24432_stored#24443 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active_result#24432 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##active#24427_alt#24446 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#24427_in_dense#24448 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#24432_alt#24435 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #active#24427 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#24428 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#24426 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active_result#24432_use_dense#24439 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#24432_to_sparse#24444 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#24427_alt#24446, ##active#24427_in_dense#24448, ##active_result#24432_alt#24435, ##active_result#24432_to_sparse#24444, ##active_result#24432_use_dense#24439, #active#24427, #active_result#24432, #new_rank_last#24428, #weight_prev#24426, G, degree, iter, max_iter, rank, teleport, tolerance, weight
# reuses kernel_2ea92aaff89b47978130084e7bd9b2f8

# block kernel 23
# arguments: #active_result#24432 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##active#24427_alt#24446 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#24427_in_dense#24448 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#24432_use_dense#24439 :: FiberTensorFType(ElementLevelFType(fv=False)), #active#24427 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#24428 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#24426 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active_result#24432_alt#24435 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##active#24427_alt#24446, ##active#24427_in_dense#24448, ##active_result#24432_alt#24435, ##active_result#24432_use_dense#24439, #active#24427, #active_result#24432, #new_rank_last#24428, #weight_prev#24426, G, degree, iter, max_iter, rank, teleport, tolerance, weight
# reuses kernel_7e586c99d222426e9806e300219a273b

# block kernel 24
# arguments: ##active#24427_alt#24446 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##active#24427_in_dense#24448 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#24432_use_dense#24439 :: FiberTensorFType(ElementLevelFType(fv=False)), #active#24427 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#24432 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#24428 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#24426 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active_result#24432_alt#24435 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##active#24427_alt#24446, ##active#24427_in_dense#24448, ##active_result#24432_alt#24435, ##active_result#24432_use_dense#24439, #active#24427, #active_result#24432, #new_rank_last#24428, #weight_prev#24426, G, degree, iter, max_iter, rank, teleport, tolerance, weight
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Scalar{false, Bool}(false)
        v3 = Finch.Scalar{false, Bool}(false)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v15 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v16 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_19a0ef63be0b4cb297d39cf67d834544_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v18)
        v15 .= false
        for v27 = 1:v16
            let v28 = v0[v27]
                if !isequal(v28,false)
                    for v29 = 1:v18
                        let v30 = v1[v29,v27]
                            if !isequal(Finch.and(v28,v30),false)
                                v15[v29] |= Finch.and(v28,v30)
                            end
                        end
                    end
                end
            end
        end
        return v0,v2,v15,v3,v4,v5,v6,v7,v1,v8,v9,v10,v11,v12,v13,v14
    end
end)

function kernel_19a0ef63be0b4cb297d39cf67d834544(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v18)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_results = kernel_19a0ef63be0b4cb297d39cf67d834544_scalars(v0, v1, glam_s_v2, glam_s_v3, v4, v5, v6, v7, v8, glam_s_v9, glam_s_v10, v11, glam_s_v12, glam_s_v13, v14, v15, v16, v18)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    return map(x -> x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 25
# arguments: ##active_result#24432_use_dense#24439 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#24427_alt#24446 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#24427_in_dense#24448 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#24432_alt#24435 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #active#24427 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#24432 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#24428 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#24426 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active_result#24432_in_dense#24437 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#24427_alt#24446, ##active#24427_in_dense#24448, ##active_result#24432_alt#24435, ##active_result#24432_in_dense#24437, ##active_result#24432_use_dense#24439, #active#24427, #active_result#24432, #new_rank_last#24428, #weight_prev#24426, G, degree, iter, max_iter, rank, teleport, tolerance, weight
eval(let
        v0 = Finch.Scalar{false, Bool}(false)
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Scalar{false, Bool}(false)
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = Finch.Scalar{0, Int64}(0)
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v16 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_cc02ec2b6a3a4476a1c314cebf71611d_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v16,v0,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

function kernel_cc02ec2b6a3a4476a1c314cebf71611d(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v16 = Finch.Scalar{false, Bool}(glam_scalar_value(v16))
    glam_results = kernel_cc02ec2b6a3a4476a1c314cebf71611d_scalars(glam_s_v0, v1, glam_s_v2, v3, v4, v5, v6, v7, v8, v9, glam_s_v10, glam_s_v11, v12, glam_s_v13, glam_s_v14, v15, glam_s_v16)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v16, glam_s_v16)
    return map(x -> x === glam_s_v16 ? v16 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v2 ? v2 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 26
# arguments: #active_result#24432 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #new_rank_last#24428 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active#24427_alt#24446 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#24427_in_dense#24448 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#24432_alt#24435 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#24432_in_dense#24437 :: FiberTensorFType(ElementLevelFType(fv=False)), #active#24427 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #weight_prev#24426 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), #new_rank_new#24429 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #new_rank_merged#24430 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0)))
# produces: ##active#24427_alt#24446, ##active#24427_in_dense#24448, ##active_result#24432_alt#24435, ##active_result#24432_in_dense#24437, #active#24427, #active_result#24432, #new_rank_merged#24430, #weight_prev#24426, G, degree, iter, max_iter, rank, teleport, tolerance
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Scalar{false, Bool}(false)
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Scalar{false, Bool}(false)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v11 = Finch.Scalar{0, Int64}(0)
        v12 = Finch.Scalar{0, Int64}(0)
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Scalar{0.0, Float64}(0.0)
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v18 = 1
        v19 = 1
    Finch.@finch_kernel function kernel_c0c874cc15e14aa5b3d70ef381fec63d_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v16 .= 0.0
        for v31 = 1:v19
            let v32 = v2[v31]
                if !isequal(v32,0.0)
                    for v33 = 1:v18
                        v16[v33] += (ifelse(v0[v33],1,0) * v1[v33,v31] * v32)
                    end
                end
            end
        end
        for v34 = 1:v18
            v17[v34] := ifelse(v0[v34],v16[v34],v3[v34])
        end
        return v4,v5,v6,v7,v8,v0,v17,v9,v1,v10,v11,v12,v13,v14,v15
    end
end)

function kernel_c0c874cc15e14aa5b3d70ef381fec63d(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19)
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{false, Bool}(glam_scalar_value(v7))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v15))
    glam_results = kernel_c0c874cc15e14aa5b3d70ef381fec63d_scalars(v0, v1, v2, v3, v4, glam_s_v5, v6, glam_s_v7, v8, v9, v10, glam_s_v11, glam_s_v12, v13, glam_s_v14, glam_s_v15, v16, v17, v18, v19)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v15, glam_s_v15)
    return map(x -> x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v7 ? v7 : x === glam_s_v5 ? v5 : x, glam_results)
end

# block kernel 27
# arguments: ##active_result#24432_alt#24435 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #new_rank_last#24428 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active#24427_alt#24446 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#24427_in_dense#24448 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#24432_in_dense#24437 :: FiberTensorFType(ElementLevelFType(fv=False)), #active#24427 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#24432 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #weight_prev#24426 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), #new_rank_new#24429 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #new_rank_merged#24430 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0)))
# produces: ##active#24427_alt#24446, ##active#24427_in_dense#24448, ##active_result#24432_alt#24435, ##active_result#24432_in_dense#24437, #active#24427, #active_result#24432, #new_rank_merged#24430, #weight_prev#24426, G, degree, iter, max_iter, rank, teleport, tolerance
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Scalar{false, Bool}(false)
        v6 = Finch.Scalar{false, Bool}(false)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v11 = Finch.Scalar{0, Int64}(0)
        v12 = Finch.Scalar{0, Int64}(0)
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Scalar{0.0, Float64}(0.0)
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v18 = 1
        v19 = 1
    Finch.@finch_kernel function kernel_c0aa68427c8c4bbbb511d1485d11b092_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v16 .= 0.0
        for v31 = 1:v19
            let v32 = v2[v31]
                if !isequal(v32,0.0)
                    for v33 = 1:v18
                        v16[v33] += (ifelse(v0[Finch.follow(v33)],1,0) * v1[v33,v31] * v32)
                    end
                end
            end
        end
        v17 .= 0.0
        for v34 = 1:v18
            v17[v34] <<Finch.initwrite(0.0)>>= ifelse(v0[v34],v16[v34],v3[v34])
        end
        return v4,v5,v0,v6,v7,v8,v17,v9,v1,v10,v11,v12,v13,v14,v15
    end
end)

function kernel_c0aa68427c8c4bbbb511d1485d11b092(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19)
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v15))
    glam_results = kernel_c0aa68427c8c4bbbb511d1485d11b092_scalars(v0, v1, v2, v3, v4, glam_s_v5, glam_s_v6, v7, v8, v9, v10, glam_s_v11, glam_s_v12, v13, glam_s_v14, glam_s_v15, v16, v17, v18, v19)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v15, glam_s_v15)
    return map(x -> x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x, glam_results)
end

# block kernel 28
# arguments: #new_rank_merged#24430 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#24427_alt#24446 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#24427_in_dense#24448 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#24432_alt#24435 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#24432_in_dense#24437 :: FiberTensorFType(ElementLevelFType(fv=False)), #active#24427 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#24432 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #weight_prev#24426 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #new_rank_last#24428 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #new_rank#24418 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), rank_diff :: FiberTensorFType(ElementLevelFType(fv=0.0)), #condition#24425 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#24427_alt#24446, ##active#24427_in_dense#24448, ##active_result#24432_alt#24435, ##active_result#24432_in_dense#24437, #active#24427, #active_result#24432, #condition#24425, #new_rank#24418, #new_rank_last#24428, #weight_prev#24426, G, degree, iter, max_iter, rank, teleport, tolerance
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v3 = Finch.Scalar{0, Int64}(0)
        v4 = Finch.Scalar{0, Int64}(0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Scalar{false, Bool}(false)
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Scalar{false, Bool}(false)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v17 = Finch.Scalar{0.0, Float64}(0.0)
        v18 = Finch.Scalar{false, Bool}(false)
        v19 = 1
    Finch.@finch_kernel function kernel_fff3845acfb4437cbee3bb535a21fe19_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v15 .= 0.0
        for v31 = 1:v19
            let v32 = v0[v31]
                v15[v31] <<Finch.initwrite(0.0)>>= v32
                v16[v31] := (v32 + v1[])
            end
        end
        v17 .= 0.0
        for v33 = 1:v19
            v17[] += abs((v2[v33] - v16[v33]))
        end
        v2 .= 0.0
        for v34 = 1:v19
            v2[v34] <<Finch.initwrite(0.0)>>= v16[v34]
        end
        v3[] += 1
        v18[] := Finch.and((v3[] < v4[]),(v17[] > v5[]))
        return v6,v7,v8,v9,v10,v11,v18,v16,v15,v12,v13,v14,v3,v4,v2,v1,v5
    end
end)

function kernel_fff3845acfb4437cbee3bb535a21fe19(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19)
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v3 = Finch.Scalar{0, Int64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0, Int64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{false, Bool}(glam_scalar_value(v7))
    glam_s_v9 = Finch.Scalar{false, Bool}(glam_scalar_value(v9))
    glam_s_v17 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v17))
    glam_s_v18 = Finch.Scalar{false, Bool}(glam_scalar_value(v18))
    glam_results = kernel_fff3845acfb4437cbee3bb535a21fe19_scalars(v0, glam_s_v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, v8, glam_s_v9, v10, v11, v12, v13, v14, v15, v16, glam_s_v17, glam_s_v18, v19)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v17, glam_s_v17)
    glam_scalar_store!(v18, glam_s_v18)
    return map(x -> x === glam_s_v18 ? v18 : x === glam_s_v17 ? v17 : x === glam_s_v9 ? v9 : x === glam_s_v7 ? v7 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 29
# arguments: ##active_result#24432_in_dense#24437 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#24427_in_dense#24448 :: FiberTensorFType(ElementLevelFType(fv=False)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active_result#24432_in_alt#24445 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#24427_in_dense#24448, ##active_result#24432_in_alt#24445, rank
eval(let
        v0 = Finch.Scalar{false, Bool}(false)
        v1 = Finch.Scalar{false, Bool}(false)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v3 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_a63fbab221114c0296a5d50853b4326a_scalars(v0,v1,v2,v3)
        v3 .= false
        v3[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v3,v2
    end
end)

function kernel_a63fbab221114c0296a5d50853b4326a(v0, v1, v2, v3)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{false, Bool}(glam_scalar_value(v1))
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_results = kernel_a63fbab221114c0296a5d50853b4326a_scalars(glam_s_v0, glam_s_v1, v2, glam_s_v3)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v3, glam_s_v3)
    return map(x -> x === glam_s_v3 ? v3 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 30
# arguments: ##active#24427_in_dense#24448 :: FiberTensorFType(ElementLevelFType(fv=False)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active#24427_in_alt#24454 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#24427_in_alt#24454, rank
eval(let
        v0 = Finch.Scalar{false, Bool}(false)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v2 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_2669c73db5b848e4b27b72308f77b1ad_scalars(v0,v1,v2)
        v2 .= false
        v2[] <<Finch.initwrite(false)>>= !(v0[])
        return v2,v1
    end
end)

function kernel_2669c73db5b848e4b27b72308f77b1ad(v0, v1, v2)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_results = kernel_2669c73db5b848e4b27b72308f77b1ad_scalars(glam_s_v0, v1, glam_s_v2)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v2, glam_s_v2)
    return map(x -> x === glam_s_v2 ? v2 : x === glam_s_v0 ? v0 : x, glam_results)
end

glam_alloc_1() = Finch.Tensor(Finch.ElementLevel(0, Vector{Int64}(undef, 1)))
const GLAM_POOL_1 = glam_pool(typeof(glam_alloc_1()))
glam_alloc_2(d1) = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Vector{Float64}(undef, d1)), d1))
const GLAM_POOL_2 = glam_pool(typeof(glam_alloc_2(1)))
glam_alloc_3() = Finch.Tensor(Finch.ElementLevel(0.0, Vector{Float64}(undef, 1)))
const GLAM_POOL_3 = glam_pool(typeof(glam_alloc_3()))
glam_alloc_4() = Finch.Tensor(Finch.ElementLevel(false, Vector{Bool}(undef, 1)))
const GLAM_POOL_4 = glam_pool(typeof(glam_alloc_4()))
glam_alloc_5(d1) = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Vector{Bool}(undef, d1)), d1))
const GLAM_POOL_5 = glam_pool(typeof(glam_alloc_5(1)))
glam_alloc_6(d1) = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), d1)), d1, Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, d1), Finch.PlusOneVector(Int64[])))
const GLAM_POOL_6 = glam_pool(typeof(glam_alloc_6(1)))

function pagerank(G, damping, tolerance, max_iter)
    local _init_arg_24419, rank, degree, _degree_24416, teleport, _rank_24417, rank_diff, iter, _condition_24425, weight, _weight_prev_24426, _init_arg_24434, _active_24427, __active_24427_nnz_count_24449, new_rank, _new_rank_24418, _init_arg_24433, _new_rank_last_24428, _active_result_24432, __active_result_24432_nnz_count_24438, _init_arg_24436, __active_result_24432_alt_24435, __active_result_24432_in_dense_24437, _init_arg_24447, __active_24427_alt_24446, __active_24427_in_dense_24448, __active_24427_est_24451, __active_24427_use_dense_24450, __active_24427_stored_24452, __active_24427_to_sparse_24453, __active_24427_stored_24440, _G_stored_24441, __active_result_24432_est_24442, __active_result_24432_use_dense_24439, __active_result_24432_stored_24443, __active_result_24432_to_sparse_24444, _new_rank_new_24429, _new_rank_merged_24430, __active_result_24432_in_alt_24445, __active_24427_in_alt_24454
    glam_args = (G, damping, tolerance, max_iter, )
    _init_arg_24419 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_24419, G, damping, max_iter, tolerance, ) = kernel_2f36f17c470b4680a4fee539b7bee0de(G, damping, max_iter, tolerance, _init_arg_24419)
    rank = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(_init_arg_24419[]))), Int(_init_arg_24419[])))
    _init_arg_24419 = glam_release!(_init_arg_24419, glam_args)
    degree = glam_outdegree(G)
    _degree_24416 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(degree, 0), ))
    teleport = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    _rank_24417 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(rank, 0), ))
    rank_diff = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    iter = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _condition_24425 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
    (_condition_24425, _degree_24416, _rank_24417, G, degree, iter, max_iter, rank, teleport, tolerance, ) = kernel_74f94cce8cdd435597bdfcf01833483e(degree, damping, G, rank, max_iter, tolerance, _degree_24416, teleport, _rank_24417, rank_diff, iter, _condition_24425, finch_size(degree, 0), finch_size(rank, 0))
    rank_diff = glam_release!(rank_diff, glam_args)
    while _condition_24425[]
        _condition_24425 = glam_release!(_condition_24425, glam_args)
        weight = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_rank_24417, 0), ))
        _weight_prev_24426 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_rank_24417, 0), ))
        _init_arg_24434 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        (_init_arg_24434, _rank_24417, _weight_prev_24426, G, degree, iter, max_iter, teleport, tolerance, weight, ) = kernel_46b7ef20254c4b6a8a04209bdd9e885c(_rank_24417, _degree_24416, G, degree, iter, max_iter, teleport, tolerance, weight, _weight_prev_24426, _init_arg_24434, finch_size(_rank_24417, 0))
        _degree_24416 = glam_release!(_degree_24416, glam_args)
        rank = glam_release!(rank, glam_args)
        _active_24427 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_24434[]))), Int(_init_arg_24434[])))
        _init_arg_24434 = glam_release!(_init_arg_24434, glam_args)
        __active_24427_nnz_count_24449 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
        new_rank = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(G, 1), ))
        _new_rank_24418 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(G, 1), ))
        rank_diff = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        rank = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(G, 1), ))
        _condition_24425 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        _init_arg_24433 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        (_active_24427, _condition_24425, _init_arg_24433, _new_rank_24418, _new_rank_last_24428, _weight_prev_24426, G, degree, iter, max_iter, rank, teleport, tolerance, ) = kernel_65fb0fcf06a9431893a9e88666337c7d(G, weight, teleport, _rank_24417, iter, max_iter, tolerance, _active_24427, _weight_prev_24426, degree, new_rank, _new_rank_24418, rank_diff, rank, _condition_24425, _init_arg_24433, finch_size(G, 0), finch_size(G, 1))
        _rank_24417 = glam_release!(_rank_24417, glam_args)
        rank_diff = glam_release!(rank_diff, glam_args)
        weight = glam_release!(weight, glam_args)
        _active_result_24432 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_24433[]))), Int(_init_arg_24433[])))
        _init_arg_24433 = glam_release!(_init_arg_24433, glam_args)
        __active_result_24432_nnz_count_24438 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
        __active_result_24432_nnz_count_24438 = glam_release!(__active_result_24432_nnz_count_24438, glam_args)
        _init_arg_24436 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        (_active_24427, _active_result_24432, _condition_24425, _init_arg_24436, _new_rank_24418, _new_rank_last_24428, _weight_prev_24426, G, degree, iter, max_iter, rank, teleport, tolerance, ) = kernel_144d3d6370314bbc8673b36db9cc4303(_active_result_24432, _active_24427, _condition_24425, _new_rank_24418, _new_rank_last_24428, _weight_prev_24426, G, degree, iter, max_iter, rank, teleport, tolerance, _init_arg_24436)
        __active_result_24432_alt_24435 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_24436[]))), Int(_init_arg_24436[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_24436[])), Finch.PlusOneVector(Int64[])))
        _init_arg_24436 = glam_release!(_init_arg_24436, glam_args)
        __active_result_24432_in_dense_24437 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        _init_arg_24447 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        (__active_result_24432_alt_24435, __active_result_24432_in_dense_24437, _active_24427, _active_result_24432, _condition_24425, _init_arg_24447, _new_rank_24418, _new_rank_last_24428, _weight_prev_24426, G, degree, iter, max_iter, rank, teleport, tolerance, ) = kernel_bdc50bedefd44d5e96951122002f38e3(_active_24427, __active_result_24432_alt_24435, _active_result_24432, _condition_24425, _new_rank_24418, _new_rank_last_24428, _weight_prev_24426, G, degree, iter, max_iter, rank, teleport, tolerance, __active_result_24432_in_dense_24437, _init_arg_24447)
        __active_24427_alt_24446 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_24447[]))), Int(_init_arg_24447[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_24447[])), Finch.PlusOneVector(Int64[])))
        _init_arg_24447 = glam_release!(_init_arg_24447, glam_args)
        __active_24427_in_dense_24448 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        (__active_24427_alt_24446, __active_24427_in_dense_24448, __active_result_24432_alt_24435, __active_result_24432_in_dense_24437, _active_24427, _active_result_24432, _condition_24425, _new_rank_24418, _new_rank_last_24428, _weight_prev_24426, G, degree, iter, max_iter, rank, teleport, tolerance, ) = kernel_14d905edf0294266a451b94c13e8679e(__active_24427_alt_24446, __active_result_24432_alt_24435, __active_result_24432_in_dense_24437, _active_24427, _active_result_24432, _condition_24425, _new_rank_24418, _new_rank_last_24428, _weight_prev_24426, G, degree, iter, max_iter, rank, teleport, tolerance, __active_24427_in_dense_24448)
        while _condition_24425[]
            _condition_24425 = glam_release!(_condition_24425, glam_args)
            weight = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_new_rank_24418, 0), ))
            __active_24427_est_24451 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            __active_24427_use_dense_24450 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            (__active_24427_alt_24446, __active_24427_use_dense_24450, __active_result_24432_alt_24435, _active_24427, _active_result_24432, _new_rank_last_24428, _weight_prev_24426, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_19ffc6b96a994cd88c031d78328031c3(_new_rank_24418, degree, __active_24427_alt_24446, _active_24427, __active_result_24432_alt_24435, _active_result_24432, _new_rank_last_24428, _weight_prev_24426, G, iter, max_iter, rank, teleport, tolerance, weight, __active_24427_est_24451, __active_24427_use_dense_24450, finch_size(_new_rank_24418, 0))
            __active_24427_est_24451 = glam_release!(__active_24427_est_24451, glam_args)
            __active_24427_in_dense_24448 = glam_release!(__active_24427_in_dense_24448, glam_args)
            __active_result_24432_in_dense_24437 = glam_release!(__active_result_24432_in_dense_24437, glam_args)
            _new_rank_24418 = glam_release!(_new_rank_24418, glam_args)
            if __active_24427_use_dense_24450[]
                __active_24427_nnz_count_24449 = glam_release!(__active_24427_nnz_count_24449, glam_args)
                _active_24427 = glam_release!(_active_24427, glam_args)
                _active_24427 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_weight_prev_24426, 0), ))
                __active_24427_nnz_count_24449 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                (__active_24427_alt_24446, __active_result_24432_alt_24435, _active_24427, _active_result_24432, _new_rank_last_24428, _weight_prev_24426, G, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_24427_nnz_count_24449, ) = kernel_7901207b29714d94a4c933f3d8b8be5f(_weight_prev_24426, weight, __active_24427_alt_24446, __active_result_24432_alt_24435, _active_result_24432, _new_rank_last_24428, G, degree, iter, max_iter, rank, teleport, tolerance, _active_24427, __active_24427_nnz_count_24449, finch_size(_weight_prev_24426, 0))
                __active_24427_use_dense_24450 = glam_release!(__active_24427_use_dense_24450, glam_args)
                __active_24427_stored_24452 = glam_nnz(_active_24427, __active_24427_nnz_count_24449, 0)
                __active_24427_use_dense_24450 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                __active_24427_to_sparse_24453 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                (__active_24427_alt_24446, __active_24427_to_sparse_24453, __active_24427_use_dense_24450, __active_result_24432_alt_24435, _active_24427, _active_result_24432, _new_rank_last_24428, _weight_prev_24426, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_6c66bbcb30d94fd29f909bbd718cd4b7(__active_24427_stored_24452, _active_24427, __active_24427_alt_24446, __active_result_24432_alt_24435, _active_result_24432, _new_rank_last_24428, _weight_prev_24426, G, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_24427_use_dense_24450, __active_24427_to_sparse_24453)
                __active_24427_stored_24452 = glam_release!(__active_24427_stored_24452, glam_args)
                if __active_24427_to_sparse_24453[]
                    __active_24427_to_sparse_24453 = glam_release!(__active_24427_to_sparse_24453, glam_args)
                    __active_24427_alt_24446 = glam_release!(__active_24427_alt_24446, glam_args)
                    __active_24427_alt_24446 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_active_24427, 0), ))
                    (__active_24427_alt_24446, __active_24427_use_dense_24450, __active_result_24432_alt_24435, _active_24427, _active_result_24432, _new_rank_last_24428, _weight_prev_24426, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_671fa11240c248f68dd7d0177c3a8f8d(_active_24427, __active_24427_use_dense_24450, __active_result_24432_alt_24435, _active_result_24432, _new_rank_last_24428, _weight_prev_24426, G, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_24427_alt_24446, finch_size(_active_24427, 0))
                else
                    __active_24427_to_sparse_24453 = glam_release!(__active_24427_to_sparse_24453, glam_args)
                end
            else
                __active_24427_alt_24446 = glam_release!(__active_24427_alt_24446, glam_args)
                __active_24427_alt_24446 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_weight_prev_24426, 0), ))
                (__active_24427_alt_24446, __active_24427_use_dense_24450, __active_result_24432_alt_24435, _active_24427, _active_result_24432, _new_rank_last_24428, _weight_prev_24426, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_d12e9797ae9b46ec8394a95162bc60af(_weight_prev_24426, weight, __active_24427_use_dense_24450, __active_result_24432_alt_24435, _active_24427, _active_result_24432, _new_rank_last_24428, G, degree, iter, max_iter, rank, teleport, tolerance, __active_24427_alt_24446, finch_size(_weight_prev_24426, 0))
            end
            __active_24427_in_dense_24448 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            (__active_24427_alt_24446, __active_24427_in_dense_24448, __active_24427_use_dense_24450, __active_result_24432_alt_24435, _active_24427, _active_result_24432, _new_rank_last_24428, _weight_prev_24426, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_21ff8f6c86174b259e8a9e33ae2c3976(__active_24427_use_dense_24450, __active_24427_alt_24446, __active_result_24432_alt_24435, _active_24427, _active_result_24432, _new_rank_last_24428, _weight_prev_24426, G, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_24427_in_dense_24448)
            if __active_24427_use_dense_24450[]
                __active_24427_use_dense_24450 = glam_release!(__active_24427_use_dense_24450, glam_args)
                (__active_24427_alt_24446, __active_24427_in_dense_24448, __active_result_24432_alt_24435, _active_24427, _active_result_24432, _new_rank_last_24428, _weight_prev_24426, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_e42da9525c274446be614434970b8bbe(_active_24427, weight, _weight_prev_24426, __active_24427_alt_24446, __active_24427_in_dense_24448, __active_result_24432_alt_24435, _active_result_24432, _new_rank_last_24428, G, degree, iter, max_iter, rank, teleport, tolerance, finch_size(_active_24427, 0))
                __active_24427_stored_24440 = glam_nnz(_active_24427, __active_24427_nnz_count_24449, 0)
                _G_stored_24441 = glam_dimension_size(G, 1)
                __active_result_24432_est_24442 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                __active_result_24432_use_dense_24439 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                (__active_24427_alt_24446, __active_24427_in_dense_24448, __active_result_24432_alt_24435, __active_result_24432_use_dense_24439, _active_24427, _active_result_24432, _new_rank_last_24428, _weight_prev_24426, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_d14be06ee1ea45868d7a1b6f413d14d2(__active_24427_stored_24440, G, _G_stored_24441, _active_result_24432, __active_24427_alt_24446, __active_24427_in_dense_24448, __active_result_24432_alt_24435, _active_24427, _new_rank_last_24428, _weight_prev_24426, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_result_24432_est_24442, __active_result_24432_use_dense_24439)
                __active_24427_stored_24440 = glam_release!(__active_24427_stored_24440, glam_args)
                __active_result_24432_est_24442 = glam_release!(__active_result_24432_est_24442, glam_args)
                _G_stored_24441 = glam_release!(_G_stored_24441, glam_args)
                if __active_result_24432_use_dense_24439[]
                    _active_result_24432 = glam_release!(_active_result_24432, glam_args)
                    _active_result_24432 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(G, 1), ))
                    __active_result_24432_nnz_count_24438 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    (__active_24427_alt_24446, __active_24427_in_dense_24448, __active_result_24432_alt_24435, _active_24427, _active_result_24432, _new_rank_last_24428, _weight_prev_24426, G, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_result_24432_nnz_count_24438, ) = kernel_9fb73a5ff3a04b5db4ddae8af1618362(_active_24427, G, __active_24427_alt_24446, __active_24427_in_dense_24448, __active_result_24432_alt_24435, _new_rank_last_24428, _weight_prev_24426, degree, iter, max_iter, rank, teleport, tolerance, weight, _active_result_24432, __active_result_24432_nnz_count_24438, finch_size(_active_24427, 0), finch_size(G, 1))
                    __active_result_24432_use_dense_24439 = glam_release!(__active_result_24432_use_dense_24439, glam_args)
                    __active_result_24432_stored_24443 = glam_nnz(_active_result_24432, __active_result_24432_nnz_count_24438, 0)
                    __active_result_24432_nnz_count_24438 = glam_release!(__active_result_24432_nnz_count_24438, glam_args)
                    __active_result_24432_use_dense_24439 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    __active_result_24432_to_sparse_24444 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    (__active_24427_alt_24446, __active_24427_in_dense_24448, __active_result_24432_alt_24435, __active_result_24432_to_sparse_24444, __active_result_24432_use_dense_24439, _active_24427, _active_result_24432, _new_rank_last_24428, _weight_prev_24426, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_2ea92aaff89b47978130084e7bd9b2f8(__active_result_24432_stored_24443, _active_result_24432, __active_24427_alt_24446, __active_24427_in_dense_24448, __active_result_24432_alt_24435, _active_24427, _new_rank_last_24428, _weight_prev_24426, G, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_result_24432_use_dense_24439, __active_result_24432_to_sparse_24444)
                    __active_result_24432_stored_24443 = glam_release!(__active_result_24432_stored_24443, glam_args)
                    if __active_result_24432_to_sparse_24444[]
                        __active_result_24432_to_sparse_24444 = glam_release!(__active_result_24432_to_sparse_24444, glam_args)
                        __active_result_24432_alt_24435 = glam_release!(__active_result_24432_alt_24435, glam_args)
                        __active_result_24432_alt_24435 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_active_result_24432, 0), ))
                        (__active_24427_alt_24446, __active_24427_in_dense_24448, __active_result_24432_alt_24435, __active_result_24432_use_dense_24439, _active_24427, _active_result_24432, _new_rank_last_24428, _weight_prev_24426, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_7e586c99d222426e9806e300219a273b(_active_result_24432, __active_24427_alt_24446, __active_24427_in_dense_24448, __active_result_24432_use_dense_24439, _active_24427, _new_rank_last_24428, _weight_prev_24426, G, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_result_24432_alt_24435, finch_size(_active_result_24432, 0))
                    else
                        __active_result_24432_to_sparse_24444 = glam_release!(__active_result_24432_to_sparse_24444, glam_args)
                    end
                else
                    __active_result_24432_alt_24435 = glam_release!(__active_result_24432_alt_24435, glam_args)
                    __active_result_24432_alt_24435 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(G, 1), ))
                    (__active_24427_alt_24446, __active_24427_in_dense_24448, __active_result_24432_alt_24435, __active_result_24432_use_dense_24439, _active_24427, _active_result_24432, _new_rank_last_24428, _weight_prev_24426, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_8730a16d84ed4386b842b805a05bb444(_active_24427, G, __active_24427_alt_24446, __active_24427_in_dense_24448, __active_result_24432_use_dense_24439, _active_result_24432, _new_rank_last_24428, _weight_prev_24426, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_result_24432_alt_24435, finch_size(_active_24427, 0), finch_size(G, 1))
                end
            else
                __active_24427_use_dense_24450 = glam_release!(__active_24427_use_dense_24450, glam_args)
                (__active_24427_alt_24446, __active_24427_in_dense_24448, __active_result_24432_alt_24435, _active_24427, _active_result_24432, _new_rank_last_24428, _weight_prev_24426, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_dccf851e44c0417f82ec07158d1f67c7(__active_24427_alt_24446, weight, _weight_prev_24426, __active_24427_in_dense_24448, __active_result_24432_alt_24435, _active_24427, _active_result_24432, _new_rank_last_24428, G, degree, iter, max_iter, rank, teleport, tolerance, finch_size(__active_24427_alt_24446, 0))
                __active_24427_stored_24440 = glam_dimension_size(__active_24427_alt_24446, 0)
                _G_stored_24441 = glam_dimension_size(G, 1)
                __active_result_24432_est_24442 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                __active_result_24432_use_dense_24439 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                (__active_24427_alt_24446, __active_24427_in_dense_24448, __active_result_24432_alt_24435, __active_result_24432_use_dense_24439, _active_24427, _active_result_24432, _new_rank_last_24428, _weight_prev_24426, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_d14be06ee1ea45868d7a1b6f413d14d2(__active_24427_stored_24440, G, _G_stored_24441, _active_result_24432, __active_24427_alt_24446, __active_24427_in_dense_24448, __active_result_24432_alt_24435, _active_24427, _new_rank_last_24428, _weight_prev_24426, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_result_24432_est_24442, __active_result_24432_use_dense_24439)
                __active_24427_stored_24440 = glam_release!(__active_24427_stored_24440, glam_args)
                __active_result_24432_est_24442 = glam_release!(__active_result_24432_est_24442, glam_args)
                _G_stored_24441 = glam_release!(_G_stored_24441, glam_args)
                if __active_result_24432_use_dense_24439[]
                    _active_result_24432 = glam_release!(_active_result_24432, glam_args)
                    _active_result_24432 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(G, 1), ))
                    __active_result_24432_nnz_count_24438 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    (__active_24427_alt_24446, __active_24427_in_dense_24448, __active_result_24432_alt_24435, _active_24427, _active_result_24432, _new_rank_last_24428, _weight_prev_24426, G, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_result_24432_nnz_count_24438, ) = kernel_51ee421306e44f64b61441e9eb2968aa(__active_24427_alt_24446, G, __active_24427_in_dense_24448, __active_result_24432_alt_24435, _active_24427, _new_rank_last_24428, _weight_prev_24426, degree, iter, max_iter, rank, teleport, tolerance, weight, _active_result_24432, __active_result_24432_nnz_count_24438, finch_size(__active_24427_alt_24446, 0), finch_size(G, 1))
                    __active_result_24432_use_dense_24439 = glam_release!(__active_result_24432_use_dense_24439, glam_args)
                    __active_result_24432_stored_24443 = glam_nnz(_active_result_24432, __active_result_24432_nnz_count_24438, 0)
                    __active_result_24432_nnz_count_24438 = glam_release!(__active_result_24432_nnz_count_24438, glam_args)
                    __active_result_24432_use_dense_24439 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    __active_result_24432_to_sparse_24444 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    (__active_24427_alt_24446, __active_24427_in_dense_24448, __active_result_24432_alt_24435, __active_result_24432_to_sparse_24444, __active_result_24432_use_dense_24439, _active_24427, _active_result_24432, _new_rank_last_24428, _weight_prev_24426, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_2ea92aaff89b47978130084e7bd9b2f8(__active_result_24432_stored_24443, _active_result_24432, __active_24427_alt_24446, __active_24427_in_dense_24448, __active_result_24432_alt_24435, _active_24427, _new_rank_last_24428, _weight_prev_24426, G, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_result_24432_use_dense_24439, __active_result_24432_to_sparse_24444)
                    __active_result_24432_stored_24443 = glam_release!(__active_result_24432_stored_24443, glam_args)
                    if __active_result_24432_to_sparse_24444[]
                        __active_result_24432_to_sparse_24444 = glam_release!(__active_result_24432_to_sparse_24444, glam_args)
                        __active_result_24432_alt_24435 = glam_release!(__active_result_24432_alt_24435, glam_args)
                        __active_result_24432_alt_24435 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_active_result_24432, 0), ))
                        (__active_24427_alt_24446, __active_24427_in_dense_24448, __active_result_24432_alt_24435, __active_result_24432_use_dense_24439, _active_24427, _active_result_24432, _new_rank_last_24428, _weight_prev_24426, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_7e586c99d222426e9806e300219a273b(_active_result_24432, __active_24427_alt_24446, __active_24427_in_dense_24448, __active_result_24432_use_dense_24439, _active_24427, _new_rank_last_24428, _weight_prev_24426, G, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_result_24432_alt_24435, finch_size(_active_result_24432, 0))
                    else
                        __active_result_24432_to_sparse_24444 = glam_release!(__active_result_24432_to_sparse_24444, glam_args)
                    end
                else
                    __active_result_24432_alt_24435 = glam_release!(__active_result_24432_alt_24435, glam_args)
                    __active_result_24432_alt_24435 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(G, 1), ))
                    (__active_24427_alt_24446, __active_24427_in_dense_24448, __active_result_24432_alt_24435, __active_result_24432_use_dense_24439, _active_24427, _active_result_24432, _new_rank_last_24428, _weight_prev_24426, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_19a0ef63be0b4cb297d39cf67d834544(__active_24427_alt_24446, G, __active_24427_in_dense_24448, __active_result_24432_use_dense_24439, _active_24427, _active_result_24432, _new_rank_last_24428, _weight_prev_24426, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_result_24432_alt_24435, finch_size(__active_24427_alt_24446, 0), finch_size(G, 1))
                end
            end
            __active_result_24432_in_dense_24437 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            (__active_24427_alt_24446, __active_24427_in_dense_24448, __active_result_24432_alt_24435, __active_result_24432_in_dense_24437, __active_result_24432_use_dense_24439, _active_24427, _active_result_24432, _new_rank_last_24428, _weight_prev_24426, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_cc02ec2b6a3a4476a1c314cebf71611d(__active_result_24432_use_dense_24439, __active_24427_alt_24446, __active_24427_in_dense_24448, __active_result_24432_alt_24435, _active_24427, _active_result_24432, _new_rank_last_24428, _weight_prev_24426, G, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_result_24432_in_dense_24437)
            if __active_result_24432_use_dense_24439[]
                __active_result_24432_use_dense_24439 = glam_release!(__active_result_24432_use_dense_24439, glam_args)
                _new_rank_new_24429 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_active_result_24432, 0), ))
                _new_rank_merged_24430 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_active_result_24432, 0), ))
                (__active_24427_alt_24446, __active_24427_in_dense_24448, __active_result_24432_alt_24435, __active_result_24432_in_dense_24437, _active_24427, _active_result_24432, _new_rank_merged_24430, _weight_prev_24426, G, degree, iter, max_iter, rank, teleport, tolerance, ) = kernel_c0c874cc15e14aa5b3d70ef381fec63d(_active_result_24432, G, weight, _new_rank_last_24428, __active_24427_alt_24446, __active_24427_in_dense_24448, __active_result_24432_alt_24435, __active_result_24432_in_dense_24437, _active_24427, _weight_prev_24426, degree, iter, max_iter, rank, teleport, tolerance, _new_rank_new_24429, _new_rank_merged_24430, finch_size(_active_result_24432, 0), finch_size(G, 0))
                _new_rank_last_24428 = glam_release!(_new_rank_last_24428, glam_args)
                _new_rank_new_24429 = glam_release!(_new_rank_new_24429, glam_args)
                weight = glam_release!(weight, glam_args)
            else
                __active_result_24432_use_dense_24439 = glam_release!(__active_result_24432_use_dense_24439, glam_args)
                _new_rank_new_24429 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(__active_result_24432_alt_24435, 0), ))
                _new_rank_merged_24430 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(__active_result_24432_alt_24435, 0), ))
                (__active_24427_alt_24446, __active_24427_in_dense_24448, __active_result_24432_alt_24435, __active_result_24432_in_dense_24437, _active_24427, _active_result_24432, _new_rank_merged_24430, _weight_prev_24426, G, degree, iter, max_iter, rank, teleport, tolerance, ) = kernel_c0aa68427c8c4bbbb511d1485d11b092(__active_result_24432_alt_24435, G, weight, _new_rank_last_24428, __active_24427_alt_24446, __active_24427_in_dense_24448, __active_result_24432_in_dense_24437, _active_24427, _active_result_24432, _weight_prev_24426, degree, iter, max_iter, rank, teleport, tolerance, _new_rank_new_24429, _new_rank_merged_24430, finch_size(__active_result_24432_alt_24435, 0), finch_size(G, 0))
                _new_rank_last_24428 = glam_release!(_new_rank_last_24428, glam_args)
                _new_rank_new_24429 = glam_release!(_new_rank_new_24429, glam_args)
                weight = glam_release!(weight, glam_args)
            end
            _new_rank_last_24428 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_new_rank_merged_24430, 0), ))
            _new_rank_24418 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_new_rank_merged_24430, 0), ))
            rank_diff = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            _condition_24425 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            (__active_24427_alt_24446, __active_24427_in_dense_24448, __active_result_24432_alt_24435, __active_result_24432_in_dense_24437, _active_24427, _active_result_24432, _condition_24425, _new_rank_24418, _new_rank_last_24428, _weight_prev_24426, G, degree, iter, max_iter, rank, teleport, tolerance, ) = kernel_fff3845acfb4437cbee3bb535a21fe19(_new_rank_merged_24430, teleport, rank, iter, max_iter, tolerance, __active_24427_alt_24446, __active_24427_in_dense_24448, __active_result_24432_alt_24435, __active_result_24432_in_dense_24437, _active_24427, _active_result_24432, _weight_prev_24426, G, degree, _new_rank_last_24428, _new_rank_24418, rank_diff, _condition_24425, finch_size(_new_rank_merged_24430, 0))
            _new_rank_merged_24430 = glam_release!(_new_rank_merged_24430, glam_args)
            rank_diff = glam_release!(rank_diff, glam_args)
        end
        _condition_24425 = glam_release!(_condition_24425, glam_args)
        __active_result_24432_in_alt_24445 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        (__active_24427_in_dense_24448, __active_result_24432_in_alt_24445, rank, ) = kernel_a63fbab221114c0296a5d50853b4326a(__active_result_24432_in_dense_24437, __active_24427_in_dense_24448, rank, __active_result_24432_in_alt_24445)
        __active_24427_alt_24446 = glam_release!(__active_24427_alt_24446, glam_args)
        __active_24427_nnz_count_24449 = glam_release!(__active_24427_nnz_count_24449, glam_args)
        __active_result_24432_alt_24435 = glam_release!(__active_result_24432_alt_24435, glam_args)
        __active_result_24432_in_dense_24437 = glam_release!(__active_result_24432_in_dense_24437, glam_args)
        _active_24427 = glam_release!(_active_24427, glam_args)
        _active_result_24432 = glam_release!(_active_result_24432, glam_args)
        _new_rank_24418 = glam_release!(_new_rank_24418, glam_args)
        _new_rank_last_24428 = glam_release!(_new_rank_last_24428, glam_args)
        _weight_prev_24426 = glam_release!(_weight_prev_24426, glam_args)
        degree = glam_release!(degree, glam_args)
        iter = glam_release!(iter, glam_args)
        teleport = glam_release!(teleport, glam_args)
        if __active_result_24432_in_alt_24445[]
            __active_result_24432_in_alt_24445 = glam_release!(__active_result_24432_in_alt_24445, glam_args)
        else
            __active_result_24432_in_alt_24445 = glam_release!(__active_result_24432_in_alt_24445, glam_args)
        end
        __active_24427_in_alt_24454 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        (__active_24427_in_alt_24454, rank, ) = kernel_2669c73db5b848e4b27b72308f77b1ad(__active_24427_in_dense_24448, rank, __active_24427_in_alt_24454)
        __active_24427_in_dense_24448 = glam_release!(__active_24427_in_dense_24448, glam_args)
        if __active_24427_in_alt_24454[]
            __active_24427_in_alt_24454 = glam_release!(__active_24427_in_alt_24454, glam_args)
        else
            __active_24427_in_alt_24454 = glam_release!(__active_24427_in_alt_24454, glam_args)
        end
        break
    end
    _condition_24425 = glam_release!(_condition_24425, glam_args)
    return (rank, )
end

function glam_call(sources, perms, targets, args...)
    empty!(GLAM_TRANSPOSES)
    empty!(GLAM_PROVIDED)
    glam_register_transposes!(sources, perms, targets)
    results = pagerank(args...)
    empty!(GLAM_TRANSPOSES)
    empty!(GLAM_PROVIDED)
    return results
end

end
