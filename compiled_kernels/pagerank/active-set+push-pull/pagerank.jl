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
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), damping :: FiberTensorFType(ElementLevelFType(fv=0.0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), #init_arg#25751 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#25751, G, damping, max_iter, tolerance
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
# arguments: degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), damping :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), #degree#25748 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), #rank#25749 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), rank_diff :: FiberTensorFType(ElementLevelFType(fv=0.0)), iter :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#25757 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #condition#25757, #degree#25748, #rank#25749, G, degree, iter, max_iter, rank, teleport, tolerance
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
# arguments: #rank#25749 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #degree#25748 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#25758 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #init_arg#25766 :: FiberTensorFType(ElementLevelFType(fv=0)), #weight_nnz_count#25778 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#25766, #rank#25749, #weight_prev#25758, G, degree, iter, max_iter, teleport, tolerance, weight, #weight_nnz_count#25778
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
        v11 = Finch.Scalar{0, Int64}(0)
        v12 = 1
    Finch.@finch_kernel function kernel_1ba9eef65dbb449e85447db844d7f30b_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v11 .= 0
        for v19 = 1:v12
            let v20 = v1[v19]
                let v21 = v0[v19]
                    v8[v19] := (v21 / v20)
                    v11[] += !isequal((v21 / v20),0.0)
                end
            end
        end
        v9 .= 0.0
        for v22 = 1:v12
            v9[v22] <<Finch.initwrite(0.0)>>= v8[v22]
        end
        v10[] := finch_size(v8,0)
        return v10,v0,v9,v2,v3,v4,v5,v6,v7,v8,v11
    end
end)

function kernel_1ba9eef65dbb449e85447db844d7f30b(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12)
    glam_s_v4 = Finch.Scalar{0, Int64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0, Int64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_results = kernel_1ba9eef65dbb449e85447db844d7f30b_scalars(v0, v1, v2, v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, v9, glam_s_v10, glam_s_v11, v12)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    return map(x -> x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 3
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), #rank#25749 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#25759 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #weight_prev#25758 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), new_rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #new_rank#25750 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), rank_diff :: FiberTensorFType(ElementLevelFType(fv=0.0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #condition#25757 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#25765 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #active#25759, #condition#25757, #init_arg#25765, #new_rank#25750, #new_rank_last#25760, #weight_prev#25758, G, degree, iter, max_iter, rank, teleport, tolerance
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
# arguments: #active_result#25764 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#25769_stored#25772 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25776_stored#25777 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#25769 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#25771 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#25759 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #condition#25757 :: FiberTensorFType(ElementLevelFType(fv=False)), #new_rank#25750 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #new_rank_last#25760 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#25758 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), #init_arg#25785 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#25769_stored#25772, ##G_T#25776_stored#25777, #G_T#25769, #G_stored#25771, #active#25759, #active_result#25764, #condition#25757, #init_arg#25785, #new_rank#25750, #new_rank_last#25760, #weight_prev#25758, G, degree, iter, max_iter, rank, teleport, tolerance
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v6 = Finch.Scalar{false, Bool}(false)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v12 = Finch.Scalar{0, Int64}(0)
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v15 = Finch.Scalar{0.0, Float64}(0.0)
        v16 = Finch.Scalar{0.0, Float64}(0.0)
        v17 = Finch.Scalar{0, Int64}(0)
    Finch.@finch_kernel function kernel_4158efc695e945d3903a7f6d013da3a5_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v17[] := finch_size(v0,0)
        return v1,v2,v3,v4,v5,v0,v6,v17,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16
    end
end)

function kernel_4158efc695e945d3903a7f6d013da3a5(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17)
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_s_v15 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v15))
    glam_s_v16 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v16))
    glam_s_v17 = Finch.Scalar{0, Int64}(glam_scalar_value(v17))
    glam_results = kernel_4158efc695e945d3903a7f6d013da3a5_scalars(v0, glam_s_v1, glam_s_v2, v3, glam_s_v4, v5, glam_s_v6, v7, v8, v9, v10, v11, glam_s_v12, glam_s_v13, v14, glam_s_v15, glam_s_v16, glam_s_v17)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v16, glam_s_v16)
    glam_scalar_store!(v17, glam_s_v17)
    return map(x -> x === glam_s_v17 ? v17 : x === glam_s_v16 ? v16 : x === glam_s_v15 ? v15 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v6 ? v6 : x === glam_s_v4 ? v4 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 5
# arguments: #active#25759 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#25769_stored#25772 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25776_stored#25777 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active_result#25764_alt#25784 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_T#25769 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#25771 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active_result#25764 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #condition#25757 :: FiberTensorFType(ElementLevelFType(fv=False)), #new_rank#25750 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #new_rank_last#25760 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#25758 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active_result#25764_in_dense#25786 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#25802 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#25769_stored#25772, ##G_T#25776_stored#25777, ##active_result#25764_alt#25784, ##active_result#25764_in_dense#25786, #G_T#25769, #G_stored#25771, #active#25759, #active_result#25764, #condition#25757, #init_arg#25802, #new_rank#25750, #new_rank_last#25760, #weight_prev#25758, G, degree, iter, max_iter, rank, teleport, tolerance
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v7 = Finch.Scalar{false, Bool}(false)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = Finch.Scalar{0, Int64}(0)
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v16 = Finch.Scalar{0.0, Float64}(0.0)
        v17 = Finch.Scalar{0.0, Float64}(0.0)
        v18 = Finch.Scalar{false, Bool}(false)
        v19 = Finch.Scalar{0, Int64}(0)
    Finch.@finch_kernel function kernel_be8ac10d9a6b4fea92f6ebc94f770c71_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v18[] := true
        v19[] := finch_size(v0,0)
        return v1,v2,v3,v18,v4,v5,v0,v6,v7,v19,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17
    end
end)

function kernel_be8ac10d9a6b4fea92f6ebc94f770c71(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19)
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{false, Bool}(glam_scalar_value(v7))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0, Int64}(glam_scalar_value(v14))
    glam_s_v16 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v16))
    glam_s_v17 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v17))
    glam_s_v18 = Finch.Scalar{false, Bool}(glam_scalar_value(v18))
    glam_s_v19 = Finch.Scalar{0, Int64}(glam_scalar_value(v19))
    glam_results = kernel_be8ac10d9a6b4fea92f6ebc94f770c71_scalars(v0, glam_s_v1, glam_s_v2, v3, v4, glam_s_v5, v6, glam_s_v7, v8, v9, v10, v11, v12, glam_s_v13, glam_s_v14, v15, glam_s_v16, glam_s_v17, glam_s_v18, glam_s_v19)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v16, glam_s_v16)
    glam_scalar_store!(v17, glam_s_v17)
    glam_scalar_store!(v18, glam_s_v18)
    glam_scalar_store!(v19, glam_s_v19)
    return map(x -> x === glam_s_v19 ? v19 : x === glam_s_v18 ? v18 : x === glam_s_v17 ? v17 : x === glam_s_v16 ? v16 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v7 ? v7 : x === glam_s_v5 ? v5 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 6
# arguments: ##G_T#25769_stored#25772 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25776_stored#25777 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#25759_alt#25801 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#25764_alt#25784 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#25764_in_dense#25786 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#25769 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#25771 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#25759 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#25764 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #condition#25757 :: FiberTensorFType(ElementLevelFType(fv=False)), #new_rank#25750 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #new_rank_last#25760 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#25758 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#25759_in_dense#25803 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#25769_stored#25772, ##G_T#25776_stored#25777, ##active#25759_alt#25801, ##active#25759_in_dense#25803, ##active_result#25764_alt#25784, ##active_result#25764_in_dense#25786, #G_T#25769, #G_stored#25771, #active#25759, #active_result#25764, #condition#25757, #new_rank#25750, #new_rank_last#25760, #weight_prev#25758, G, degree, iter, max_iter, rank, teleport, tolerance
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Scalar{false, Bool}(false)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v9 = Finch.Scalar{false, Bool}(false)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v15 = Finch.Scalar{0, Int64}(0)
        v16 = Finch.Scalar{0, Int64}(0)
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v18 = Finch.Scalar{0.0, Float64}(0.0)
        v19 = Finch.Scalar{0.0, Float64}(0.0)
        v20 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_f52322ea4f65437f9c96c9f1af1abaff_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v20[] := true
        return v0,v1,v2,v20,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19
    end
end)

function kernel_f52322ea4f65437f9c96c9f1af1abaff(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v9 = Finch.Scalar{false, Bool}(glam_scalar_value(v9))
    glam_s_v15 = Finch.Scalar{0, Int64}(glam_scalar_value(v15))
    glam_s_v16 = Finch.Scalar{0, Int64}(glam_scalar_value(v16))
    glam_s_v18 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v18))
    glam_s_v19 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v19))
    glam_s_v20 = Finch.Scalar{false, Bool}(glam_scalar_value(v20))
    glam_results = kernel_f52322ea4f65437f9c96c9f1af1abaff_scalars(glam_s_v0, glam_s_v1, v2, v3, glam_s_v4, v5, glam_s_v6, v7, v8, glam_s_v9, v10, v11, v12, v13, v14, glam_s_v15, glam_s_v16, v17, glam_s_v18, glam_s_v19, glam_s_v20)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v16, glam_s_v16)
    glam_scalar_store!(v18, glam_s_v18)
    glam_scalar_store!(v19, glam_s_v19)
    glam_scalar_store!(v20, glam_s_v20)
    return map(x -> x === glam_s_v20 ? v20 : x === glam_s_v19 ? v19 : x === glam_s_v18 ? v18 : x === glam_s_v16 ? v16 : x === glam_s_v15 ? v15 : x === glam_s_v9 ? v9 : x === glam_s_v6 ? v6 : x === glam_s_v4 ? v4 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 7
# arguments: #new_rank#25750 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active#25759_alt#25801 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #active#25759 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#25769_stored#25772 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25776_stored#25777 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active_result#25764_alt#25784 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_T#25769 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#25771 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active_result#25764 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#25760 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#25758 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active#25759_est#25806 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#25759_use_dense#25805 :: FiberTensorFType(ElementLevelFType(fv=False)), #weight_nnz_count#25778 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#25769_stored#25772, ##G_T#25776_stored#25777, ##active#25759_alt#25801, ##active#25759_use_dense#25805, ##active_result#25764_alt#25784, #G_T#25769, #G_stored#25771, #active#25759, #active_result#25764, #new_rank_last#25760, #weight_prev#25758, G, degree, iter, max_iter, rank, teleport, tolerance, weight, #weight_nnz_count#25778
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = Finch.Scalar{0, Int64}(0)
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v16 = Finch.Scalar{0.0, Float64}(0.0)
        v17 = Finch.Scalar{0.0, Float64}(0.0)
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v19 = Finch.Scalar{0, Int64}(0)
        v20 = Finch.Scalar{false, Bool}(false)
        v21 = Finch.Scalar{0, Int64}(0)
        v22 = 1
    Finch.@finch_kernel function kernel_4fc4cf1eba904237aefcbdb763621dca_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        v21 .= 0
        for v36 = 1:v22
            let v37 = v1[v36]
                let v38 = v0[v36]
                    v18[v36] := (v38 / v37)
                    v21[] += !isequal((v38 / v37),0.0)
                end
            end
        end
        v19[] := min(finch_size(v2,0),finch_size(v3,0))
        v20[] := (v19[] > (0.04 * finch_size(v3,0)))
        return v4,v5,v2,v20,v6,v7,v8,v3,v9,v10,v11,v12,v1,v13,v14,v15,v16,v17,v18,v21
    end
end)

function kernel_4fc4cf1eba904237aefcbdb763621dca(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22)
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0, Int64}(glam_scalar_value(v14))
    glam_s_v16 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v16))
    glam_s_v17 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v17))
    glam_s_v19 = Finch.Scalar{0, Int64}(glam_scalar_value(v19))
    glam_s_v20 = Finch.Scalar{false, Bool}(glam_scalar_value(v20))
    glam_s_v21 = Finch.Scalar{0, Int64}(glam_scalar_value(v21))
    glam_results = kernel_4fc4cf1eba904237aefcbdb763621dca_scalars(v0, v1, v2, v3, glam_s_v4, glam_s_v5, v6, v7, glam_s_v8, v9, v10, v11, v12, glam_s_v13, glam_s_v14, v15, glam_s_v16, glam_s_v17, v18, glam_s_v19, glam_s_v20, glam_s_v21, v22)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v16, glam_s_v16)
    glam_scalar_store!(v17, glam_s_v17)
    glam_scalar_store!(v19, glam_s_v19)
    glam_scalar_store!(v20, glam_s_v20)
    glam_scalar_store!(v21, glam_s_v21)
    return map(x -> x === glam_s_v21 ? v21 : x === glam_s_v20 ? v20 : x === glam_s_v19 ? v19 : x === glam_s_v17 ? v17 : x === glam_s_v16 ? v16 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v8 ? v8 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 8
# arguments: #weight_prev#25758 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##G_T#25769_stored#25772 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25776_stored#25777 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#25759_alt#25801 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#25764_alt#25784 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_T#25769 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#25771 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active_result#25764 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#25760 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#25759 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##active#25759_nnz_count#25804 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#25769_stored#25772, ##G_T#25776_stored#25777, ##active#25759_alt#25801, ##active_result#25764_alt#25784, #G_T#25769, #G_stored#25771, #active#25759, #active_result#25764, #new_rank_last#25760, #weight_prev#25758, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ##active#25759_nnz_count#25804
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v12 = Finch.Scalar{0, Int64}(0)
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v15 = Finch.Scalar{0.0, Float64}(0.0)
        v16 = Finch.Scalar{0.0, Float64}(0.0)
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v18 = Finch.Scalar{0, Int64}(0)
        v19 = 1
    Finch.@finch_kernel function kernel_b1bd5153bac7412eb802884e74097886_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v18 .= 0
        for v32 = 1:v19
            let v33 = v1[v32]
                let v34 = v0[v32]
                    v17[v32] := (abs((v34 - v33)) > (0.0001 * abs(v34)))
                    v18[] += !isequal((abs((v34 - v33)) > (0.0001 * abs(v34))),false)
                end
            end
        end
        return v2,v3,v4,v5,v6,v7,v17,v8,v9,v0,v10,v11,v12,v13,v14,v15,v16,v1,v18
    end
end)

function kernel_b1bd5153bac7412eb802884e74097886(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19)
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_s_v15 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v15))
    glam_s_v16 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v16))
    glam_s_v18 = Finch.Scalar{0, Int64}(glam_scalar_value(v18))
    glam_results = kernel_b1bd5153bac7412eb802884e74097886_scalars(v0, v1, glam_s_v2, glam_s_v3, v4, v5, v6, glam_s_v7, v8, v9, v10, v11, glam_s_v12, glam_s_v13, v14, glam_s_v15, glam_s_v16, v17, glam_s_v18, v19)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v16, glam_s_v16)
    glam_scalar_store!(v18, glam_s_v18)
    return map(x -> x === glam_s_v18 ? v18 : x === glam_s_v16 ? v16 : x === glam_s_v15 ? v15 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v7 ? v7 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 9
# arguments: ##active#25759_stored#25807 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#25759 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#25769_stored#25772 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25776_stored#25777 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#25759_alt#25801 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#25764_alt#25784 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_T#25769 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#25771 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active_result#25764 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#25760 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#25758 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active#25759_use_dense#25805 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#25759_to_sparse#25808 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#25769_stored#25772, ##G_T#25776_stored#25777, ##active#25759_alt#25801, ##active#25759_to_sparse#25808, ##active#25759_use_dense#25805, ##active_result#25764_alt#25784, #G_T#25769, #G_stored#25771, #active#25759, #active_result#25764, #new_rank_last#25760, #weight_prev#25758, G, degree, iter, max_iter, rank, teleport, tolerance, weight
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = Finch.Scalar{0, Int64}(0)
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v16 = Finch.Scalar{0.0, Float64}(0.0)
        v17 = Finch.Scalar{0.0, Float64}(0.0)
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v19 = Finch.Scalar{false, Bool}(false)
        v20 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_d56ed7c8ea10419ab14e3755f3758519_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v19[] := (v0[] > (0.04 * finch_size(v1,0)))
        v20 .= false
        v20[] <<Finch.initwrite(false)>>= !(v19[])
        return v2,v3,v4,v20,v19,v5,v6,v7,v1,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18
    end
end)

function kernel_d56ed7c8ea10419ab14e3755f3758519(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0, Int64}(glam_scalar_value(v14))
    glam_s_v16 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v16))
    glam_s_v17 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v17))
    glam_s_v19 = Finch.Scalar{false, Bool}(glam_scalar_value(v19))
    glam_s_v20 = Finch.Scalar{false, Bool}(glam_scalar_value(v20))
    glam_results = kernel_d56ed7c8ea10419ab14e3755f3758519_scalars(glam_s_v0, v1, glam_s_v2, glam_s_v3, v4, v5, v6, glam_s_v7, v8, v9, v10, v11, v12, glam_s_v13, glam_s_v14, v15, glam_s_v16, glam_s_v17, v18, glam_s_v19, glam_s_v20)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v16, glam_s_v16)
    glam_scalar_store!(v17, glam_s_v17)
    glam_scalar_store!(v19, glam_s_v19)
    glam_scalar_store!(v20, glam_s_v20)
    return map(x -> x === glam_s_v20 ? v20 : x === glam_s_v19 ? v19 : x === glam_s_v17 ? v17 : x === glam_s_v16 ? v16 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v7 ? v7 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 10
# arguments: #active#25759 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#25769_stored#25772 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25776_stored#25777 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#25759_use_dense#25805 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#25764_alt#25784 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_T#25769 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#25771 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active_result#25764 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#25760 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#25758 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active#25759_alt#25801 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#25769_stored#25772, ##G_T#25776_stored#25777, ##active#25759_alt#25801, ##active#25759_use_dense#25805, ##active_result#25764_alt#25784, #G_T#25769, #G_stored#25771, #active#25759, #active_result#25764, #new_rank_last#25760, #weight_prev#25758, G, degree, iter, max_iter, rank, teleport, tolerance, weight
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{false, Bool}(false)
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v12 = Finch.Scalar{0, Int64}(0)
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v15 = Finch.Scalar{0.0, Float64}(0.0)
        v16 = Finch.Scalar{0.0, Float64}(0.0)
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v18 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v19 = 1
    Finch.@finch_kernel function kernel_78a410e61a9f43a4b19137de2b997abf_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v18 .= false
        for v32 = 1:v19
            let v33 = v0[v32]
                if !isequal(v33,false)
                    v18[v32] <<Finch.initwrite(false)>>= v33
                end
            end
        end
        return v1,v2,v18,v3,v4,v5,v6,v0,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17
    end
end)

function kernel_78a410e61a9f43a4b19137de2b997abf(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19)
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_s_v15 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v15))
    glam_s_v16 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v16))
    glam_results = kernel_78a410e61a9f43a4b19137de2b997abf_scalars(v0, glam_s_v1, glam_s_v2, glam_s_v3, v4, v5, glam_s_v6, v7, v8, v9, v10, v11, glam_s_v12, glam_s_v13, v14, glam_s_v15, glam_s_v16, v17, v18, v19)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v16, glam_s_v16)
    return map(x -> x === glam_s_v16 ? v16 : x === glam_s_v15 ? v15 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v6 ? v6 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 11
# arguments: #weight_prev#25758 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##G_T#25769_stored#25772 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25776_stored#25777 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#25759_use_dense#25805 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#25764_alt#25784 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_T#25769 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#25771 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#25759 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#25764 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#25760 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#25759_alt#25801 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#25769_stored#25772, ##G_T#25776_stored#25777, ##active#25759_alt#25801, ##active#25759_use_dense#25805, ##active_result#25764_alt#25784, #G_T#25769, #G_stored#25771, #active#25759, #active_result#25764, #new_rank_last#25760, #weight_prev#25758, G, degree, iter, max_iter, rank, teleport, tolerance, weight
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{false, Bool}(false)
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = Finch.Scalar{0, Int64}(0)
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v16 = Finch.Scalar{0.0, Float64}(0.0)
        v17 = Finch.Scalar{0.0, Float64}(0.0)
        v18 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v19 = 1
    Finch.@finch_kernel function kernel_af732a1dc28c4e6ba162a1bb4284c2ee_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v18 .= false
        for v32 = 1:v19
            let v33 = v1[v32]
                let v34 = v0[v32]
                    if !isequal((abs((v34 - v33)) > (0.0001 * abs(v34))),false)
                        v18[v32] <<Finch.initwrite(false)>>= (abs((v34 - v33)) > (0.0001 * abs(v34)))
                    end
                end
            end
        end
        return v2,v3,v18,v4,v5,v6,v7,v8,v9,v10,v0,v11,v12,v13,v14,v15,v16,v17,v1
    end
end)

function kernel_af732a1dc28c4e6ba162a1bb4284c2ee(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19)
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0, Int64}(glam_scalar_value(v14))
    glam_s_v16 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v16))
    glam_s_v17 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v17))
    glam_results = kernel_af732a1dc28c4e6ba162a1bb4284c2ee_scalars(v0, v1, glam_s_v2, glam_s_v3, glam_s_v4, v5, v6, glam_s_v7, v8, v9, v10, v11, v12, glam_s_v13, glam_s_v14, v15, glam_s_v16, glam_s_v17, v18, v19)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v16, glam_s_v16)
    glam_scalar_store!(v17, glam_s_v17)
    return map(x -> x === glam_s_v17 ? v17 : x === glam_s_v16 ? v16 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v7 ? v7 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 12
# arguments: ##active#25759_use_dense#25805 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#25769_stored#25772 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25776_stored#25777 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#25759_alt#25801 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#25764_alt#25784 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_T#25769 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#25771 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#25759 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#25764 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#25760 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#25758 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active#25759_in_dense#25803 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#25769_stored#25772, ##G_T#25776_stored#25777, ##active#25759_alt#25801, ##active#25759_in_dense#25803, ##active#25759_use_dense#25805, ##active_result#25764_alt#25784, #G_T#25769, #G_stored#25771, #active#25759, #active_result#25764, #new_rank_last#25760, #weight_prev#25758, G, degree, iter, max_iter, rank, teleport, tolerance, weight
eval(let
        v0 = Finch.Scalar{false, Bool}(false)
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = Finch.Scalar{0, Int64}(0)
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v16 = Finch.Scalar{0.0, Float64}(0.0)
        v17 = Finch.Scalar{0.0, Float64}(0.0)
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v19 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_bf6614a6177043e6b1d29393cdba66a6_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v19 .= false
        v19[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v19,v0,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18
    end
end)

function kernel_bf6614a6177043e6b1d29393cdba66a6(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0, Int64}(glam_scalar_value(v14))
    glam_s_v16 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v16))
    glam_s_v17 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v17))
    glam_s_v19 = Finch.Scalar{false, Bool}(glam_scalar_value(v19))
    glam_results = kernel_bf6614a6177043e6b1d29393cdba66a6_scalars(glam_s_v0, glam_s_v1, glam_s_v2, v3, v4, v5, glam_s_v6, v7, v8, v9, v10, v11, v12, glam_s_v13, glam_s_v14, v15, glam_s_v16, glam_s_v17, v18, glam_s_v19)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v16, glam_s_v16)
    glam_scalar_store!(v17, glam_s_v17)
    glam_scalar_store!(v19, glam_s_v19)
    return map(x -> x === glam_s_v19 ? v19 : x === glam_s_v17 ? v17 : x === glam_s_v16 ? v16 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v6 ? v6 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 13
# arguments: #active#25759 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#25758 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##G_T#25769_stored#25772 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25776_stored#25777 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#25759_alt#25801 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#25759_in_dense#25803 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#25764_alt#25784 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_T#25769 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#25771 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active_result#25764 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#25760 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0))
# produces: ##G_T#25769_stored#25772, ##G_T#25776_stored#25777, ##active#25759_alt#25801, ##active#25759_in_dense#25803, ##active_result#25764_alt#25784, #G_T#25769, #G_stored#25771, #active#25759, #active_result#25764, #new_rank_last#25760, #weight_prev#25758, G, degree, iter, max_iter, rank, teleport, tolerance, weight
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Scalar{false, Bool}(false)
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v14 = Finch.Scalar{0, Int64}(0)
        v15 = Finch.Scalar{0, Int64}(0)
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v17 = Finch.Scalar{0.0, Float64}(0.0)
        v18 = Finch.Scalar{0.0, Float64}(0.0)
        v19 = 1
    Finch.@finch_kernel function kernel_5a1bb14a667146b28f2d05f5c0941295_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        for v32 = 1:v19
            if v0[v32]
                v2[v32] := v1[v32]
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v0,v10,v11,v2,v12,v13,v14,v15,v16,v17,v18,v1
    end
end)

function kernel_5a1bb14a667146b28f2d05f5c0941295(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v14 = Finch.Scalar{0, Int64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{0, Int64}(glam_scalar_value(v15))
    glam_s_v17 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v17))
    glam_s_v18 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v18))
    glam_results = kernel_5a1bb14a667146b28f2d05f5c0941295_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, v5, glam_s_v6, v7, v8, glam_s_v9, v10, v11, v12, v13, glam_s_v14, glam_s_v15, v16, glam_s_v17, glam_s_v18, v19)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v17, glam_s_v17)
    glam_scalar_store!(v18, glam_s_v18)
    return map(x -> x === glam_s_v18 ? v18 : x === glam_s_v17 ? v17 : x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v9 ? v9 : x === glam_s_v6 ? v6 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 14
# arguments: ##active#25759_stored#25770 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#25771 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#25769 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_T#25769_stored#25772 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#25759 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#25776_stored#25777 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#25759_alt#25801 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#25759_in_dense#25803 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#25764_alt#25784 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #active_result#25764 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#25760 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#25758 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #push_pull_cost#25773 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#25774 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#25775 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#25769_stored#25772, ##G_T#25776_stored#25777, ##active#25759_alt#25801, ##active#25759_in_dense#25803, ##active_result#25764_alt#25784, #G_T#25769, #G_stored#25771, #active#25759, #active_result#25764, #new_rank_last#25760, #push_pull_condition#25775, #weight_prev#25758, G, degree, iter, max_iter, rank, teleport, tolerance, weight
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Scalar{false, Bool}(false)
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v14 = Finch.Scalar{0, Int64}(0)
        v15 = Finch.Scalar{0, Int64}(0)
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v17 = Finch.Scalar{0.0, Float64}(0.0)
        v18 = Finch.Scalar{0.0, Float64}(0.0)
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v20 = Finch.Scalar{0.0, Float64}(0.0)
        v21 = Finch.Scalar{0.0, Float64}(0.0)
        v22 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_393fa2e1ff2c4ed2a3be5d82542fddfd_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        v20[] := (max(min(v0[],finch_size(v1,0)),1) * max(v2[],1))
        v21[] := (max(finch_size(v3,0),1) * max(min(min(v0[],v4[]),(finch_size(v5,0) / max(max(v0[],v4[]),1))),1))
        v22[] := (v20[] <= v21[])
        return v4,v6,v7,v8,v9,v3,v2,v5,v10,v11,v22,v12,v1,v13,v14,v15,v16,v17,v18,v19
    end
end)

function kernel_393fa2e1ff2c4ed2a3be5d82542fddfd(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v8 = Finch.Scalar{false, Bool}(glam_scalar_value(v8))
    glam_s_v14 = Finch.Scalar{0, Int64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{0, Int64}(glam_scalar_value(v15))
    glam_s_v17 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v17))
    glam_s_v18 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v18))
    glam_s_v20 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v20))
    glam_s_v21 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v21))
    glam_s_v22 = Finch.Scalar{false, Bool}(glam_scalar_value(v22))
    glam_results = kernel_393fa2e1ff2c4ed2a3be5d82542fddfd_scalars(glam_s_v0, v1, glam_s_v2, v3, glam_s_v4, v5, glam_s_v6, v7, glam_s_v8, v9, v10, v11, v12, v13, glam_s_v14, glam_s_v15, v16, glam_s_v17, glam_s_v18, v19, glam_s_v20, glam_s_v21, glam_s_v22)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v17, glam_s_v17)
    glam_scalar_store!(v18, glam_s_v18)
    glam_scalar_store!(v20, glam_s_v20)
    glam_scalar_store!(v21, glam_s_v21)
    glam_scalar_store!(v22, glam_s_v22)
    return map(x -> x === glam_s_v22 ? v22 : x === glam_s_v21 ? v21 : x === glam_s_v20 ? v20 : x === glam_s_v18 ? v18 : x === glam_s_v17 ? v17 : x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v8 ? v8 : x === glam_s_v6 ? v6 : x === glam_s_v4 ? v4 : x === glam_s_v2 ? v2 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 15
# arguments: ##active#25759_stored#25789 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#25790 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active_result#25764 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#25769_stored#25772 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25776_stored#25777 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#25759_alt#25801 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#25759_in_dense#25803 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#25764_alt#25784 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_T#25769 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#25771 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#25759 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#25760 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#25758 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active_result#25764_est#25791 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active_result#25764_use_dense#25788 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#25769_stored#25772, ##G_T#25776_stored#25777, ##active#25759_alt#25801, ##active#25759_in_dense#25803, ##active_result#25764_alt#25784, ##active_result#25764_use_dense#25788, #G_T#25769, #G_stored#25771, #active#25759, #active_result#25764, #new_rank_last#25760, #weight_prev#25758, G, degree, iter, max_iter, rank, teleport, tolerance, weight
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Scalar{false, Bool}(false)
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v15 = Finch.Scalar{0, Int64}(0)
        v16 = Finch.Scalar{0, Int64}(0)
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v18 = Finch.Scalar{0.0, Float64}(0.0)
        v19 = Finch.Scalar{0.0, Float64}(0.0)
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v21 = Finch.Scalar{0.0, Float64}(0.0)
        v22 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_912840f6d5da4f51b5403f9c3ae96ee2_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        v21[] := min((max(min(v0[],finch_size(v1,0)),1) * max(v2[],1)),finch_size(v3,0))
        v22[] := (v21[] > (0.04 * finch_size(v3,0)))
        return v4,v5,v6,v7,v8,v22,v9,v10,v11,v3,v12,v13,v1,v14,v15,v16,v17,v18,v19,v20
    end
end)

function kernel_912840f6d5da4f51b5403f9c3ae96ee2(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{false, Bool}(glam_scalar_value(v7))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v15 = Finch.Scalar{0, Int64}(glam_scalar_value(v15))
    glam_s_v16 = Finch.Scalar{0, Int64}(glam_scalar_value(v16))
    glam_s_v18 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v18))
    glam_s_v19 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v19))
    glam_s_v21 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v21))
    glam_s_v22 = Finch.Scalar{false, Bool}(glam_scalar_value(v22))
    glam_results = kernel_912840f6d5da4f51b5403f9c3ae96ee2_scalars(glam_s_v0, v1, glam_s_v2, v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, v8, v9, glam_s_v10, v11, v12, v13, v14, glam_s_v15, glam_s_v16, v17, glam_s_v18, glam_s_v19, v20, glam_s_v21, glam_s_v22)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v16, glam_s_v16)
    glam_scalar_store!(v18, glam_s_v18)
    glam_scalar_store!(v19, glam_s_v19)
    glam_scalar_store!(v21, glam_s_v21)
    glam_scalar_store!(v22, glam_s_v22)
    return map(x -> x === glam_s_v22 ? v22 : x === glam_s_v21 ? v21 : x === glam_s_v19 ? v19 : x === glam_s_v18 ? v18 : x === glam_s_v16 ? v16 : x === glam_s_v15 ? v15 : x === glam_s_v10 ? v10 : x === glam_s_v7 ? v7 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v2 ? v2 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 16
# arguments: #active#25759 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_T#25769_stored#25772 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25776_stored#25777 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#25759_alt#25801 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#25759_in_dense#25803 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#25764_alt#25784 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_T#25769 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#25771 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #new_rank_last#25760 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#25758 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #active_result#25764 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##active_result#25764_nnz_count#25787 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#25769_stored#25772, ##G_T#25776_stored#25777, ##active#25759_alt#25801, ##active#25759_in_dense#25803, ##active_result#25764_alt#25784, #G_T#25769, #G_stored#25771, #active#25759, #active_result#25764, #new_rank_last#25760, #weight_prev#25758, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ##active_result#25764_nnz_count#25787
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Scalar{false, Bool}(false)
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v12 = Finch.Scalar{0, Int64}(0)
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v15 = Finch.Scalar{0.0, Float64}(0.0)
        v16 = Finch.Scalar{0.0, Float64}(0.0)
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v19 = Finch.Scalar{0, Int64}(0)
        v20 = 1
        v22 = 1
    Finch.@finch_kernel function kernel_4a8dbeee407b4346a2f7aa758d97993f_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v22)
        v18 .= false
        for v33 = 1:v20
            let v34 = v0[v33]
                if !isequal(v34,false)
                    for v35 = 1:v22
                        v18[v35] |= Finch.and(v34,v1[v35,v33])
                    end
                end
            end
        end
        v19 .= 0
        for v36 = 1:v22
            v19[] += !isequal(v18[v36],false)
        end
        return v2,v3,v4,v5,v6,v7,v8,v0,v18,v9,v10,v1,v11,v12,v13,v14,v15,v16,v17,v19
    end
end)

function kernel_4a8dbeee407b4346a2f7aa758d97993f(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v22)
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_s_v15 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v15))
    glam_s_v16 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v16))
    glam_s_v19 = Finch.Scalar{0, Int64}(glam_scalar_value(v19))
    glam_results = kernel_4a8dbeee407b4346a2f7aa758d97993f_scalars(v0, v1, glam_s_v2, glam_s_v3, v4, glam_s_v5, v6, v7, glam_s_v8, v9, v10, v11, glam_s_v12, glam_s_v13, v14, glam_s_v15, glam_s_v16, v17, v18, glam_s_v19, v20, v22)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v16, glam_s_v16)
    glam_scalar_store!(v19, glam_s_v19)
    return map(x -> x === glam_s_v19 ? v19 : x === glam_s_v16 ? v16 : x === glam_s_v15 ? v15 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v8 ? v8 : x === glam_s_v5 ? v5 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 17
# arguments: ##active_result#25764_stored#25792 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active_result#25764 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#25769_stored#25772 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25776_stored#25777 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#25759_alt#25801 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#25759_in_dense#25803 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#25764_alt#25784 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_T#25769 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#25771 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#25759 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#25760 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#25758 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active_result#25764_use_dense#25788 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#25764_to_sparse#25793 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#25769_stored#25772, ##G_T#25776_stored#25777, ##active#25759_alt#25801, ##active#25759_in_dense#25803, ##active_result#25764_alt#25784, ##active_result#25764_to_sparse#25793, ##active_result#25764_use_dense#25788, #G_T#25769, #G_stored#25771, #active#25759, #active_result#25764, #new_rank_last#25760, #weight_prev#25758, G, degree, iter, max_iter, rank, teleport, tolerance, weight
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Scalar{false, Bool}(false)
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v14 = Finch.Scalar{0, Int64}(0)
        v15 = Finch.Scalar{0, Int64}(0)
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v17 = Finch.Scalar{0.0, Float64}(0.0)
        v18 = Finch.Scalar{0.0, Float64}(0.0)
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v20 = Finch.Scalar{false, Bool}(false)
        v21 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_25d0d970a80a49b99dd3cb70b897b7b6_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        v20[] := (v0[] > (0.04 * finch_size(v1,0)))
        v21 .= false
        v21[] <<Finch.initwrite(false)>>= !(v20[])
        return v2,v3,v4,v5,v6,v21,v20,v7,v8,v9,v1,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19
    end
end)

function kernel_25d0d970a80a49b99dd3cb70b897b7b6(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v14 = Finch.Scalar{0, Int64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{0, Int64}(glam_scalar_value(v15))
    glam_s_v17 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v17))
    glam_s_v18 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v18))
    glam_s_v20 = Finch.Scalar{false, Bool}(glam_scalar_value(v20))
    glam_s_v21 = Finch.Scalar{false, Bool}(glam_scalar_value(v21))
    glam_results = kernel_25d0d970a80a49b99dd3cb70b897b7b6_scalars(glam_s_v0, v1, glam_s_v2, glam_s_v3, v4, glam_s_v5, v6, v7, glam_s_v8, v9, v10, v11, v12, v13, glam_s_v14, glam_s_v15, v16, glam_s_v17, glam_s_v18, v19, glam_s_v20, glam_s_v21)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v17, glam_s_v17)
    glam_scalar_store!(v18, glam_s_v18)
    glam_scalar_store!(v20, glam_s_v20)
    glam_scalar_store!(v21, glam_s_v21)
    return map(x -> x === glam_s_v21 ? v21 : x === glam_s_v20 ? v20 : x === glam_s_v18 ? v18 : x === glam_s_v17 ? v17 : x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v8 ? v8 : x === glam_s_v5 ? v5 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 18
# arguments: #active_result#25764 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#25769_stored#25772 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25776_stored#25777 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#25759_alt#25801 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#25759_in_dense#25803 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#25764_use_dense#25788 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#25769 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#25771 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#25759 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#25760 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#25758 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active_result#25764_alt#25784 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#25769_stored#25772, ##G_T#25776_stored#25777, ##active#25759_alt#25801, ##active#25759_in_dense#25803, ##active_result#25764_alt#25784, ##active_result#25764_use_dense#25788, #G_T#25769, #G_stored#25771, #active#25759, #active_result#25764, #new_rank_last#25760, #weight_prev#25758, G, degree, iter, max_iter, rank, teleport, tolerance, weight
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Scalar{false, Bool}(false)
        v5 = Finch.Scalar{false, Bool}(false)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = Finch.Scalar{0, Int64}(0)
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v16 = Finch.Scalar{0.0, Float64}(0.0)
        v17 = Finch.Scalar{0.0, Float64}(0.0)
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v19 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v20 = 1
    Finch.@finch_kernel function kernel_0eaba8b2f6914b4eb8ac077f9dc8c3eb_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v19 .= false
        for v33 = 1:v20
            let v34 = v0[v33]
                if !isequal(v34,false)
                    v19[v33] <<Finch.initwrite(false)>>= v34
                end
            end
        end
        return v1,v2,v3,v4,v19,v5,v6,v7,v8,v0,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18
    end
end)

function kernel_0eaba8b2f6914b4eb8ac077f9dc8c3eb(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20)
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0, Int64}(glam_scalar_value(v14))
    glam_s_v16 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v16))
    glam_s_v17 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v17))
    glam_results = kernel_0eaba8b2f6914b4eb8ac077f9dc8c3eb_scalars(v0, glam_s_v1, glam_s_v2, v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, v8, v9, v10, v11, v12, glam_s_v13, glam_s_v14, v15, glam_s_v16, glam_s_v17, v18, v19, v20)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v16, glam_s_v16)
    glam_scalar_store!(v17, glam_s_v17)
    return map(x -> x === glam_s_v17 ? v17 : x === glam_s_v16 ? v16 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v7 ? v7 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 19
# arguments: #active#25759 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_T#25769_stored#25772 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25776_stored#25777 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#25759_alt#25801 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#25759_in_dense#25803 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#25764_use_dense#25788 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#25769 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#25771 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active_result#25764 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#25760 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#25758 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active_result#25764_alt#25784 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#25769_stored#25772, ##G_T#25776_stored#25777, ##active#25759_alt#25801, ##active#25759_in_dense#25803, ##active_result#25764_alt#25784, ##active_result#25764_use_dense#25788, #G_T#25769, #G_stored#25771, #active#25759, #active_result#25764, #new_rank_last#25760, #weight_prev#25758, G, degree, iter, max_iter, rank, teleport, tolerance, weight
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Scalar{false, Bool}(false)
        v6 = Finch.Scalar{false, Bool}(false)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = Finch.Scalar{0, Int64}(0)
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v16 = Finch.Scalar{0.0, Float64}(0.0)
        v17 = Finch.Scalar{0.0, Float64}(0.0)
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v19 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v20 = 1
        v22 = 1
    Finch.@finch_kernel function kernel_5153c77e610f41dca1bf0a7c372d2b80_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v22)
        v19 .= false
        for v33 = 1:v20
            let v34 = v0[v33]
                if !isequal(v34,false)
                    for v35 = 1:v22
                        let v36 = v1[v35,v33]
                            if !isequal(Finch.and(v34,v36),false)
                                v19[v35] |= Finch.and(v34,v36)
                            end
                        end
                    end
                end
            end
        end
        return v2,v3,v4,v5,v19,v6,v7,v8,v0,v9,v10,v11,v1,v12,v13,v14,v15,v16,v17,v18
    end
end)

function kernel_5153c77e610f41dca1bf0a7c372d2b80(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v22)
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0, Int64}(glam_scalar_value(v14))
    glam_s_v16 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v16))
    glam_s_v17 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v17))
    glam_results = kernel_5153c77e610f41dca1bf0a7c372d2b80_scalars(v0, v1, glam_s_v2, glam_s_v3, v4, glam_s_v5, glam_s_v6, v7, glam_s_v8, v9, v10, v11, v12, glam_s_v13, glam_s_v14, v15, glam_s_v16, glam_s_v17, v18, v19, v20, v22)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v16, glam_s_v16)
    glam_scalar_store!(v17, glam_s_v17)
    return map(x -> x === glam_s_v17 ? v17 : x === glam_s_v16 ? v16 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v8 ? v8 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 20
# arguments: ##active_result#25764_use_dense#25788 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#25769_stored#25772 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25776_stored#25777 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#25759_alt#25801 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#25759_in_dense#25803 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#25764_alt#25784 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_T#25769 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#25771 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#25759 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#25764 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#25760 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#25758 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active_result#25764_in_dense#25786 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#25769_stored#25772, ##G_T#25776_stored#25777, ##active#25759_alt#25801, ##active#25759_in_dense#25803, ##active_result#25764_alt#25784, ##active_result#25764_in_dense#25786, #G_T#25769, #G_stored#25771, #active#25759, #active_result#25764, #new_rank_last#25760, #weight_prev#25758, G, degree, iter, max_iter, rank, teleport, tolerance, weight
eval(let
        v0 = Finch.Scalar{false, Bool}(false)
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Scalar{false, Bool}(false)
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v14 = Finch.Scalar{0, Int64}(0)
        v15 = Finch.Scalar{0, Int64}(0)
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v17 = Finch.Scalar{0.0, Float64}(0.0)
        v18 = Finch.Scalar{0.0, Float64}(0.0)
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v20 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_8f357efaaedf40729e1df3909c8e5cf4_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v20 .= false
        v20[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v5,v20,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19
    end
end)

function kernel_8f357efaaedf40729e1df3909c8e5cf4(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v14 = Finch.Scalar{0, Int64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{0, Int64}(glam_scalar_value(v15))
    glam_s_v17 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v17))
    glam_s_v18 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v18))
    glam_s_v20 = Finch.Scalar{false, Bool}(glam_scalar_value(v20))
    glam_results = kernel_8f357efaaedf40729e1df3909c8e5cf4_scalars(glam_s_v0, glam_s_v1, glam_s_v2, v3, glam_s_v4, v5, v6, glam_s_v7, v8, v9, v10, v11, v12, v13, glam_s_v14, glam_s_v15, v16, glam_s_v17, glam_s_v18, v19, glam_s_v20)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v17, glam_s_v17)
    glam_scalar_store!(v18, glam_s_v18)
    glam_scalar_store!(v20, glam_s_v20)
    return map(x -> x === glam_s_v20 ? v20 : x === glam_s_v18 ? v18 : x === glam_s_v17 ? v17 : x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v7 ? v7 : x === glam_s_v4 ? v4 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 21
# arguments: #G_T#25769 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##active#25759_stored#25795 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25769_stored#25796 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#25759 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#25764 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#25769_stored#25772 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25776_stored#25777 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#25759_alt#25801 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#25759_in_dense#25803 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#25764_alt#25784 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_stored#25771 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #new_rank_last#25760 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#25758 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active_result#25764_est#25797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active_result#25764_use_dense#25794 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#25769_stored#25772, ##G_T#25776_stored#25777, ##active#25759_alt#25801, ##active#25759_in_dense#25803, ##active_result#25764_alt#25784, ##active_result#25764_use_dense#25794, #G_T#25769, #G_stored#25771, #active#25759, #active_result#25764, #new_rank_last#25760, #weight_prev#25758, G, degree, iter, max_iter, rank, teleport, tolerance, weight
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Scalar{false, Bool}(false)
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v15 = Finch.Scalar{0, Int64}(0)
        v16 = Finch.Scalar{0, Int64}(0)
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v18 = Finch.Scalar{0.0, Float64}(0.0)
        v19 = Finch.Scalar{0.0, Float64}(0.0)
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v21 = Finch.Scalar{0.0, Float64}(0.0)
        v22 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_6655ae1b064748569a5995eadabf0ffc_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        v21[] := min((max(finch_size(v0,0),1) * max(min(min(v1[],v2[]),(finch_size(v3,0) / max(max(v1[],v2[]),1))),1)),finch_size(v4,0))
        v22[] := (v21[] > (0.04 * finch_size(v4,0)))
        return v5,v6,v7,v8,v9,v22,v0,v10,v3,v4,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20
    end
end)

function kernel_6655ae1b064748569a5995eadabf0ffc(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22)
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v8 = Finch.Scalar{false, Bool}(glam_scalar_value(v8))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v15 = Finch.Scalar{0, Int64}(glam_scalar_value(v15))
    glam_s_v16 = Finch.Scalar{0, Int64}(glam_scalar_value(v16))
    glam_s_v18 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v18))
    glam_s_v19 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v19))
    glam_s_v21 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v21))
    glam_s_v22 = Finch.Scalar{false, Bool}(glam_scalar_value(v22))
    glam_results = kernel_6655ae1b064748569a5995eadabf0ffc_scalars(v0, glam_s_v1, glam_s_v2, v3, v4, glam_s_v5, glam_s_v6, v7, glam_s_v8, v9, glam_s_v10, v11, v12, v13, v14, glam_s_v15, glam_s_v16, v17, glam_s_v18, glam_s_v19, v20, glam_s_v21, glam_s_v22)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v16, glam_s_v16)
    glam_scalar_store!(v18, glam_s_v18)
    glam_scalar_store!(v19, glam_s_v19)
    glam_scalar_store!(v21, glam_s_v21)
    glam_scalar_store!(v22, glam_s_v22)
    return map(x -> x === glam_s_v22 ? v22 : x === glam_s_v21 ? v21 : x === glam_s_v19 ? v19 : x === glam_s_v18 ? v18 : x === glam_s_v16 ? v16 : x === glam_s_v15 ? v15 : x === glam_s_v10 ? v10 : x === glam_s_v8 ? v8 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 22
# arguments: #active#25759 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#25769 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_T#25769_stored#25772 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25776_stored#25777 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#25759_alt#25801 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#25759_in_dense#25803 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#25764_alt#25784 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_stored#25771 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #new_rank_last#25760 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#25758 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #active_result#25764 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##active_result#25764_nnz_count#25787 :: FiberTensorFType(ElementLevelFType(fv=0)), #short_circuit#26982 :: ShortCircuitScalarFType(_fill_value=StaticFill(False), _element_type=finch.bool)
# produces: ##G_T#25769_stored#25772, ##G_T#25776_stored#25777, ##active#25759_alt#25801, ##active#25759_in_dense#25803, ##active_result#25764_alt#25784, #G_T#25769, #G_stored#25771, #active#25759, #active_result#25764, #new_rank_last#25760, #weight_prev#25758, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ##active_result#25764_nnz_count#25787
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Scalar{false, Bool}(false)
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v12 = Finch.Scalar{0, Int64}(0)
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v15 = Finch.Scalar{0.0, Float64}(0.0)
        v16 = Finch.Scalar{0.0, Float64}(0.0)
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v19 = Finch.Scalar{0, Int64}(0)
        v20 = Finch.ShortCircuitScalar{false, Bool}()
        v21 = 1
        v22 = 1
    Finch.@finch_kernel function kernel_0c44b3e95f8848f69a2bfa767418cd81_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        v18 .= false
        v19 .= 0
        for v34 = 1:v22
            v20 .= false
            for v35 = 1:v21
                v20[] |= Finch.and(v0[v35],v1[v35,v34])
            end
            v18[v34] |= v20[]
            v19[] += !isequal(v20[],false)
        end
        return v2,v3,v4,v5,v6,v1,v7,v0,v18,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v19
    end
end)

function kernel_0c44b3e95f8848f69a2bfa767418cd81(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22)
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_s_v15 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v15))
    glam_s_v16 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v16))
    glam_s_v19 = Finch.Scalar{0, Int64}(glam_scalar_value(v19))
    glam_results = kernel_0c44b3e95f8848f69a2bfa767418cd81_scalars(v0, v1, glam_s_v2, glam_s_v3, v4, glam_s_v5, v6, glam_s_v7, v8, v9, v10, v11, glam_s_v12, glam_s_v13, v14, glam_s_v15, glam_s_v16, v17, v18, glam_s_v19, v20, v21, v22)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v16, glam_s_v16)
    glam_scalar_store!(v19, glam_s_v19)
    return map(x -> x === glam_s_v19 ? v19 : x === glam_s_v16 ? v16 : x === glam_s_v15 ? v15 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v7 ? v7 : x === glam_s_v5 ? v5 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 23
# arguments: ##active_result#25764_stored#25798 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active_result#25764 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#25769_stored#25772 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25776_stored#25777 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#25759_alt#25801 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#25759_in_dense#25803 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#25764_alt#25784 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_T#25769 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#25771 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#25759 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#25760 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#25758 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active_result#25764_use_dense#25794 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#25764_to_sparse#25799 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#25769_stored#25772, ##G_T#25776_stored#25777, ##active#25759_alt#25801, ##active#25759_in_dense#25803, ##active_result#25764_alt#25784, ##active_result#25764_to_sparse#25799, ##active_result#25764_use_dense#25794, #G_T#25769, #G_stored#25771, #active#25759, #active_result#25764, #new_rank_last#25760, #weight_prev#25758, G, degree, iter, max_iter, rank, teleport, tolerance, weight
# reuses kernel_25d0d970a80a49b99dd3cb70b897b7b6

# block kernel 24
# arguments: #active_result#25764 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#25769_stored#25772 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25776_stored#25777 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#25759_alt#25801 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#25759_in_dense#25803 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#25764_use_dense#25794 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#25769 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#25771 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#25759 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#25760 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#25758 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active_result#25764_alt#25784 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#25769_stored#25772, ##G_T#25776_stored#25777, ##active#25759_alt#25801, ##active#25759_in_dense#25803, ##active_result#25764_alt#25784, ##active_result#25764_use_dense#25794, #G_T#25769, #G_stored#25771, #active#25759, #active_result#25764, #new_rank_last#25760, #weight_prev#25758, G, degree, iter, max_iter, rank, teleport, tolerance, weight
# reuses kernel_0eaba8b2f6914b4eb8ac077f9dc8c3eb

# block kernel 25
# arguments: #active#25759 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#25769 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_T#25769_stored#25772 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25776_stored#25777 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#25759_alt#25801 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#25759_in_dense#25803 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#25764_use_dense#25794 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#25771 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active_result#25764 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#25760 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#25758 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active_result#25764_alt#25784 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #short_circuit#27040 :: ShortCircuitScalarFType(_fill_value=StaticFill(False), _element_type=finch.bool)
# produces: ##G_T#25769_stored#25772, ##G_T#25776_stored#25777, ##active#25759_alt#25801, ##active#25759_in_dense#25803, ##active_result#25764_alt#25784, ##active_result#25764_use_dense#25794, #G_T#25769, #G_stored#25771, #active#25759, #active_result#25764, #new_rank_last#25760, #weight_prev#25758, G, degree, iter, max_iter, rank, teleport, tolerance, weight
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Scalar{false, Bool}(false)
        v6 = Finch.Scalar{false, Bool}(false)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = Finch.Scalar{0, Int64}(0)
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v16 = Finch.Scalar{0.0, Float64}(0.0)
        v17 = Finch.Scalar{0.0, Float64}(0.0)
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v19 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v20 = Finch.ShortCircuitScalar{false, Bool}()
        v21 = 1
        v22 = 1
    Finch.@finch_kernel function kernel_224ffced521f438d806e6c0b1eb177d1_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        v19 .= false
        for v34 = 1:v22
            v20 .= false
            for v35 = 1:v21
                v20[] |= Finch.and(v0[v35],v1[v35,v34])
            end
            if !isequal(v20[],false)
                v19[v34] |= v20[]
            end
        end
        return v2,v3,v4,v5,v19,v6,v1,v7,v0,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18
    end
end)

function kernel_224ffced521f438d806e6c0b1eb177d1(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22)
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0, Int64}(glam_scalar_value(v14))
    glam_s_v16 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v16))
    glam_s_v17 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v17))
    glam_results = kernel_224ffced521f438d806e6c0b1eb177d1_scalars(v0, v1, glam_s_v2, glam_s_v3, v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, v9, v10, v11, v12, glam_s_v13, glam_s_v14, v15, glam_s_v16, glam_s_v17, v18, v19, v20, v21, v22)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v16, glam_s_v16)
    glam_scalar_store!(v17, glam_s_v17)
    return map(x -> x === glam_s_v17 ? v17 : x === glam_s_v16 ? v16 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 26
# arguments: ##active_result#25764_use_dense#25794 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#25769_stored#25772 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25776_stored#25777 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#25759_alt#25801 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#25759_in_dense#25803 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#25764_alt#25784 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_T#25769 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#25771 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#25759 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#25764 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#25760 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#25758 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active_result#25764_in_dense#25786 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#25769_stored#25772, ##G_T#25776_stored#25777, ##active#25759_alt#25801, ##active#25759_in_dense#25803, ##active_result#25764_alt#25784, ##active_result#25764_in_dense#25786, #G_T#25769, #G_stored#25771, #active#25759, #active_result#25764, #new_rank_last#25760, #weight_prev#25758, G, degree, iter, max_iter, rank, teleport, tolerance, weight
# reuses kernel_8f357efaaedf40729e1df3909c8e5cf4

# block kernel 27
# arguments: ##active#25759_alt#25801 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#25758 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##G_T#25769_stored#25772 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25776_stored#25777 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#25759_in_dense#25803 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#25764_alt#25784 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_T#25769 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#25771 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#25759 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#25764 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#25760 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0))
# produces: ##G_T#25769_stored#25772, ##G_T#25776_stored#25777, ##active#25759_alt#25801, ##active#25759_in_dense#25803, ##active_result#25764_alt#25784, #G_T#25769, #G_stored#25771, #active#25759, #active_result#25764, #new_rank_last#25760, #weight_prev#25758, G, degree, iter, max_iter, rank, teleport, tolerance, weight
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{false, Bool}(false)
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v14 = Finch.Scalar{0, Int64}(0)
        v15 = Finch.Scalar{0, Int64}(0)
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v17 = Finch.Scalar{0.0, Float64}(0.0)
        v18 = Finch.Scalar{0.0, Float64}(0.0)
        v19 = 1
    Finch.@finch_kernel function kernel_fa9d7f868d2c4cdaaa9fa2e5105776c6_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        for v32 = 1:v19
            if v0[v32]
                v2[v32] := v1[v32]
            end
        end
        return v3,v4,v0,v5,v6,v7,v8,v9,v10,v11,v2,v12,v13,v14,v15,v16,v17,v18,v1
    end
end)

function kernel_fa9d7f868d2c4cdaaa9fa2e5105776c6(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v14 = Finch.Scalar{0, Int64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{0, Int64}(glam_scalar_value(v15))
    glam_s_v17 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v17))
    glam_s_v18 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v18))
    glam_results = kernel_fa9d7f868d2c4cdaaa9fa2e5105776c6_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, v7, glam_s_v8, v9, v10, v11, v12, v13, glam_s_v14, glam_s_v15, v16, glam_s_v17, glam_s_v18, v19)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v17, glam_s_v17)
    glam_scalar_store!(v18, glam_s_v18)
    return map(x -> x === glam_s_v18 ? v18 : x === glam_s_v17 ? v17 : x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v8 ? v8 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 28
# arguments: ##active#25759_stored#25770 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#25771 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#25769 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_T#25769_stored#25772 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#25759_alt#25801 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#25776_stored#25777 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#25759_in_dense#25803 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#25764_alt#25784 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #active#25759 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#25764 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#25760 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#25758 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #push_pull_cost#25773 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#25774 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#25775 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#25769_stored#25772, ##G_T#25776_stored#25777, ##active#25759_alt#25801, ##active#25759_in_dense#25803, ##active_result#25764_alt#25784, #G_T#25769, #G_stored#25771, #active#25759, #active_result#25764, #new_rank_last#25760, #push_pull_condition#25775, #weight_prev#25758, G, degree, iter, max_iter, rank, teleport, tolerance, weight
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{false, Bool}(false)
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v14 = Finch.Scalar{0, Int64}(0)
        v15 = Finch.Scalar{0, Int64}(0)
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v17 = Finch.Scalar{0.0, Float64}(0.0)
        v18 = Finch.Scalar{0.0, Float64}(0.0)
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v20 = Finch.Scalar{0.0, Float64}(0.0)
        v21 = Finch.Scalar{0.0, Float64}(0.0)
        v22 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_8f619c6624d44110a5a12a95d6319b2b_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        v20[] := (max(min(v0[],finch_size(v1,0)),1) * max(v2[],1))
        v21[] := (max(finch_size(v3,0),1) * max(min(min(v0[],v4[]),(finch_size(v5,0) / max(max(v0[],v4[]),1))),1))
        v22[] := (v20[] <= v21[])
        return v4,v6,v5,v7,v8,v3,v2,v9,v10,v11,v22,v12,v1,v13,v14,v15,v16,v17,v18,v19
    end
end)

function kernel_8f619c6624d44110a5a12a95d6319b2b(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{false, Bool}(glam_scalar_value(v7))
    glam_s_v14 = Finch.Scalar{0, Int64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{0, Int64}(glam_scalar_value(v15))
    glam_s_v17 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v17))
    glam_s_v18 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v18))
    glam_s_v20 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v20))
    glam_s_v21 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v21))
    glam_s_v22 = Finch.Scalar{false, Bool}(glam_scalar_value(v22))
    glam_results = kernel_8f619c6624d44110a5a12a95d6319b2b_scalars(glam_s_v0, v1, glam_s_v2, v3, glam_s_v4, v5, glam_s_v6, glam_s_v7, v8, v9, v10, v11, v12, v13, glam_s_v14, glam_s_v15, v16, glam_s_v17, glam_s_v18, v19, glam_s_v20, glam_s_v21, glam_s_v22)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v17, glam_s_v17)
    glam_scalar_store!(v18, glam_s_v18)
    glam_scalar_store!(v20, glam_s_v20)
    glam_scalar_store!(v21, glam_s_v21)
    glam_scalar_store!(v22, glam_s_v22)
    return map(x -> x === glam_s_v22 ? v22 : x === glam_s_v21 ? v21 : x === glam_s_v20 ? v20 : x === glam_s_v18 ? v18 : x === glam_s_v17 ? v17 : x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v4 ? v4 : x === glam_s_v2 ? v2 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 29
# arguments: ##active#25759_stored#25789 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#25790 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active_result#25764 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#25769_stored#25772 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25776_stored#25777 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#25759_alt#25801 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#25759_in_dense#25803 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#25764_alt#25784 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_T#25769 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#25771 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#25759 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#25760 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#25758 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active_result#25764_est#25791 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active_result#25764_use_dense#25788 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#25769_stored#25772, ##G_T#25776_stored#25777, ##active#25759_alt#25801, ##active#25759_in_dense#25803, ##active_result#25764_alt#25784, ##active_result#25764_use_dense#25788, #G_T#25769, #G_stored#25771, #active#25759, #active_result#25764, #new_rank_last#25760, #weight_prev#25758, G, degree, iter, max_iter, rank, teleport, tolerance, weight
# reuses kernel_912840f6d5da4f51b5403f9c3ae96ee2

# block kernel 30
# arguments: ##active#25759_alt#25801 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_T#25769_stored#25772 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25776_stored#25777 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#25759_in_dense#25803 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#25764_alt#25784 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_T#25769 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#25771 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#25759 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#25760 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#25758 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #active_result#25764 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##active_result#25764_nnz_count#25787 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#25769_stored#25772, ##G_T#25776_stored#25777, ##active#25759_alt#25801, ##active#25759_in_dense#25803, ##active_result#25764_alt#25784, #G_T#25769, #G_stored#25771, #active#25759, #active_result#25764, #new_rank_last#25760, #weight_prev#25758, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ##active_result#25764_nnz_count#25787
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{false, Bool}(false)
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v12 = Finch.Scalar{0, Int64}(0)
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v15 = Finch.Scalar{0.0, Float64}(0.0)
        v16 = Finch.Scalar{0.0, Float64}(0.0)
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v19 = Finch.Scalar{0, Int64}(0)
        v20 = 1
        v22 = 1
    Finch.@finch_kernel function kernel_80d5f04ef0444704ada6c7bdc8bfc805_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v22)
        v18 .= false
        for v33 = 1:v20
            let v34 = v0[v33]
                if !isequal(v34,false)
                    for v35 = 1:v22
                        v18[v35] |= Finch.and(v34,v1[v35,v33])
                    end
                end
            end
        end
        v19 .= 0
        for v36 = 1:v22
            v19[] += !isequal(v18[v36],false)
        end
        return v2,v3,v0,v4,v5,v6,v7,v8,v18,v9,v10,v1,v11,v12,v13,v14,v15,v16,v17,v19
    end
end)

function kernel_80d5f04ef0444704ada6c7bdc8bfc805(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v22)
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_s_v15 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v15))
    glam_s_v16 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v16))
    glam_s_v19 = Finch.Scalar{0, Int64}(glam_scalar_value(v19))
    glam_results = kernel_80d5f04ef0444704ada6c7bdc8bfc805_scalars(v0, v1, glam_s_v2, glam_s_v3, glam_s_v4, v5, v6, glam_s_v7, v8, v9, v10, v11, glam_s_v12, glam_s_v13, v14, glam_s_v15, glam_s_v16, v17, v18, glam_s_v19, v20, v22)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v16, glam_s_v16)
    glam_scalar_store!(v19, glam_s_v19)
    return map(x -> x === glam_s_v19 ? v19 : x === glam_s_v16 ? v16 : x === glam_s_v15 ? v15 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v7 ? v7 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 31
# arguments: ##active_result#25764_stored#25792 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active_result#25764 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#25769_stored#25772 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25776_stored#25777 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#25759_alt#25801 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#25759_in_dense#25803 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#25764_alt#25784 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_T#25769 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#25771 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#25759 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#25760 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#25758 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active_result#25764_use_dense#25788 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#25764_to_sparse#25793 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#25769_stored#25772, ##G_T#25776_stored#25777, ##active#25759_alt#25801, ##active#25759_in_dense#25803, ##active_result#25764_alt#25784, ##active_result#25764_to_sparse#25793, ##active_result#25764_use_dense#25788, #G_T#25769, #G_stored#25771, #active#25759, #active_result#25764, #new_rank_last#25760, #weight_prev#25758, G, degree, iter, max_iter, rank, teleport, tolerance, weight
# reuses kernel_25d0d970a80a49b99dd3cb70b897b7b6

# block kernel 32
# arguments: #active_result#25764 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#25769_stored#25772 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25776_stored#25777 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#25759_alt#25801 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#25759_in_dense#25803 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#25764_use_dense#25788 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#25769 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#25771 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#25759 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#25760 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#25758 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active_result#25764_alt#25784 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#25769_stored#25772, ##G_T#25776_stored#25777, ##active#25759_alt#25801, ##active#25759_in_dense#25803, ##active_result#25764_alt#25784, ##active_result#25764_use_dense#25788, #G_T#25769, #G_stored#25771, #active#25759, #active_result#25764, #new_rank_last#25760, #weight_prev#25758, G, degree, iter, max_iter, rank, teleport, tolerance, weight
# reuses kernel_0eaba8b2f6914b4eb8ac077f9dc8c3eb

# block kernel 33
# arguments: ##active#25759_alt#25801 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_T#25769_stored#25772 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25776_stored#25777 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#25759_in_dense#25803 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#25764_use_dense#25788 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#25769 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#25771 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#25759 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#25764 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#25760 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#25758 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active_result#25764_alt#25784 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#25769_stored#25772, ##G_T#25776_stored#25777, ##active#25759_alt#25801, ##active#25759_in_dense#25803, ##active_result#25764_alt#25784, ##active_result#25764_use_dense#25788, #G_T#25769, #G_stored#25771, #active#25759, #active_result#25764, #new_rank_last#25760, #weight_prev#25758, G, degree, iter, max_iter, rank, teleport, tolerance, weight
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{false, Bool}(false)
        v5 = Finch.Scalar{false, Bool}(false)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = Finch.Scalar{0, Int64}(0)
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v16 = Finch.Scalar{0.0, Float64}(0.0)
        v17 = Finch.Scalar{0.0, Float64}(0.0)
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v19 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v20 = 1
        v22 = 1
    Finch.@finch_kernel function kernel_85e691406b474046b6e2f5e13baadfb3_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v22)
        v19 .= false
        for v33 = 1:v20
            let v34 = v0[v33]
                if !isequal(v34,false)
                    for v35 = 1:v22
                        let v36 = v1[v35,v33]
                            if !isequal(Finch.and(v34,v36),false)
                                v19[v35] |= Finch.and(v34,v36)
                            end
                        end
                    end
                end
            end
        end
        return v2,v3,v0,v4,v19,v5,v6,v7,v8,v9,v10,v11,v1,v12,v13,v14,v15,v16,v17,v18
    end
end)

function kernel_85e691406b474046b6e2f5e13baadfb3(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v22)
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0, Int64}(glam_scalar_value(v14))
    glam_s_v16 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v16))
    glam_s_v17 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v17))
    glam_results = kernel_85e691406b474046b6e2f5e13baadfb3_scalars(v0, v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, v8, v9, v10, v11, v12, glam_s_v13, glam_s_v14, v15, glam_s_v16, glam_s_v17, v18, v19, v20, v22)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v16, glam_s_v16)
    glam_scalar_store!(v17, glam_s_v17)
    return map(x -> x === glam_s_v17 ? v17 : x === glam_s_v16 ? v16 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v7 ? v7 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 34
# arguments: ##active_result#25764_use_dense#25788 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#25769_stored#25772 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25776_stored#25777 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#25759_alt#25801 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#25759_in_dense#25803 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#25764_alt#25784 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_T#25769 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#25771 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#25759 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#25764 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#25760 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#25758 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active_result#25764_in_dense#25786 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#25769_stored#25772, ##G_T#25776_stored#25777, ##active#25759_alt#25801, ##active#25759_in_dense#25803, ##active_result#25764_alt#25784, ##active_result#25764_in_dense#25786, #G_T#25769, #G_stored#25771, #active#25759, #active_result#25764, #new_rank_last#25760, #weight_prev#25758, G, degree, iter, max_iter, rank, teleport, tolerance, weight
# reuses kernel_8f357efaaedf40729e1df3909c8e5cf4

# block kernel 35
# arguments: #G_T#25769 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##active#25759_stored#25795 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25769_stored#25796 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#25759_alt#25801 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #active_result#25764 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#25769_stored#25772 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25776_stored#25777 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#25759_in_dense#25803 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#25764_alt#25784 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_stored#25771 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#25759 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#25760 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#25758 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active_result#25764_est#25797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active_result#25764_use_dense#25794 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#25769_stored#25772, ##G_T#25776_stored#25777, ##active#25759_alt#25801, ##active#25759_in_dense#25803, ##active_result#25764_alt#25784, ##active_result#25764_use_dense#25794, #G_T#25769, #G_stored#25771, #active#25759, #active_result#25764, #new_rank_last#25760, #weight_prev#25758, G, degree, iter, max_iter, rank, teleport, tolerance, weight
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{false, Bool}(false)
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v15 = Finch.Scalar{0, Int64}(0)
        v16 = Finch.Scalar{0, Int64}(0)
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v18 = Finch.Scalar{0.0, Float64}(0.0)
        v19 = Finch.Scalar{0.0, Float64}(0.0)
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v21 = Finch.Scalar{0.0, Float64}(0.0)
        v22 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_c1a5a4528b434e5eb5776252ba287ae5_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        v21[] := min((max(finch_size(v0,0),1) * max(min(min(v1[],v2[]),(finch_size(v3,0) / max(max(v1[],v2[]),1))),1)),finch_size(v4,0))
        v22[] := (v21[] > (0.04 * finch_size(v4,0)))
        return v5,v6,v3,v7,v8,v22,v0,v9,v10,v4,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20
    end
end)

function kernel_c1a5a4528b434e5eb5776252ba287ae5(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22)
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{false, Bool}(glam_scalar_value(v7))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v15 = Finch.Scalar{0, Int64}(glam_scalar_value(v15))
    glam_s_v16 = Finch.Scalar{0, Int64}(glam_scalar_value(v16))
    glam_s_v18 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v18))
    glam_s_v19 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v19))
    glam_s_v21 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v21))
    glam_s_v22 = Finch.Scalar{false, Bool}(glam_scalar_value(v22))
    glam_results = kernel_c1a5a4528b434e5eb5776252ba287ae5_scalars(v0, glam_s_v1, glam_s_v2, v3, v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, v10, v11, v12, v13, v14, glam_s_v15, glam_s_v16, v17, glam_s_v18, glam_s_v19, v20, glam_s_v21, glam_s_v22)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v16, glam_s_v16)
    glam_scalar_store!(v18, glam_s_v18)
    glam_scalar_store!(v19, glam_s_v19)
    glam_scalar_store!(v21, glam_s_v21)
    glam_scalar_store!(v22, glam_s_v22)
    return map(x -> x === glam_s_v22 ? v22 : x === glam_s_v21 ? v21 : x === glam_s_v19 ? v19 : x === glam_s_v18 ? v18 : x === glam_s_v16 ? v16 : x === glam_s_v15 ? v15 : x === glam_s_v9 ? v9 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 36
# arguments: ##active#25759_alt#25801 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_T#25769 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_T#25769_stored#25772 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25776_stored#25777 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#25759_in_dense#25803 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#25764_alt#25784 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_stored#25771 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#25759 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#25760 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#25758 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #active_result#25764 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##active_result#25764_nnz_count#25787 :: FiberTensorFType(ElementLevelFType(fv=0)), #short_circuit#27718 :: ShortCircuitScalarFType(_fill_value=StaticFill(False), _element_type=finch.bool)
# produces: ##G_T#25769_stored#25772, ##G_T#25776_stored#25777, ##active#25759_alt#25801, ##active#25759_in_dense#25803, ##active_result#25764_alt#25784, #G_T#25769, #G_stored#25771, #active#25759, #active_result#25764, #new_rank_last#25760, #weight_prev#25758, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ##active_result#25764_nnz_count#25787
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{false, Bool}(false)
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v12 = Finch.Scalar{0, Int64}(0)
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v15 = Finch.Scalar{0.0, Float64}(0.0)
        v16 = Finch.Scalar{0.0, Float64}(0.0)
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v19 = Finch.Scalar{0, Int64}(0)
        v20 = Finch.ShortCircuitScalar{false, Bool}()
        v21 = 1
        v22 = 1
    Finch.@finch_kernel function kernel_30da7bece4b94135a917ce3691257589_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        v18 .= false
        v19 .= 0
        for v34 = 1:v22
            v20 .= false
            for v35 = 1:v21
                v20[] |= Finch.and(v0[Finch.follow(v35)],v1[v35,v34])
            end
            v18[v34] |= v20[]
            v19[] += !isequal(v20[],false)
        end
        return v2,v3,v0,v4,v5,v1,v6,v7,v18,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v19
    end
end)

function kernel_30da7bece4b94135a917ce3691257589(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22)
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_s_v15 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v15))
    glam_s_v16 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v16))
    glam_s_v19 = Finch.Scalar{0, Int64}(glam_scalar_value(v19))
    glam_results = kernel_30da7bece4b94135a917ce3691257589_scalars(v0, v1, glam_s_v2, glam_s_v3, glam_s_v4, v5, glam_s_v6, v7, v8, v9, v10, v11, glam_s_v12, glam_s_v13, v14, glam_s_v15, glam_s_v16, v17, v18, glam_s_v19, v20, v21, v22)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v16, glam_s_v16)
    glam_scalar_store!(v19, glam_s_v19)
    return map(x -> x === glam_s_v19 ? v19 : x === glam_s_v16 ? v16 : x === glam_s_v15 ? v15 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v6 ? v6 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 37
# arguments: ##active_result#25764_stored#25798 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active_result#25764 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#25769_stored#25772 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25776_stored#25777 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#25759_alt#25801 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#25759_in_dense#25803 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#25764_alt#25784 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_T#25769 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#25771 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#25759 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#25760 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#25758 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active_result#25764_use_dense#25794 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#25764_to_sparse#25799 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#25769_stored#25772, ##G_T#25776_stored#25777, ##active#25759_alt#25801, ##active#25759_in_dense#25803, ##active_result#25764_alt#25784, ##active_result#25764_to_sparse#25799, ##active_result#25764_use_dense#25794, #G_T#25769, #G_stored#25771, #active#25759, #active_result#25764, #new_rank_last#25760, #weight_prev#25758, G, degree, iter, max_iter, rank, teleport, tolerance, weight
# reuses kernel_25d0d970a80a49b99dd3cb70b897b7b6

# block kernel 38
# arguments: #active_result#25764 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#25769_stored#25772 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25776_stored#25777 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#25759_alt#25801 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#25759_in_dense#25803 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#25764_use_dense#25794 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#25769 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#25771 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#25759 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#25760 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#25758 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active_result#25764_alt#25784 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#25769_stored#25772, ##G_T#25776_stored#25777, ##active#25759_alt#25801, ##active#25759_in_dense#25803, ##active_result#25764_alt#25784, ##active_result#25764_use_dense#25794, #G_T#25769, #G_stored#25771, #active#25759, #active_result#25764, #new_rank_last#25760, #weight_prev#25758, G, degree, iter, max_iter, rank, teleport, tolerance, weight
# reuses kernel_0eaba8b2f6914b4eb8ac077f9dc8c3eb

# block kernel 39
# arguments: ##active#25759_alt#25801 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_T#25769 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_T#25769_stored#25772 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25776_stored#25777 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#25759_in_dense#25803 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#25764_use_dense#25794 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#25771 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#25759 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#25764 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#25760 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#25758 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active_result#25764_alt#25784 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #short_circuit#27776 :: ShortCircuitScalarFType(_fill_value=StaticFill(False), _element_type=finch.bool)
# produces: ##G_T#25769_stored#25772, ##G_T#25776_stored#25777, ##active#25759_alt#25801, ##active#25759_in_dense#25803, ##active_result#25764_alt#25784, ##active_result#25764_use_dense#25794, #G_T#25769, #G_stored#25771, #active#25759, #active_result#25764, #new_rank_last#25760, #weight_prev#25758, G, degree, iter, max_iter, rank, teleport, tolerance, weight
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{false, Bool}(false)
        v5 = Finch.Scalar{false, Bool}(false)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = Finch.Scalar{0, Int64}(0)
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v16 = Finch.Scalar{0.0, Float64}(0.0)
        v17 = Finch.Scalar{0.0, Float64}(0.0)
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v19 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v20 = Finch.ShortCircuitScalar{false, Bool}()
        v21 = 1
        v22 = 1
    Finch.@finch_kernel function kernel_e6d800e671684a6398f4a5f9ca9d43aa_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        v19 .= false
        for v34 = 1:v22
            v20 .= false
            for v35 = 1:v21
                v20[] |= Finch.and(v0[Finch.follow(v35)],v1[v35,v34])
            end
            if !isequal(v20[],false)
                v19[v34] |= v20[]
            end
        end
        return v2,v3,v0,v4,v19,v5,v1,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18
    end
end)

function kernel_e6d800e671684a6398f4a5f9ca9d43aa(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22)
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0, Int64}(glam_scalar_value(v14))
    glam_s_v16 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v16))
    glam_s_v17 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v17))
    glam_results = kernel_e6d800e671684a6398f4a5f9ca9d43aa_scalars(v0, v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, v8, v9, v10, v11, v12, glam_s_v13, glam_s_v14, v15, glam_s_v16, glam_s_v17, v18, v19, v20, v21, v22)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v16, glam_s_v16)
    glam_scalar_store!(v17, glam_s_v17)
    return map(x -> x === glam_s_v17 ? v17 : x === glam_s_v16 ? v16 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 40
# arguments: ##active_result#25764_use_dense#25794 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#25769_stored#25772 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25776_stored#25777 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#25759_alt#25801 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#25759_in_dense#25803 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#25764_alt#25784 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_T#25769 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#25771 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#25759 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#25764 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#25760 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#25758 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active_result#25764_in_dense#25786 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#25769_stored#25772, ##G_T#25776_stored#25777, ##active#25759_alt#25801, ##active#25759_in_dense#25803, ##active_result#25764_alt#25784, ##active_result#25764_in_dense#25786, #G_T#25769, #G_stored#25771, #active#25759, #active_result#25764, #new_rank_last#25760, #weight_prev#25758, G, degree, iter, max_iter, rank, teleport, tolerance, weight
# reuses kernel_8f357efaaedf40729e1df3909c8e5cf4

# block kernel 41
# arguments: #active_result#25764 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#25769 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_T#25776_stored#25777 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #weight_stored#25779 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#25771 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25769_stored#25772 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#25759_alt#25801 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#25759_in_dense#25803 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#25764_alt#25784 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#25764_in_dense#25786 :: FiberTensorFType(ElementLevelFType(fv=False)), #active#25759 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#25760 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#25758 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #push_pull_cost#25781 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#25782 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#25783 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#25769_stored#25772, ##G_T#25776_stored#25777, ##active#25759_alt#25801, ##active#25759_in_dense#25803, ##active_result#25764_alt#25784, ##active_result#25764_in_dense#25786, #G_T#25769, #G_stored#25771, #active#25759, #active_result#25764, #new_rank_last#25760, #push_pull_condition#25783, #weight_prev#25758, G, degree, iter, max_iter, rank, teleport, tolerance, weight
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Scalar{false, Bool}(false)
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Scalar{false, Bool}(false)
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v15 = Finch.Scalar{0, Int64}(0)
        v16 = Finch.Scalar{0, Int64}(0)
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v18 = Finch.Scalar{0.0, Float64}(0.0)
        v19 = Finch.Scalar{0.0, Float64}(0.0)
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v21 = Finch.Scalar{0.0, Float64}(0.0)
        v22 = Finch.Scalar{0.0, Float64}(0.0)
        v23 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_06e41487a1d740b5855d57b4053e087e_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
        v21[] := (max(min(finch_size(v0,0),finch_size(v1,0)),1) * max(min(min(v2[],v3[]),(finch_size(v1,1) / max(max(v2[],v3[]),1))),1))
        v22[] := (max(min(finch_size(v4,0),v3[]),1) * max(min(finch_size(v0,0),v5[]),1))
        v23[] := (v21[] <= v22[])
        return v6,v2,v7,v8,v9,v10,v1,v5,v11,v0,v12,v23,v13,v4,v14,v15,v16,v17,v18,v19,v20
    end
end)

function kernel_06e41487a1d740b5855d57b4053e087e(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23)
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v8 = Finch.Scalar{false, Bool}(glam_scalar_value(v8))
    glam_s_v10 = Finch.Scalar{false, Bool}(glam_scalar_value(v10))
    glam_s_v15 = Finch.Scalar{0, Int64}(glam_scalar_value(v15))
    glam_s_v16 = Finch.Scalar{0, Int64}(glam_scalar_value(v16))
    glam_s_v18 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v18))
    glam_s_v19 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v19))
    glam_s_v21 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v21))
    glam_s_v22 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v22))
    glam_s_v23 = Finch.Scalar{false, Bool}(glam_scalar_value(v23))
    glam_results = kernel_06e41487a1d740b5855d57b4053e087e_scalars(v0, v1, glam_s_v2, glam_s_v3, v4, glam_s_v5, glam_s_v6, v7, glam_s_v8, v9, glam_s_v10, v11, v12, v13, v14, glam_s_v15, glam_s_v16, v17, glam_s_v18, glam_s_v19, v20, glam_s_v21, glam_s_v22, glam_s_v23)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v16, glam_s_v16)
    glam_scalar_store!(v18, glam_s_v18)
    glam_scalar_store!(v19, glam_s_v19)
    glam_scalar_store!(v21, glam_s_v21)
    glam_scalar_store!(v22, glam_s_v22)
    glam_scalar_store!(v23, glam_s_v23)
    return map(x -> x === glam_s_v23 ? v23 : x === glam_s_v22 ? v22 : x === glam_s_v21 ? v21 : x === glam_s_v19 ? v19 : x === glam_s_v18 ? v18 : x === glam_s_v16 ? v16 : x === glam_s_v15 ? v15 : x === glam_s_v10 ? v10 : x === glam_s_v8 ? v8 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 42
# arguments: #active_result#25764 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#25769 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##G_T#25769_stored#25772 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25776_stored#25777 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#25759_alt#25801 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#25759_in_dense#25803 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#25764_alt#25784 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#25764_in_dense#25786 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#25771 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#25759 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#25760 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#25758 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), #new_rank_new#25761 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #short_circuit#28125 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64)
# produces: ##G_T#25769_stored#25772, ##G_T#25776_stored#25777, ##active#25759_alt#25801, ##active#25759_in_dense#25803, ##active_result#25764_alt#25784, ##active_result#25764_in_dense#25786, #G_T#25769, #G_stored#25771, #active#25759, #active_result#25764, #new_rank_last#25760, #new_rank_new#25761, #weight_prev#25758, G, degree, iter, max_iter, rank, teleport, tolerance
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Scalar{false, Bool}(false)
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Scalar{false, Bool}(false)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v15 = Finch.Scalar{0, Int64}(0)
        v16 = Finch.Scalar{0, Int64}(0)
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v18 = Finch.Scalar{0.0, Float64}(0.0)
        v19 = Finch.Scalar{0.0, Float64}(0.0)
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v21 = Finch.ShortCircuitScalar{0.0, Float64}()
        v22 = 1
        v24 = 1
    Finch.@finch_kernel function kernel_8e0619d6dc7b4aeab2a28adf9034601e_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v24)
        v20 .= 0.0
        for v36 = 1:v22
            let v37 = v0[v36]
                if !isequal(v37,false)
                    v21 .= 0.0
                    for v38 = 1:v24
                        v21[] += (ifelse(v37,1,0) * v1[v38,v36] * v2[v38])
                    end
                    v20[v36] += v21[]
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v1,v9,v10,v0,v11,v20,v12,v13,v14,v15,v16,v17,v18,v19
    end
end)

function kernel_8e0619d6dc7b4aeab2a28adf9034601e(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v24)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v8 = Finch.Scalar{false, Bool}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v15 = Finch.Scalar{0, Int64}(glam_scalar_value(v15))
    glam_s_v16 = Finch.Scalar{0, Int64}(glam_scalar_value(v16))
    glam_s_v18 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v18))
    glam_s_v19 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v19))
    glam_results = kernel_8e0619d6dc7b4aeab2a28adf9034601e_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, v5, glam_s_v6, v7, glam_s_v8, glam_s_v9, v10, v11, v12, v13, v14, glam_s_v15, glam_s_v16, v17, glam_s_v18, glam_s_v19, v20, v21, v22, v24)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v16, glam_s_v16)
    glam_scalar_store!(v18, glam_s_v18)
    glam_scalar_store!(v19, glam_s_v19)
    return map(x -> x === glam_s_v19 ? v19 : x === glam_s_v18 ? v18 : x === glam_s_v16 ? v16 : x === glam_s_v15 ? v15 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v6 ? v6 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 43
# arguments: #active_result#25764 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##G_T#25769_stored#25772 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25776_stored#25777 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#25759_alt#25801 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#25759_in_dense#25803 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#25764_alt#25784 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#25764_in_dense#25786 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#25769 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#25771 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#25759 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#25760 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#25758 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), #new_rank_new#25761 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0)))
# produces: ##G_T#25769_stored#25772, ##G_T#25776_stored#25777, ##active#25759_alt#25801, ##active#25759_in_dense#25803, ##active_result#25764_alt#25784, ##active_result#25764_in_dense#25786, #G_T#25769, #G_stored#25771, #active#25759, #active_result#25764, #new_rank_last#25760, #new_rank_new#25761, #weight_prev#25758, G, degree, iter, max_iter, rank, teleport, tolerance
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Scalar{false, Bool}(false)
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Scalar{false, Bool}(false)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v15 = Finch.Scalar{0, Int64}(0)
        v16 = Finch.Scalar{0, Int64}(0)
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v18 = Finch.Scalar{0.0, Float64}(0.0)
        v19 = Finch.Scalar{0.0, Float64}(0.0)
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v21 = 1
        v22 = 1
    Finch.@finch_kernel function kernel_bd82f7336c2d4f0faae5034090ad0c27_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        v20 .= 0.0
        for v35 = 1:v22
            let v36 = v2[v35]
                if !isequal(v36,0.0)
                    for v37 = 1:v21
                        v20[v37] += (ifelse(v0[v37],1,0) * v1[v37,v35] * v36)
                    end
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v0,v12,v20,v13,v1,v14,v15,v16,v17,v18,v19
    end
end)

function kernel_bd82f7336c2d4f0faae5034090ad0c27(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v8 = Finch.Scalar{false, Bool}(glam_scalar_value(v8))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v15 = Finch.Scalar{0, Int64}(glam_scalar_value(v15))
    glam_s_v16 = Finch.Scalar{0, Int64}(glam_scalar_value(v16))
    glam_s_v18 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v18))
    glam_s_v19 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v19))
    glam_results = kernel_bd82f7336c2d4f0faae5034090ad0c27_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, v5, glam_s_v6, v7, glam_s_v8, v9, glam_s_v10, v11, v12, v13, v14, glam_s_v15, glam_s_v16, v17, glam_s_v18, glam_s_v19, v20, v21, v22)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v16, glam_s_v16)
    glam_scalar_store!(v18, glam_s_v18)
    glam_scalar_store!(v19, glam_s_v19)
    return map(x -> x === glam_s_v19 ? v19 : x === glam_s_v18 ? v18 : x === glam_s_v16 ? v16 : x === glam_s_v15 ? v15 : x === glam_s_v10 ? v10 : x === glam_s_v8 ? v8 : x === glam_s_v6 ? v6 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 44
# arguments: #active_result#25764 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_new#25761 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #new_rank_last#25760 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##G_T#25769_stored#25772 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25776_stored#25777 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#25759_alt#25801 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#25759_in_dense#25803 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#25764_alt#25784 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#25764_in_dense#25786 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#25769 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#25771 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#25759 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #weight_prev#25758 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), #new_rank_merged#25762 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0)))
# produces: ##G_T#25769_stored#25772, ##G_T#25776_stored#25777, ##active#25759_alt#25801, ##active#25759_in_dense#25803, ##active_result#25764_alt#25784, ##active_result#25764_in_dense#25786, #G_T#25769, #G_stored#25771, #active#25759, #active_result#25764, #new_rank_merged#25762, #weight_prev#25758, G, degree, iter, max_iter, rank, teleport, tolerance
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Scalar{false, Bool}(false)
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Scalar{false, Bool}(false)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v15 = Finch.Scalar{0, Int64}(0)
        v16 = Finch.Scalar{0, Int64}(0)
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v18 = Finch.Scalar{0.0, Float64}(0.0)
        v19 = Finch.Scalar{0.0, Float64}(0.0)
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v21 = 1
    Finch.@finch_kernel function kernel_016c17d38db24b3482ef9a3aac64cf92_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        for v35 = 1:v21
            v20[v35] := ifelse(v0[v35],v1[v35],v2[v35])
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v0,v20,v12,v13,v14,v15,v16,v17,v18,v19
    end
end)

function kernel_016c17d38db24b3482ef9a3aac64cf92(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v8 = Finch.Scalar{false, Bool}(glam_scalar_value(v8))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v15 = Finch.Scalar{0, Int64}(glam_scalar_value(v15))
    glam_s_v16 = Finch.Scalar{0, Int64}(glam_scalar_value(v16))
    glam_s_v18 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v18))
    glam_s_v19 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v19))
    glam_results = kernel_016c17d38db24b3482ef9a3aac64cf92_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, v5, glam_s_v6, v7, glam_s_v8, v9, glam_s_v10, v11, v12, v13, v14, glam_s_v15, glam_s_v16, v17, glam_s_v18, glam_s_v19, v20, v21)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v16, glam_s_v16)
    glam_scalar_store!(v18, glam_s_v18)
    glam_scalar_store!(v19, glam_s_v19)
    return map(x -> x === glam_s_v19 ? v19 : x === glam_s_v18 ? v18 : x === glam_s_v16 ? v16 : x === glam_s_v15 ? v15 : x === glam_s_v10 ? v10 : x === glam_s_v8 ? v8 : x === glam_s_v6 ? v6 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 45
# arguments: ###active_result#25764_alt#25784_stored#25810 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#25769 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_T#25776_stored#25777 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #weight_stored#25779 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#25771 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25769_stored#25772 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#25759_alt#25801 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#25759_in_dense#25803 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#25764_alt#25784 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#25764_in_dense#25786 :: FiberTensorFType(ElementLevelFType(fv=False)), #active#25759 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#25764 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#25760 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#25758 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #push_pull_cost#25781 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#25782 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#25783 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#25769_stored#25772, ##G_T#25776_stored#25777, ##active#25759_alt#25801, ##active#25759_in_dense#25803, ##active_result#25764_alt#25784, ##active_result#25764_in_dense#25786, #G_T#25769, #G_stored#25771, #active#25759, #active_result#25764, #new_rank_last#25760, #push_pull_condition#25783, #weight_prev#25758, G, degree, iter, max_iter, rank, teleport, tolerance, weight
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Scalar{false, Bool}(false)
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Scalar{false, Bool}(false)
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v16 = Finch.Scalar{0, Int64}(0)
        v17 = Finch.Scalar{0, Int64}(0)
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v19 = Finch.Scalar{0.0, Float64}(0.0)
        v20 = Finch.Scalar{0.0, Float64}(0.0)
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v22 = Finch.Scalar{0.0, Float64}(0.0)
        v23 = Finch.Scalar{0.0, Float64}(0.0)
        v24 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_4dfb005a691f4e07a2c61a3c4a10ec1b_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
        v22[] := (max(min(v0[],finch_size(v1,0)),1) * max(min(min(v2[],v3[]),(finch_size(v1,1) / max(max(v2[],v3[]),1))),1))
        v23[] := (max(min(finch_size(v4,0),v3[]),1) * max(min(v0[],v5[]),1))
        v24[] := (v22[] <= v23[])
        return v6,v2,v7,v8,v9,v10,v1,v5,v11,v12,v13,v24,v14,v4,v15,v16,v17,v18,v19,v20,v21
    end
end)

function kernel_4dfb005a691f4e07a2c61a3c4a10ec1b(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v8 = Finch.Scalar{false, Bool}(glam_scalar_value(v8))
    glam_s_v10 = Finch.Scalar{false, Bool}(glam_scalar_value(v10))
    glam_s_v16 = Finch.Scalar{0, Int64}(glam_scalar_value(v16))
    glam_s_v17 = Finch.Scalar{0, Int64}(glam_scalar_value(v17))
    glam_s_v19 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v19))
    glam_s_v20 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v20))
    glam_s_v22 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v22))
    glam_s_v23 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v23))
    glam_s_v24 = Finch.Scalar{false, Bool}(glam_scalar_value(v24))
    glam_results = kernel_4dfb005a691f4e07a2c61a3c4a10ec1b_scalars(glam_s_v0, v1, glam_s_v2, glam_s_v3, v4, glam_s_v5, glam_s_v6, v7, glam_s_v8, v9, glam_s_v10, v11, v12, v13, v14, v15, glam_s_v16, glam_s_v17, v18, glam_s_v19, glam_s_v20, v21, glam_s_v22, glam_s_v23, glam_s_v24)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v16, glam_s_v16)
    glam_scalar_store!(v17, glam_s_v17)
    glam_scalar_store!(v19, glam_s_v19)
    glam_scalar_store!(v20, glam_s_v20)
    glam_scalar_store!(v22, glam_s_v22)
    glam_scalar_store!(v23, glam_s_v23)
    glam_scalar_store!(v24, glam_s_v24)
    return map(x -> x === glam_s_v24 ? v24 : x === glam_s_v23 ? v23 : x === glam_s_v22 ? v22 : x === glam_s_v20 ? v20 : x === glam_s_v19 ? v19 : x === glam_s_v17 ? v17 : x === glam_s_v16 ? v16 : x === glam_s_v10 ? v10 : x === glam_s_v8 ? v8 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 46
# arguments: ##active_result#25764_alt#25784 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_T#25769 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##G_T#25769_stored#25772 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25776_stored#25777 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#25759_alt#25801 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#25759_in_dense#25803 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#25764_in_dense#25786 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#25771 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#25759 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#25764 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#25760 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#25758 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), #new_rank_new#25761 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #short_circuit#28364 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64)
# produces: ##G_T#25769_stored#25772, ##G_T#25776_stored#25777, ##active#25759_alt#25801, ##active#25759_in_dense#25803, ##active_result#25764_alt#25784, ##active_result#25764_in_dense#25786, #G_T#25769, #G_stored#25771, #active#25759, #active_result#25764, #new_rank_last#25760, #new_rank_new#25761, #weight_prev#25758, G, degree, iter, max_iter, rank, teleport, tolerance
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Scalar{false, Bool}(false)
        v7 = Finch.Scalar{false, Bool}(false)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v15 = Finch.Scalar{0, Int64}(0)
        v16 = Finch.Scalar{0, Int64}(0)
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v18 = Finch.Scalar{0.0, Float64}(0.0)
        v19 = Finch.Scalar{0.0, Float64}(0.0)
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v21 = Finch.ShortCircuitScalar{0.0, Float64}()
        v22 = 1
        v24 = 1
    Finch.@finch_kernel function kernel_e92e9e6f6e294b519d8cd2703d10b194_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v24)
        v20 .= 0.0
        for v36 = 1:v22
            let v37 = v0[v36]
                if !isequal(v37,false)
                    v21 .= 0.0
                    for v38 = 1:v24
                        v21[] += (ifelse(v37,1,0) * v1[v38,v36] * v2[v38])
                    end
                    v20[v36] += v21[]
                end
            end
        end
        return v3,v4,v5,v6,v0,v7,v1,v8,v9,v10,v11,v20,v12,v13,v14,v15,v16,v17,v18,v19
    end
end)

function kernel_e92e9e6f6e294b519d8cd2703d10b194(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v24)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{false, Bool}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v15 = Finch.Scalar{0, Int64}(glam_scalar_value(v15))
    glam_s_v16 = Finch.Scalar{0, Int64}(glam_scalar_value(v16))
    glam_s_v18 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v18))
    glam_s_v19 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v19))
    glam_results = kernel_e92e9e6f6e294b519d8cd2703d10b194_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, v5, glam_s_v6, glam_s_v7, glam_s_v8, v9, v10, v11, v12, v13, v14, glam_s_v15, glam_s_v16, v17, glam_s_v18, glam_s_v19, v20, v21, v22, v24)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v16, glam_s_v16)
    glam_scalar_store!(v18, glam_s_v18)
    glam_scalar_store!(v19, glam_s_v19)
    return map(x -> x === glam_s_v19 ? v19 : x === glam_s_v18 ? v18 : x === glam_s_v16 ? v16 : x === glam_s_v15 ? v15 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 47
# arguments: ##active_result#25764_alt#25784 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##G_T#25769_stored#25772 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25776_stored#25777 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#25759_alt#25801 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#25759_in_dense#25803 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#25764_in_dense#25786 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#25769 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#25771 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#25759 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#25764 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#25760 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#25758 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), #new_rank_new#25761 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0)))
# produces: ##G_T#25769_stored#25772, ##G_T#25776_stored#25777, ##active#25759_alt#25801, ##active#25759_in_dense#25803, ##active_result#25764_alt#25784, ##active_result#25764_in_dense#25786, #G_T#25769, #G_stored#25771, #active#25759, #active_result#25764, #new_rank_last#25760, #new_rank_new#25761, #weight_prev#25758, G, degree, iter, max_iter, rank, teleport, tolerance
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Scalar{false, Bool}(false)
        v7 = Finch.Scalar{false, Bool}(false)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v15 = Finch.Scalar{0, Int64}(0)
        v16 = Finch.Scalar{0, Int64}(0)
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v18 = Finch.Scalar{0.0, Float64}(0.0)
        v19 = Finch.Scalar{0.0, Float64}(0.0)
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v21 = 1
        v22 = 1
    Finch.@finch_kernel function kernel_1907394fd2e74ba0acd39d3d8e5e5c79_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        v20 .= 0.0
        for v35 = 1:v22
            let v36 = v2[v35]
                if !isequal(v36,0.0)
                    for v37 = 1:v21
                        v20[v37] += (ifelse(v0[Finch.follow(v37)],1,0) * v1[v37,v35] * v36)
                    end
                end
            end
        end
        return v3,v4,v5,v6,v0,v7,v8,v9,v10,v11,v12,v20,v13,v1,v14,v15,v16,v17,v18,v19
    end
end)

function kernel_1907394fd2e74ba0acd39d3d8e5e5c79(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{false, Bool}(glam_scalar_value(v7))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v15 = Finch.Scalar{0, Int64}(glam_scalar_value(v15))
    glam_s_v16 = Finch.Scalar{0, Int64}(glam_scalar_value(v16))
    glam_s_v18 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v18))
    glam_s_v19 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v19))
    glam_results = kernel_1907394fd2e74ba0acd39d3d8e5e5c79_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, v10, v11, v12, v13, v14, glam_s_v15, glam_s_v16, v17, glam_s_v18, glam_s_v19, v20, v21, v22)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v16, glam_s_v16)
    glam_scalar_store!(v18, glam_s_v18)
    glam_scalar_store!(v19, glam_s_v19)
    return map(x -> x === glam_s_v19 ? v19 : x === glam_s_v18 ? v18 : x === glam_s_v16 ? v16 : x === glam_s_v15 ? v15 : x === glam_s_v9 ? v9 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 48
# arguments: ##active_result#25764_alt#25784 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #new_rank_new#25761 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #new_rank_last#25760 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##G_T#25769_stored#25772 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25776_stored#25777 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#25759_alt#25801 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#25759_in_dense#25803 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#25764_in_dense#25786 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#25769 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#25771 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#25759 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#25764 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #weight_prev#25758 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), #new_rank_merged#25762 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0)))
# produces: ##G_T#25769_stored#25772, ##G_T#25776_stored#25777, ##active#25759_alt#25801, ##active#25759_in_dense#25803, ##active_result#25764_alt#25784, ##active_result#25764_in_dense#25786, #G_T#25769, #G_stored#25771, #active#25759, #active_result#25764, #new_rank_merged#25762, #weight_prev#25758, G, degree, iter, max_iter, rank, teleport, tolerance
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Scalar{false, Bool}(false)
        v7 = Finch.Scalar{false, Bool}(false)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v15 = Finch.Scalar{0, Int64}(0)
        v16 = Finch.Scalar{0, Int64}(0)
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v18 = Finch.Scalar{0.0, Float64}(0.0)
        v19 = Finch.Scalar{0.0, Float64}(0.0)
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v21 = 1
    Finch.@finch_kernel function kernel_e8e6b96f4bc34cbfba5a71ead0a683c0_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        v20 .= 0.0
        for v35 = 1:v21
            v20[v35] <<Finch.initwrite(0.0)>>= ifelse(v0[v35],v1[v35],v2[v35])
        end
        return v3,v4,v5,v6,v0,v7,v8,v9,v10,v11,v20,v12,v13,v14,v15,v16,v17,v18,v19
    end
end)

function kernel_e8e6b96f4bc34cbfba5a71ead0a683c0(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{false, Bool}(glam_scalar_value(v7))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v15 = Finch.Scalar{0, Int64}(glam_scalar_value(v15))
    glam_s_v16 = Finch.Scalar{0, Int64}(glam_scalar_value(v16))
    glam_s_v18 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v18))
    glam_s_v19 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v19))
    glam_results = kernel_e8e6b96f4bc34cbfba5a71ead0a683c0_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, v10, v11, v12, v13, v14, glam_s_v15, glam_s_v16, v17, glam_s_v18, glam_s_v19, v20, v21)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v16, glam_s_v16)
    glam_scalar_store!(v18, glam_s_v18)
    glam_scalar_store!(v19, glam_s_v19)
    return map(x -> x === glam_s_v19 ? v19 : x === glam_s_v18 ? v18 : x === glam_s_v16 ? v16 : x === glam_s_v15 ? v15 : x === glam_s_v9 ? v9 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 49
# arguments: #new_rank_merged#25762 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25769_stored#25772 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#25776_stored#25777 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#25759_alt#25801 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#25759_in_dense#25803 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#25764_alt#25784 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#25764_in_dense#25786 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#25769 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#25771 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#25759 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#25764 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #weight_prev#25758 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #new_rank_last#25760 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #new_rank#25750 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), rank_diff :: FiberTensorFType(ElementLevelFType(fv=0.0)), #condition#25757 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#25769_stored#25772, ##G_T#25776_stored#25777, ##active#25759_alt#25801, ##active#25759_in_dense#25803, ##active_result#25764_alt#25784, ##active_result#25764_in_dense#25786, #G_T#25769, #G_stored#25771, #active#25759, #active_result#25764, #condition#25757, #new_rank#25750, #new_rank_last#25760, #weight_prev#25758, G, degree, iter, max_iter, rank, teleport, tolerance
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v3 = Finch.Scalar{0, Int64}(0)
        v4 = Finch.Scalar{0, Int64}(0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Scalar{false, Bool}(false)
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Scalar{false, Bool}(false)
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v21 = Finch.Scalar{0.0, Float64}(0.0)
        v22 = Finch.Scalar{false, Bool}(false)
        v23 = 1
    Finch.@finch_kernel function kernel_32c8c050e39d4d9f94cb287fe027c28c_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
        v19 .= 0.0
        for v37 = 1:v23
            let v38 = v0[v37]
                v19[v37] <<Finch.initwrite(0.0)>>= v38
                v20[v37] := (v38 + v1[])
            end
        end
        v21 .= 0.0
        for v39 = 1:v23
            v21[] += abs((v2[v39] - v20[v39]))
        end
        v2 .= 0.0
        for v40 = 1:v23
            v2[v40] <<Finch.initwrite(0.0)>>= v20[v40]
        end
        v3[] += 1
        v22[] := Finch.and((v3[] < v4[]),(v21[] > v5[]))
        return v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v22,v20,v19,v16,v17,v18,v3,v4,v2,v1,v5
    end
end)

function kernel_32c8c050e39d4d9f94cb287fe027c28c(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23)
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v3 = Finch.Scalar{0, Int64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0, Int64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v9 = Finch.Scalar{false, Bool}(glam_scalar_value(v9))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v21 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v21))
    glam_s_v22 = Finch.Scalar{false, Bool}(glam_scalar_value(v22))
    glam_results = kernel_32c8c050e39d4d9f94cb287fe027c28c_scalars(v0, glam_s_v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, v10, glam_s_v11, v12, glam_s_v13, v14, v15, v16, v17, v18, v19, v20, glam_s_v21, glam_s_v22, v23)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v21, glam_s_v21)
    glam_scalar_store!(v22, glam_s_v22)
    return map(x -> x === glam_s_v22 ? v22 : x === glam_s_v21 ? v21 : x === glam_s_v13 ? v13 : x === glam_s_v11 ? v11 : x === glam_s_v9 ? v9 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 50
# arguments: ##active_result#25764_in_dense#25786 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#25759_in_dense#25803 :: FiberTensorFType(ElementLevelFType(fv=False)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active_result#25764_in_alt#25800 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#25759_in_dense#25803, ##active_result#25764_in_alt#25800, rank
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

# block kernel 51
# arguments: ##active#25759_in_dense#25803 :: FiberTensorFType(ElementLevelFType(fv=False)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active#25759_in_alt#25809 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#25759_in_alt#25809, rank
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
    local _init_arg_25751, rank, degree, _degree_25748, teleport, _rank_25749, rank_diff, iter, _condition_25757, weight, _weight_prev_25758, _init_arg_25766, _weight_nnz_count_25778, _active_25759, __active_25759_nnz_count_25804, new_rank, _new_rank_25750, _init_arg_25765, _new_rank_last_25760, _active_result_25764, __active_result_25764_nnz_count_25787, _G_T_25769, _G_stored_25771, __G_T_25769_stored_25772, __G_T_25776_stored_25777, _init_arg_25785, __active_result_25764_alt_25784, __active_result_25764_in_dense_25786, _init_arg_25802, __active_25759_alt_25801, __active_25759_in_dense_25803, __active_25759_est_25806, __active_25759_use_dense_25805, __active_25759_stored_25807, __active_25759_to_sparse_25808, __active_25759_stored_25770, _push_pull_cost_25773, _push_pull_cost_25774, _push_pull_condition_25775, __active_25759_stored_25789, _G_stored_25790, __active_result_25764_est_25791, __active_result_25764_use_dense_25788, __active_result_25764_stored_25792, __active_result_25764_to_sparse_25793, __active_25759_stored_25795, __G_T_25769_stored_25796, __active_result_25764_est_25797, __active_result_25764_use_dense_25794, _short_circuit_26982, __active_result_25764_stored_25798, __active_result_25764_to_sparse_25799, _short_circuit_27040, _short_circuit_27718, _short_circuit_27776, _weight_stored_25779, _push_pull_cost_25781, _push_pull_cost_25782, _push_pull_condition_25783, _new_rank_new_25761, _short_circuit_28125, _new_rank_merged_25762, ___active_result_25764_alt_25784_stored_25810, _short_circuit_28364, __active_result_25764_in_alt_25800, __active_25759_in_alt_25809
    glam_args = (G, damping, tolerance, max_iter, )
    _init_arg_25751 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_25751, G, damping, max_iter, tolerance, ) = kernel_2f36f17c470b4680a4fee539b7bee0de(G, damping, max_iter, tolerance, _init_arg_25751)
    rank = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(_init_arg_25751[]))), Int(_init_arg_25751[])))
    _init_arg_25751 = glam_release!(_init_arg_25751, glam_args)
    degree = glam_outdegree(G)
    _degree_25748 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(degree, 0), ))
    teleport = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    _rank_25749 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(rank, 0), ))
    rank_diff = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    iter = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _condition_25757 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
    (_condition_25757, _degree_25748, _rank_25749, G, degree, iter, max_iter, rank, teleport, tolerance, ) = kernel_74f94cce8cdd435597bdfcf01833483e(degree, damping, G, rank, max_iter, tolerance, _degree_25748, teleport, _rank_25749, rank_diff, iter, _condition_25757, finch_size(degree, 0), finch_size(rank, 0))
    rank_diff = glam_release!(rank_diff, glam_args)
    while _condition_25757[]
        _condition_25757 = glam_release!(_condition_25757, glam_args)
        weight = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_rank_25749, 0), ))
        _weight_prev_25758 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_rank_25749, 0), ))
        _init_arg_25766 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        _weight_nnz_count_25778 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        (_init_arg_25766, _rank_25749, _weight_prev_25758, G, degree, iter, max_iter, teleport, tolerance, weight, _weight_nnz_count_25778, ) = kernel_1ba9eef65dbb449e85447db844d7f30b(_rank_25749, _degree_25748, G, degree, iter, max_iter, teleport, tolerance, weight, _weight_prev_25758, _init_arg_25766, _weight_nnz_count_25778, finch_size(_rank_25749, 0))
        _degree_25748 = glam_release!(_degree_25748, glam_args)
        _weight_nnz_count_25778 = glam_release!(_weight_nnz_count_25778, glam_args)
        rank = glam_release!(rank, glam_args)
        _active_25759 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_25766[]))), Int(_init_arg_25766[])))
        _init_arg_25766 = glam_release!(_init_arg_25766, glam_args)
        __active_25759_nnz_count_25804 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
        new_rank = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(G, 1), ))
        _new_rank_25750 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(G, 1), ))
        rank_diff = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        rank = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(G, 1), ))
        _condition_25757 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        _init_arg_25765 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        (_active_25759, _condition_25757, _init_arg_25765, _new_rank_25750, _new_rank_last_25760, _weight_prev_25758, G, degree, iter, max_iter, rank, teleport, tolerance, ) = kernel_65fb0fcf06a9431893a9e88666337c7d(G, weight, teleport, _rank_25749, iter, max_iter, tolerance, _active_25759, _weight_prev_25758, degree, new_rank, _new_rank_25750, rank_diff, rank, _condition_25757, _init_arg_25765, finch_size(G, 0), finch_size(G, 1))
        _rank_25749 = glam_release!(_rank_25749, glam_args)
        rank_diff = glam_release!(rank_diff, glam_args)
        weight = glam_release!(weight, glam_args)
        _active_result_25764 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_25765[]))), Int(_init_arg_25765[])))
        _init_arg_25765 = glam_release!(_init_arg_25765, glam_args)
        __active_result_25764_nnz_count_25787 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
        __active_result_25764_nnz_count_25787 = glam_release!(__active_result_25764_nnz_count_25787, glam_args)
        _G_T_25769 = glam_transpose(G, (1, 0,))
        _G_stored_25771 = glam_dimension_size(G, 1)
        __G_T_25769_stored_25772 = glam_dimension_size(_G_T_25769, 1)
        __G_T_25776_stored_25777 = glam_dimension_size(_G_T_25769, 1)
        _init_arg_25785 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        (__G_T_25769_stored_25772, __G_T_25776_stored_25777, _G_T_25769, _G_stored_25771, _active_25759, _active_result_25764, _condition_25757, _init_arg_25785, _new_rank_25750, _new_rank_last_25760, _weight_prev_25758, G, degree, iter, max_iter, rank, teleport, tolerance, ) = kernel_4158efc695e945d3903a7f6d013da3a5(_active_result_25764, __G_T_25769_stored_25772, __G_T_25776_stored_25777, _G_T_25769, _G_stored_25771, _active_25759, _condition_25757, _new_rank_25750, _new_rank_last_25760, _weight_prev_25758, G, degree, iter, max_iter, rank, teleport, tolerance, _init_arg_25785)
        __active_result_25764_alt_25784 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_25785[]))), Int(_init_arg_25785[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_25785[])), Finch.PlusOneVector(Int64[])))
        _init_arg_25785 = glam_release!(_init_arg_25785, glam_args)
        __active_result_25764_in_dense_25786 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        _init_arg_25802 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        (__G_T_25769_stored_25772, __G_T_25776_stored_25777, __active_result_25764_alt_25784, __active_result_25764_in_dense_25786, _G_T_25769, _G_stored_25771, _active_25759, _active_result_25764, _condition_25757, _init_arg_25802, _new_rank_25750, _new_rank_last_25760, _weight_prev_25758, G, degree, iter, max_iter, rank, teleport, tolerance, ) = kernel_be8ac10d9a6b4fea92f6ebc94f770c71(_active_25759, __G_T_25769_stored_25772, __G_T_25776_stored_25777, __active_result_25764_alt_25784, _G_T_25769, _G_stored_25771, _active_result_25764, _condition_25757, _new_rank_25750, _new_rank_last_25760, _weight_prev_25758, G, degree, iter, max_iter, rank, teleport, tolerance, __active_result_25764_in_dense_25786, _init_arg_25802)
        __active_25759_alt_25801 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_25802[]))), Int(_init_arg_25802[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_25802[])), Finch.PlusOneVector(Int64[])))
        _init_arg_25802 = glam_release!(_init_arg_25802, glam_args)
        __active_25759_in_dense_25803 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        (__G_T_25769_stored_25772, __G_T_25776_stored_25777, __active_25759_alt_25801, __active_25759_in_dense_25803, __active_result_25764_alt_25784, __active_result_25764_in_dense_25786, _G_T_25769, _G_stored_25771, _active_25759, _active_result_25764, _condition_25757, _new_rank_25750, _new_rank_last_25760, _weight_prev_25758, G, degree, iter, max_iter, rank, teleport, tolerance, ) = kernel_f52322ea4f65437f9c96c9f1af1abaff(__G_T_25769_stored_25772, __G_T_25776_stored_25777, __active_25759_alt_25801, __active_result_25764_alt_25784, __active_result_25764_in_dense_25786, _G_T_25769, _G_stored_25771, _active_25759, _active_result_25764, _condition_25757, _new_rank_25750, _new_rank_last_25760, _weight_prev_25758, G, degree, iter, max_iter, rank, teleport, tolerance, __active_25759_in_dense_25803)
        while _condition_25757[]
            _condition_25757 = glam_release!(_condition_25757, glam_args)
            weight = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_new_rank_25750, 0), ))
            __active_25759_est_25806 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            __active_25759_use_dense_25805 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _weight_nnz_count_25778 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            (__G_T_25769_stored_25772, __G_T_25776_stored_25777, __active_25759_alt_25801, __active_25759_use_dense_25805, __active_result_25764_alt_25784, _G_T_25769, _G_stored_25771, _active_25759, _active_result_25764, _new_rank_last_25760, _weight_prev_25758, G, degree, iter, max_iter, rank, teleport, tolerance, weight, _weight_nnz_count_25778, ) = kernel_4fc4cf1eba904237aefcbdb763621dca(_new_rank_25750, degree, __active_25759_alt_25801, _active_25759, __G_T_25769_stored_25772, __G_T_25776_stored_25777, __active_result_25764_alt_25784, _G_T_25769, _G_stored_25771, _active_result_25764, _new_rank_last_25760, _weight_prev_25758, G, iter, max_iter, rank, teleport, tolerance, weight, __active_25759_est_25806, __active_25759_use_dense_25805, _weight_nnz_count_25778, finch_size(_new_rank_25750, 0))
            __active_25759_est_25806 = glam_release!(__active_25759_est_25806, glam_args)
            __active_25759_in_dense_25803 = glam_release!(__active_25759_in_dense_25803, glam_args)
            __active_result_25764_in_dense_25786 = glam_release!(__active_result_25764_in_dense_25786, glam_args)
            _new_rank_25750 = glam_release!(_new_rank_25750, glam_args)
            if __active_25759_use_dense_25805[]
                __active_25759_nnz_count_25804 = glam_release!(__active_25759_nnz_count_25804, glam_args)
                _active_25759 = glam_release!(_active_25759, glam_args)
                _active_25759 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_weight_prev_25758, 0), ))
                __active_25759_nnz_count_25804 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                (__G_T_25769_stored_25772, __G_T_25776_stored_25777, __active_25759_alt_25801, __active_result_25764_alt_25784, _G_T_25769, _G_stored_25771, _active_25759, _active_result_25764, _new_rank_last_25760, _weight_prev_25758, G, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_25759_nnz_count_25804, ) = kernel_b1bd5153bac7412eb802884e74097886(_weight_prev_25758, weight, __G_T_25769_stored_25772, __G_T_25776_stored_25777, __active_25759_alt_25801, __active_result_25764_alt_25784, _G_T_25769, _G_stored_25771, _active_result_25764, _new_rank_last_25760, G, degree, iter, max_iter, rank, teleport, tolerance, _active_25759, __active_25759_nnz_count_25804, finch_size(_weight_prev_25758, 0))
                __active_25759_use_dense_25805 = glam_release!(__active_25759_use_dense_25805, glam_args)
                __active_25759_stored_25807 = glam_nnz(_active_25759, __active_25759_nnz_count_25804, 0)
                __active_25759_use_dense_25805 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                __active_25759_to_sparse_25808 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                (__G_T_25769_stored_25772, __G_T_25776_stored_25777, __active_25759_alt_25801, __active_25759_to_sparse_25808, __active_25759_use_dense_25805, __active_result_25764_alt_25784, _G_T_25769, _G_stored_25771, _active_25759, _active_result_25764, _new_rank_last_25760, _weight_prev_25758, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_d56ed7c8ea10419ab14e3755f3758519(__active_25759_stored_25807, _active_25759, __G_T_25769_stored_25772, __G_T_25776_stored_25777, __active_25759_alt_25801, __active_result_25764_alt_25784, _G_T_25769, _G_stored_25771, _active_result_25764, _new_rank_last_25760, _weight_prev_25758, G, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_25759_use_dense_25805, __active_25759_to_sparse_25808)
                __active_25759_stored_25807 = glam_release!(__active_25759_stored_25807, glam_args)
                if __active_25759_to_sparse_25808[]
                    __active_25759_to_sparse_25808 = glam_release!(__active_25759_to_sparse_25808, glam_args)
                    __active_25759_alt_25801 = glam_release!(__active_25759_alt_25801, glam_args)
                    __active_25759_alt_25801 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_active_25759, 0), ))
                    (__G_T_25769_stored_25772, __G_T_25776_stored_25777, __active_25759_alt_25801, __active_25759_use_dense_25805, __active_result_25764_alt_25784, _G_T_25769, _G_stored_25771, _active_25759, _active_result_25764, _new_rank_last_25760, _weight_prev_25758, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_78a410e61a9f43a4b19137de2b997abf(_active_25759, __G_T_25769_stored_25772, __G_T_25776_stored_25777, __active_25759_use_dense_25805, __active_result_25764_alt_25784, _G_T_25769, _G_stored_25771, _active_result_25764, _new_rank_last_25760, _weight_prev_25758, G, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_25759_alt_25801, finch_size(_active_25759, 0))
                else
                    __active_25759_to_sparse_25808 = glam_release!(__active_25759_to_sparse_25808, glam_args)
                end
            else
                __active_25759_alt_25801 = glam_release!(__active_25759_alt_25801, glam_args)
                __active_25759_alt_25801 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_weight_prev_25758, 0), ))
                (__G_T_25769_stored_25772, __G_T_25776_stored_25777, __active_25759_alt_25801, __active_25759_use_dense_25805, __active_result_25764_alt_25784, _G_T_25769, _G_stored_25771, _active_25759, _active_result_25764, _new_rank_last_25760, _weight_prev_25758, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_af732a1dc28c4e6ba162a1bb4284c2ee(_weight_prev_25758, weight, __G_T_25769_stored_25772, __G_T_25776_stored_25777, __active_25759_use_dense_25805, __active_result_25764_alt_25784, _G_T_25769, _G_stored_25771, _active_25759, _active_result_25764, _new_rank_last_25760, G, degree, iter, max_iter, rank, teleport, tolerance, __active_25759_alt_25801, finch_size(_weight_prev_25758, 0))
            end
            __active_25759_in_dense_25803 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            (__G_T_25769_stored_25772, __G_T_25776_stored_25777, __active_25759_alt_25801, __active_25759_in_dense_25803, __active_25759_use_dense_25805, __active_result_25764_alt_25784, _G_T_25769, _G_stored_25771, _active_25759, _active_result_25764, _new_rank_last_25760, _weight_prev_25758, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_bf6614a6177043e6b1d29393cdba66a6(__active_25759_use_dense_25805, __G_T_25769_stored_25772, __G_T_25776_stored_25777, __active_25759_alt_25801, __active_result_25764_alt_25784, _G_T_25769, _G_stored_25771, _active_25759, _active_result_25764, _new_rank_last_25760, _weight_prev_25758, G, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_25759_in_dense_25803)
            if __active_25759_use_dense_25805[]
                __active_25759_use_dense_25805 = glam_release!(__active_25759_use_dense_25805, glam_args)
                (__G_T_25769_stored_25772, __G_T_25776_stored_25777, __active_25759_alt_25801, __active_25759_in_dense_25803, __active_result_25764_alt_25784, _G_T_25769, _G_stored_25771, _active_25759, _active_result_25764, _new_rank_last_25760, _weight_prev_25758, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_5a1bb14a667146b28f2d05f5c0941295(_active_25759, weight, _weight_prev_25758, __G_T_25769_stored_25772, __G_T_25776_stored_25777, __active_25759_alt_25801, __active_25759_in_dense_25803, __active_result_25764_alt_25784, _G_T_25769, _G_stored_25771, _active_result_25764, _new_rank_last_25760, G, degree, iter, max_iter, rank, teleport, tolerance, finch_size(_active_25759, 0))
                __active_25759_stored_25770 = glam_nnz(_active_25759, __active_25759_nnz_count_25804, 0)
                _push_pull_cost_25773 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _push_pull_cost_25774 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _push_pull_condition_25775 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                (__G_T_25769_stored_25772, __G_T_25776_stored_25777, __active_25759_alt_25801, __active_25759_in_dense_25803, __active_result_25764_alt_25784, _G_T_25769, _G_stored_25771, _active_25759, _active_result_25764, _new_rank_last_25760, _push_pull_condition_25775, _weight_prev_25758, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_393fa2e1ff2c4ed2a3be5d82542fddfd(__active_25759_stored_25770, G, _G_stored_25771, _G_T_25769, __G_T_25769_stored_25772, _active_25759, __G_T_25776_stored_25777, __active_25759_alt_25801, __active_25759_in_dense_25803, __active_result_25764_alt_25784, _active_result_25764, _new_rank_last_25760, _weight_prev_25758, degree, iter, max_iter, rank, teleport, tolerance, weight, _push_pull_cost_25773, _push_pull_cost_25774, _push_pull_condition_25775)
                __active_25759_stored_25770 = glam_release!(__active_25759_stored_25770, glam_args)
                _push_pull_cost_25773 = glam_release!(_push_pull_cost_25773, glam_args)
                _push_pull_cost_25774 = glam_release!(_push_pull_cost_25774, glam_args)
                if _push_pull_condition_25775[]
                    _push_pull_condition_25775 = glam_release!(_push_pull_condition_25775, glam_args)
                    __active_25759_stored_25789 = glam_nnz(_active_25759, __active_25759_nnz_count_25804, 0)
                    _G_stored_25790 = glam_dimension_size(G, 1)
                    __active_result_25764_est_25791 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __active_result_25764_use_dense_25788 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    (__G_T_25769_stored_25772, __G_T_25776_stored_25777, __active_25759_alt_25801, __active_25759_in_dense_25803, __active_result_25764_alt_25784, __active_result_25764_use_dense_25788, _G_T_25769, _G_stored_25771, _active_25759, _active_result_25764, _new_rank_last_25760, _weight_prev_25758, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_912840f6d5da4f51b5403f9c3ae96ee2(__active_25759_stored_25789, G, _G_stored_25790, _active_result_25764, __G_T_25769_stored_25772, __G_T_25776_stored_25777, __active_25759_alt_25801, __active_25759_in_dense_25803, __active_result_25764_alt_25784, _G_T_25769, _G_stored_25771, _active_25759, _new_rank_last_25760, _weight_prev_25758, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_result_25764_est_25791, __active_result_25764_use_dense_25788)
                    __active_25759_stored_25789 = glam_release!(__active_25759_stored_25789, glam_args)
                    __active_result_25764_est_25791 = glam_release!(__active_result_25764_est_25791, glam_args)
                    _G_stored_25790 = glam_release!(_G_stored_25790, glam_args)
                    if __active_result_25764_use_dense_25788[]
                        _active_result_25764 = glam_release!(_active_result_25764, glam_args)
                        _active_result_25764 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(G, 1), ))
                        __active_result_25764_nnz_count_25787 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        (__G_T_25769_stored_25772, __G_T_25776_stored_25777, __active_25759_alt_25801, __active_25759_in_dense_25803, __active_result_25764_alt_25784, _G_T_25769, _G_stored_25771, _active_25759, _active_result_25764, _new_rank_last_25760, _weight_prev_25758, G, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_result_25764_nnz_count_25787, ) = kernel_4a8dbeee407b4346a2f7aa758d97993f(_active_25759, G, __G_T_25769_stored_25772, __G_T_25776_stored_25777, __active_25759_alt_25801, __active_25759_in_dense_25803, __active_result_25764_alt_25784, _G_T_25769, _G_stored_25771, _new_rank_last_25760, _weight_prev_25758, degree, iter, max_iter, rank, teleport, tolerance, weight, _active_result_25764, __active_result_25764_nnz_count_25787, finch_size(_active_25759, 0), finch_size(G, 1))
                        __active_result_25764_use_dense_25788 = glam_release!(__active_result_25764_use_dense_25788, glam_args)
                        __active_result_25764_stored_25792 = glam_nnz(_active_result_25764, __active_result_25764_nnz_count_25787, 0)
                        __active_result_25764_nnz_count_25787 = glam_release!(__active_result_25764_nnz_count_25787, glam_args)
                        __active_result_25764_use_dense_25788 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        __active_result_25764_to_sparse_25793 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (__G_T_25769_stored_25772, __G_T_25776_stored_25777, __active_25759_alt_25801, __active_25759_in_dense_25803, __active_result_25764_alt_25784, __active_result_25764_to_sparse_25793, __active_result_25764_use_dense_25788, _G_T_25769, _G_stored_25771, _active_25759, _active_result_25764, _new_rank_last_25760, _weight_prev_25758, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_25d0d970a80a49b99dd3cb70b897b7b6(__active_result_25764_stored_25792, _active_result_25764, __G_T_25769_stored_25772, __G_T_25776_stored_25777, __active_25759_alt_25801, __active_25759_in_dense_25803, __active_result_25764_alt_25784, _G_T_25769, _G_stored_25771, _active_25759, _new_rank_last_25760, _weight_prev_25758, G, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_result_25764_use_dense_25788, __active_result_25764_to_sparse_25793)
                        __active_result_25764_stored_25792 = glam_release!(__active_result_25764_stored_25792, glam_args)
                        if __active_result_25764_to_sparse_25793[]
                            __active_result_25764_to_sparse_25793 = glam_release!(__active_result_25764_to_sparse_25793, glam_args)
                            __active_result_25764_alt_25784 = glam_release!(__active_result_25764_alt_25784, glam_args)
                            __active_result_25764_alt_25784 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_active_result_25764, 0), ))
                            (__G_T_25769_stored_25772, __G_T_25776_stored_25777, __active_25759_alt_25801, __active_25759_in_dense_25803, __active_result_25764_alt_25784, __active_result_25764_use_dense_25788, _G_T_25769, _G_stored_25771, _active_25759, _active_result_25764, _new_rank_last_25760, _weight_prev_25758, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_0eaba8b2f6914b4eb8ac077f9dc8c3eb(_active_result_25764, __G_T_25769_stored_25772, __G_T_25776_stored_25777, __active_25759_alt_25801, __active_25759_in_dense_25803, __active_result_25764_use_dense_25788, _G_T_25769, _G_stored_25771, _active_25759, _new_rank_last_25760, _weight_prev_25758, G, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_result_25764_alt_25784, finch_size(_active_result_25764, 0))
                        else
                            __active_result_25764_to_sparse_25793 = glam_release!(__active_result_25764_to_sparse_25793, glam_args)
                        end
                    else
                        __active_result_25764_alt_25784 = glam_release!(__active_result_25764_alt_25784, glam_args)
                        __active_result_25764_alt_25784 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(G, 1), ))
                        (__G_T_25769_stored_25772, __G_T_25776_stored_25777, __active_25759_alt_25801, __active_25759_in_dense_25803, __active_result_25764_alt_25784, __active_result_25764_use_dense_25788, _G_T_25769, _G_stored_25771, _active_25759, _active_result_25764, _new_rank_last_25760, _weight_prev_25758, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_5153c77e610f41dca1bf0a7c372d2b80(_active_25759, G, __G_T_25769_stored_25772, __G_T_25776_stored_25777, __active_25759_alt_25801, __active_25759_in_dense_25803, __active_result_25764_use_dense_25788, _G_T_25769, _G_stored_25771, _active_result_25764, _new_rank_last_25760, _weight_prev_25758, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_result_25764_alt_25784, finch_size(_active_25759, 0), finch_size(G, 1))
                    end
                    __active_result_25764_in_dense_25786 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    (__G_T_25769_stored_25772, __G_T_25776_stored_25777, __active_25759_alt_25801, __active_25759_in_dense_25803, __active_result_25764_alt_25784, __active_result_25764_in_dense_25786, _G_T_25769, _G_stored_25771, _active_25759, _active_result_25764, _new_rank_last_25760, _weight_prev_25758, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_8f357efaaedf40729e1df3909c8e5cf4(__active_result_25764_use_dense_25788, __G_T_25769_stored_25772, __G_T_25776_stored_25777, __active_25759_alt_25801, __active_25759_in_dense_25803, __active_result_25764_alt_25784, _G_T_25769, _G_stored_25771, _active_25759, _active_result_25764, _new_rank_last_25760, _weight_prev_25758, G, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_result_25764_in_dense_25786)
                    __active_result_25764_use_dense_25788 = glam_release!(__active_result_25764_use_dense_25788, glam_args)
                else
                    _push_pull_condition_25775 = glam_release!(_push_pull_condition_25775, glam_args)
                    __active_25759_stored_25795 = glam_nnz(_active_25759, __active_25759_nnz_count_25804, 0)
                    __G_T_25769_stored_25796 = glam_dimension_size(_G_T_25769, 1)
                    __active_result_25764_est_25797 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __active_result_25764_use_dense_25794 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    (__G_T_25769_stored_25772, __G_T_25776_stored_25777, __active_25759_alt_25801, __active_25759_in_dense_25803, __active_result_25764_alt_25784, __active_result_25764_use_dense_25794, _G_T_25769, _G_stored_25771, _active_25759, _active_result_25764, _new_rank_last_25760, _weight_prev_25758, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_6655ae1b064748569a5995eadabf0ffc(_G_T_25769, __active_25759_stored_25795, __G_T_25769_stored_25796, _active_25759, _active_result_25764, __G_T_25769_stored_25772, __G_T_25776_stored_25777, __active_25759_alt_25801, __active_25759_in_dense_25803, __active_result_25764_alt_25784, _G_stored_25771, _new_rank_last_25760, _weight_prev_25758, G, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_result_25764_est_25797, __active_result_25764_use_dense_25794)
                    __G_T_25769_stored_25796 = glam_release!(__G_T_25769_stored_25796, glam_args)
                    __active_25759_stored_25795 = glam_release!(__active_25759_stored_25795, glam_args)
                    __active_result_25764_est_25797 = glam_release!(__active_result_25764_est_25797, glam_args)
                    if __active_result_25764_use_dense_25794[]
                        _active_result_25764 = glam_release!(_active_result_25764, glam_args)
                        _active_result_25764 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_G_T_25769, 0), ))
                        __active_result_25764_nnz_count_25787 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        _short_circuit_26982 = Finch.ShortCircuitScalar{false, Bool}()
                        (__G_T_25769_stored_25772, __G_T_25776_stored_25777, __active_25759_alt_25801, __active_25759_in_dense_25803, __active_result_25764_alt_25784, _G_T_25769, _G_stored_25771, _active_25759, _active_result_25764, _new_rank_last_25760, _weight_prev_25758, G, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_result_25764_nnz_count_25787, ) = kernel_0c44b3e95f8848f69a2bfa767418cd81(_active_25759, _G_T_25769, __G_T_25769_stored_25772, __G_T_25776_stored_25777, __active_25759_alt_25801, __active_25759_in_dense_25803, __active_result_25764_alt_25784, _G_stored_25771, _new_rank_last_25760, _weight_prev_25758, G, degree, iter, max_iter, rank, teleport, tolerance, weight, _active_result_25764, __active_result_25764_nnz_count_25787, _short_circuit_26982, finch_size(_active_25759, 0), finch_size(_G_T_25769, 0))
                        __active_result_25764_use_dense_25794 = glam_release!(__active_result_25764_use_dense_25794, glam_args)
                        _short_circuit_26982 = glam_release!(_short_circuit_26982, glam_args)
                        __active_result_25764_stored_25798 = glam_nnz(_active_result_25764, __active_result_25764_nnz_count_25787, 0)
                        __active_result_25764_nnz_count_25787 = glam_release!(__active_result_25764_nnz_count_25787, glam_args)
                        __active_result_25764_use_dense_25794 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        __active_result_25764_to_sparse_25799 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (__G_T_25769_stored_25772, __G_T_25776_stored_25777, __active_25759_alt_25801, __active_25759_in_dense_25803, __active_result_25764_alt_25784, __active_result_25764_to_sparse_25799, __active_result_25764_use_dense_25794, _G_T_25769, _G_stored_25771, _active_25759, _active_result_25764, _new_rank_last_25760, _weight_prev_25758, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_25d0d970a80a49b99dd3cb70b897b7b6(__active_result_25764_stored_25798, _active_result_25764, __G_T_25769_stored_25772, __G_T_25776_stored_25777, __active_25759_alt_25801, __active_25759_in_dense_25803, __active_result_25764_alt_25784, _G_T_25769, _G_stored_25771, _active_25759, _new_rank_last_25760, _weight_prev_25758, G, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_result_25764_use_dense_25794, __active_result_25764_to_sparse_25799)
                        __active_result_25764_stored_25798 = glam_release!(__active_result_25764_stored_25798, glam_args)
                        if __active_result_25764_to_sparse_25799[]
                            __active_result_25764_to_sparse_25799 = glam_release!(__active_result_25764_to_sparse_25799, glam_args)
                            __active_result_25764_alt_25784 = glam_release!(__active_result_25764_alt_25784, glam_args)
                            __active_result_25764_alt_25784 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_active_result_25764, 0), ))
                            (__G_T_25769_stored_25772, __G_T_25776_stored_25777, __active_25759_alt_25801, __active_25759_in_dense_25803, __active_result_25764_alt_25784, __active_result_25764_use_dense_25794, _G_T_25769, _G_stored_25771, _active_25759, _active_result_25764, _new_rank_last_25760, _weight_prev_25758, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_0eaba8b2f6914b4eb8ac077f9dc8c3eb(_active_result_25764, __G_T_25769_stored_25772, __G_T_25776_stored_25777, __active_25759_alt_25801, __active_25759_in_dense_25803, __active_result_25764_use_dense_25794, _G_T_25769, _G_stored_25771, _active_25759, _new_rank_last_25760, _weight_prev_25758, G, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_result_25764_alt_25784, finch_size(_active_result_25764, 0))
                        else
                            __active_result_25764_to_sparse_25799 = glam_release!(__active_result_25764_to_sparse_25799, glam_args)
                        end
                    else
                        __active_result_25764_alt_25784 = glam_release!(__active_result_25764_alt_25784, glam_args)
                        __active_result_25764_alt_25784 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_G_T_25769, 0), ))
                        _short_circuit_27040 = Finch.ShortCircuitScalar{false, Bool}()
                        (__G_T_25769_stored_25772, __G_T_25776_stored_25777, __active_25759_alt_25801, __active_25759_in_dense_25803, __active_result_25764_alt_25784, __active_result_25764_use_dense_25794, _G_T_25769, _G_stored_25771, _active_25759, _active_result_25764, _new_rank_last_25760, _weight_prev_25758, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_224ffced521f438d806e6c0b1eb177d1(_active_25759, _G_T_25769, __G_T_25769_stored_25772, __G_T_25776_stored_25777, __active_25759_alt_25801, __active_25759_in_dense_25803, __active_result_25764_use_dense_25794, _G_stored_25771, _active_result_25764, _new_rank_last_25760, _weight_prev_25758, G, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_result_25764_alt_25784, _short_circuit_27040, finch_size(_active_25759, 0), finch_size(_G_T_25769, 0))
                        _short_circuit_27040 = glam_release!(_short_circuit_27040, glam_args)
                    end
                    __active_result_25764_in_dense_25786 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    (__G_T_25769_stored_25772, __G_T_25776_stored_25777, __active_25759_alt_25801, __active_25759_in_dense_25803, __active_result_25764_alt_25784, __active_result_25764_in_dense_25786, _G_T_25769, _G_stored_25771, _active_25759, _active_result_25764, _new_rank_last_25760, _weight_prev_25758, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_8f357efaaedf40729e1df3909c8e5cf4(__active_result_25764_use_dense_25794, __G_T_25769_stored_25772, __G_T_25776_stored_25777, __active_25759_alt_25801, __active_25759_in_dense_25803, __active_result_25764_alt_25784, _G_T_25769, _G_stored_25771, _active_25759, _active_result_25764, _new_rank_last_25760, _weight_prev_25758, G, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_result_25764_in_dense_25786)
                    __active_result_25764_use_dense_25794 = glam_release!(__active_result_25764_use_dense_25794, glam_args)
                end
            else
                __active_25759_use_dense_25805 = glam_release!(__active_25759_use_dense_25805, glam_args)
                (__G_T_25769_stored_25772, __G_T_25776_stored_25777, __active_25759_alt_25801, __active_25759_in_dense_25803, __active_result_25764_alt_25784, _G_T_25769, _G_stored_25771, _active_25759, _active_result_25764, _new_rank_last_25760, _weight_prev_25758, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_fa9d7f868d2c4cdaaa9fa2e5105776c6(__active_25759_alt_25801, weight, _weight_prev_25758, __G_T_25769_stored_25772, __G_T_25776_stored_25777, __active_25759_in_dense_25803, __active_result_25764_alt_25784, _G_T_25769, _G_stored_25771, _active_25759, _active_result_25764, _new_rank_last_25760, G, degree, iter, max_iter, rank, teleport, tolerance, finch_size(__active_25759_alt_25801, 0))
                __active_25759_stored_25770 = glam_dimension_size(__active_25759_alt_25801, 0)
                _push_pull_cost_25773 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _push_pull_cost_25774 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _push_pull_condition_25775 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                (__G_T_25769_stored_25772, __G_T_25776_stored_25777, __active_25759_alt_25801, __active_25759_in_dense_25803, __active_result_25764_alt_25784, _G_T_25769, _G_stored_25771, _active_25759, _active_result_25764, _new_rank_last_25760, _push_pull_condition_25775, _weight_prev_25758, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_8f619c6624d44110a5a12a95d6319b2b(__active_25759_stored_25770, G, _G_stored_25771, _G_T_25769, __G_T_25769_stored_25772, __active_25759_alt_25801, __G_T_25776_stored_25777, __active_25759_in_dense_25803, __active_result_25764_alt_25784, _active_25759, _active_result_25764, _new_rank_last_25760, _weight_prev_25758, degree, iter, max_iter, rank, teleport, tolerance, weight, _push_pull_cost_25773, _push_pull_cost_25774, _push_pull_condition_25775)
                __active_25759_stored_25770 = glam_release!(__active_25759_stored_25770, glam_args)
                _push_pull_cost_25773 = glam_release!(_push_pull_cost_25773, glam_args)
                _push_pull_cost_25774 = glam_release!(_push_pull_cost_25774, glam_args)
                if _push_pull_condition_25775[]
                    _push_pull_condition_25775 = glam_release!(_push_pull_condition_25775, glam_args)
                    __active_25759_stored_25789 = glam_dimension_size(__active_25759_alt_25801, 0)
                    _G_stored_25790 = glam_dimension_size(G, 1)
                    __active_result_25764_est_25791 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __active_result_25764_use_dense_25788 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    (__G_T_25769_stored_25772, __G_T_25776_stored_25777, __active_25759_alt_25801, __active_25759_in_dense_25803, __active_result_25764_alt_25784, __active_result_25764_use_dense_25788, _G_T_25769, _G_stored_25771, _active_25759, _active_result_25764, _new_rank_last_25760, _weight_prev_25758, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_912840f6d5da4f51b5403f9c3ae96ee2(__active_25759_stored_25789, G, _G_stored_25790, _active_result_25764, __G_T_25769_stored_25772, __G_T_25776_stored_25777, __active_25759_alt_25801, __active_25759_in_dense_25803, __active_result_25764_alt_25784, _G_T_25769, _G_stored_25771, _active_25759, _new_rank_last_25760, _weight_prev_25758, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_result_25764_est_25791, __active_result_25764_use_dense_25788)
                    __active_25759_stored_25789 = glam_release!(__active_25759_stored_25789, glam_args)
                    __active_result_25764_est_25791 = glam_release!(__active_result_25764_est_25791, glam_args)
                    _G_stored_25790 = glam_release!(_G_stored_25790, glam_args)
                    if __active_result_25764_use_dense_25788[]
                        _active_result_25764 = glam_release!(_active_result_25764, glam_args)
                        _active_result_25764 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(G, 1), ))
                        __active_result_25764_nnz_count_25787 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        (__G_T_25769_stored_25772, __G_T_25776_stored_25777, __active_25759_alt_25801, __active_25759_in_dense_25803, __active_result_25764_alt_25784, _G_T_25769, _G_stored_25771, _active_25759, _active_result_25764, _new_rank_last_25760, _weight_prev_25758, G, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_result_25764_nnz_count_25787, ) = kernel_80d5f04ef0444704ada6c7bdc8bfc805(__active_25759_alt_25801, G, __G_T_25769_stored_25772, __G_T_25776_stored_25777, __active_25759_in_dense_25803, __active_result_25764_alt_25784, _G_T_25769, _G_stored_25771, _active_25759, _new_rank_last_25760, _weight_prev_25758, degree, iter, max_iter, rank, teleport, tolerance, weight, _active_result_25764, __active_result_25764_nnz_count_25787, finch_size(__active_25759_alt_25801, 0), finch_size(G, 1))
                        __active_result_25764_use_dense_25788 = glam_release!(__active_result_25764_use_dense_25788, glam_args)
                        __active_result_25764_stored_25792 = glam_nnz(_active_result_25764, __active_result_25764_nnz_count_25787, 0)
                        __active_result_25764_nnz_count_25787 = glam_release!(__active_result_25764_nnz_count_25787, glam_args)
                        __active_result_25764_use_dense_25788 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        __active_result_25764_to_sparse_25793 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (__G_T_25769_stored_25772, __G_T_25776_stored_25777, __active_25759_alt_25801, __active_25759_in_dense_25803, __active_result_25764_alt_25784, __active_result_25764_to_sparse_25793, __active_result_25764_use_dense_25788, _G_T_25769, _G_stored_25771, _active_25759, _active_result_25764, _new_rank_last_25760, _weight_prev_25758, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_25d0d970a80a49b99dd3cb70b897b7b6(__active_result_25764_stored_25792, _active_result_25764, __G_T_25769_stored_25772, __G_T_25776_stored_25777, __active_25759_alt_25801, __active_25759_in_dense_25803, __active_result_25764_alt_25784, _G_T_25769, _G_stored_25771, _active_25759, _new_rank_last_25760, _weight_prev_25758, G, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_result_25764_use_dense_25788, __active_result_25764_to_sparse_25793)
                        __active_result_25764_stored_25792 = glam_release!(__active_result_25764_stored_25792, glam_args)
                        if __active_result_25764_to_sparse_25793[]
                            __active_result_25764_to_sparse_25793 = glam_release!(__active_result_25764_to_sparse_25793, glam_args)
                            __active_result_25764_alt_25784 = glam_release!(__active_result_25764_alt_25784, glam_args)
                            __active_result_25764_alt_25784 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_active_result_25764, 0), ))
                            (__G_T_25769_stored_25772, __G_T_25776_stored_25777, __active_25759_alt_25801, __active_25759_in_dense_25803, __active_result_25764_alt_25784, __active_result_25764_use_dense_25788, _G_T_25769, _G_stored_25771, _active_25759, _active_result_25764, _new_rank_last_25760, _weight_prev_25758, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_0eaba8b2f6914b4eb8ac077f9dc8c3eb(_active_result_25764, __G_T_25769_stored_25772, __G_T_25776_stored_25777, __active_25759_alt_25801, __active_25759_in_dense_25803, __active_result_25764_use_dense_25788, _G_T_25769, _G_stored_25771, _active_25759, _new_rank_last_25760, _weight_prev_25758, G, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_result_25764_alt_25784, finch_size(_active_result_25764, 0))
                        else
                            __active_result_25764_to_sparse_25793 = glam_release!(__active_result_25764_to_sparse_25793, glam_args)
                        end
                    else
                        __active_result_25764_alt_25784 = glam_release!(__active_result_25764_alt_25784, glam_args)
                        __active_result_25764_alt_25784 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(G, 1), ))
                        (__G_T_25769_stored_25772, __G_T_25776_stored_25777, __active_25759_alt_25801, __active_25759_in_dense_25803, __active_result_25764_alt_25784, __active_result_25764_use_dense_25788, _G_T_25769, _G_stored_25771, _active_25759, _active_result_25764, _new_rank_last_25760, _weight_prev_25758, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_85e691406b474046b6e2f5e13baadfb3(__active_25759_alt_25801, G, __G_T_25769_stored_25772, __G_T_25776_stored_25777, __active_25759_in_dense_25803, __active_result_25764_use_dense_25788, _G_T_25769, _G_stored_25771, _active_25759, _active_result_25764, _new_rank_last_25760, _weight_prev_25758, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_result_25764_alt_25784, finch_size(__active_25759_alt_25801, 0), finch_size(G, 1))
                    end
                    __active_result_25764_in_dense_25786 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    (__G_T_25769_stored_25772, __G_T_25776_stored_25777, __active_25759_alt_25801, __active_25759_in_dense_25803, __active_result_25764_alt_25784, __active_result_25764_in_dense_25786, _G_T_25769, _G_stored_25771, _active_25759, _active_result_25764, _new_rank_last_25760, _weight_prev_25758, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_8f357efaaedf40729e1df3909c8e5cf4(__active_result_25764_use_dense_25788, __G_T_25769_stored_25772, __G_T_25776_stored_25777, __active_25759_alt_25801, __active_25759_in_dense_25803, __active_result_25764_alt_25784, _G_T_25769, _G_stored_25771, _active_25759, _active_result_25764, _new_rank_last_25760, _weight_prev_25758, G, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_result_25764_in_dense_25786)
                    __active_result_25764_use_dense_25788 = glam_release!(__active_result_25764_use_dense_25788, glam_args)
                else
                    _push_pull_condition_25775 = glam_release!(_push_pull_condition_25775, glam_args)
                    __active_25759_stored_25795 = glam_dimension_size(__active_25759_alt_25801, 0)
                    __G_T_25769_stored_25796 = glam_dimension_size(_G_T_25769, 1)
                    __active_result_25764_est_25797 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __active_result_25764_use_dense_25794 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    (__G_T_25769_stored_25772, __G_T_25776_stored_25777, __active_25759_alt_25801, __active_25759_in_dense_25803, __active_result_25764_alt_25784, __active_result_25764_use_dense_25794, _G_T_25769, _G_stored_25771, _active_25759, _active_result_25764, _new_rank_last_25760, _weight_prev_25758, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_c1a5a4528b434e5eb5776252ba287ae5(_G_T_25769, __active_25759_stored_25795, __G_T_25769_stored_25796, __active_25759_alt_25801, _active_result_25764, __G_T_25769_stored_25772, __G_T_25776_stored_25777, __active_25759_in_dense_25803, __active_result_25764_alt_25784, _G_stored_25771, _active_25759, _new_rank_last_25760, _weight_prev_25758, G, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_result_25764_est_25797, __active_result_25764_use_dense_25794)
                    __G_T_25769_stored_25796 = glam_release!(__G_T_25769_stored_25796, glam_args)
                    __active_25759_stored_25795 = glam_release!(__active_25759_stored_25795, glam_args)
                    __active_result_25764_est_25797 = glam_release!(__active_result_25764_est_25797, glam_args)
                    if __active_result_25764_use_dense_25794[]
                        _active_result_25764 = glam_release!(_active_result_25764, glam_args)
                        _active_result_25764 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_G_T_25769, 0), ))
                        __active_result_25764_nnz_count_25787 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        _short_circuit_27718 = Finch.ShortCircuitScalar{false, Bool}()
                        (__G_T_25769_stored_25772, __G_T_25776_stored_25777, __active_25759_alt_25801, __active_25759_in_dense_25803, __active_result_25764_alt_25784, _G_T_25769, _G_stored_25771, _active_25759, _active_result_25764, _new_rank_last_25760, _weight_prev_25758, G, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_result_25764_nnz_count_25787, ) = kernel_30da7bece4b94135a917ce3691257589(__active_25759_alt_25801, _G_T_25769, __G_T_25769_stored_25772, __G_T_25776_stored_25777, __active_25759_in_dense_25803, __active_result_25764_alt_25784, _G_stored_25771, _active_25759, _new_rank_last_25760, _weight_prev_25758, G, degree, iter, max_iter, rank, teleport, tolerance, weight, _active_result_25764, __active_result_25764_nnz_count_25787, _short_circuit_27718, finch_size(__active_25759_alt_25801, 0), finch_size(_G_T_25769, 0))
                        __active_result_25764_use_dense_25794 = glam_release!(__active_result_25764_use_dense_25794, glam_args)
                        _short_circuit_27718 = glam_release!(_short_circuit_27718, glam_args)
                        __active_result_25764_stored_25798 = glam_nnz(_active_result_25764, __active_result_25764_nnz_count_25787, 0)
                        __active_result_25764_nnz_count_25787 = glam_release!(__active_result_25764_nnz_count_25787, glam_args)
                        __active_result_25764_use_dense_25794 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        __active_result_25764_to_sparse_25799 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (__G_T_25769_stored_25772, __G_T_25776_stored_25777, __active_25759_alt_25801, __active_25759_in_dense_25803, __active_result_25764_alt_25784, __active_result_25764_to_sparse_25799, __active_result_25764_use_dense_25794, _G_T_25769, _G_stored_25771, _active_25759, _active_result_25764, _new_rank_last_25760, _weight_prev_25758, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_25d0d970a80a49b99dd3cb70b897b7b6(__active_result_25764_stored_25798, _active_result_25764, __G_T_25769_stored_25772, __G_T_25776_stored_25777, __active_25759_alt_25801, __active_25759_in_dense_25803, __active_result_25764_alt_25784, _G_T_25769, _G_stored_25771, _active_25759, _new_rank_last_25760, _weight_prev_25758, G, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_result_25764_use_dense_25794, __active_result_25764_to_sparse_25799)
                        __active_result_25764_stored_25798 = glam_release!(__active_result_25764_stored_25798, glam_args)
                        if __active_result_25764_to_sparse_25799[]
                            __active_result_25764_to_sparse_25799 = glam_release!(__active_result_25764_to_sparse_25799, glam_args)
                            __active_result_25764_alt_25784 = glam_release!(__active_result_25764_alt_25784, glam_args)
                            __active_result_25764_alt_25784 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_active_result_25764, 0), ))
                            (__G_T_25769_stored_25772, __G_T_25776_stored_25777, __active_25759_alt_25801, __active_25759_in_dense_25803, __active_result_25764_alt_25784, __active_result_25764_use_dense_25794, _G_T_25769, _G_stored_25771, _active_25759, _active_result_25764, _new_rank_last_25760, _weight_prev_25758, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_0eaba8b2f6914b4eb8ac077f9dc8c3eb(_active_result_25764, __G_T_25769_stored_25772, __G_T_25776_stored_25777, __active_25759_alt_25801, __active_25759_in_dense_25803, __active_result_25764_use_dense_25794, _G_T_25769, _G_stored_25771, _active_25759, _new_rank_last_25760, _weight_prev_25758, G, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_result_25764_alt_25784, finch_size(_active_result_25764, 0))
                        else
                            __active_result_25764_to_sparse_25799 = glam_release!(__active_result_25764_to_sparse_25799, glam_args)
                        end
                    else
                        __active_result_25764_alt_25784 = glam_release!(__active_result_25764_alt_25784, glam_args)
                        __active_result_25764_alt_25784 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_G_T_25769, 0), ))
                        _short_circuit_27776 = Finch.ShortCircuitScalar{false, Bool}()
                        (__G_T_25769_stored_25772, __G_T_25776_stored_25777, __active_25759_alt_25801, __active_25759_in_dense_25803, __active_result_25764_alt_25784, __active_result_25764_use_dense_25794, _G_T_25769, _G_stored_25771, _active_25759, _active_result_25764, _new_rank_last_25760, _weight_prev_25758, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_e6d800e671684a6398f4a5f9ca9d43aa(__active_25759_alt_25801, _G_T_25769, __G_T_25769_stored_25772, __G_T_25776_stored_25777, __active_25759_in_dense_25803, __active_result_25764_use_dense_25794, _G_stored_25771, _active_25759, _active_result_25764, _new_rank_last_25760, _weight_prev_25758, G, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_result_25764_alt_25784, _short_circuit_27776, finch_size(__active_25759_alt_25801, 0), finch_size(_G_T_25769, 0))
                        _short_circuit_27776 = glam_release!(_short_circuit_27776, glam_args)
                    end
                    __active_result_25764_in_dense_25786 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    (__G_T_25769_stored_25772, __G_T_25776_stored_25777, __active_25759_alt_25801, __active_25759_in_dense_25803, __active_result_25764_alt_25784, __active_result_25764_in_dense_25786, _G_T_25769, _G_stored_25771, _active_25759, _active_result_25764, _new_rank_last_25760, _weight_prev_25758, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_8f357efaaedf40729e1df3909c8e5cf4(__active_result_25764_use_dense_25794, __G_T_25769_stored_25772, __G_T_25776_stored_25777, __active_25759_alt_25801, __active_25759_in_dense_25803, __active_result_25764_alt_25784, _G_T_25769, _G_stored_25771, _active_25759, _active_result_25764, _new_rank_last_25760, _weight_prev_25758, G, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_result_25764_in_dense_25786)
                    __active_result_25764_use_dense_25794 = glam_release!(__active_result_25764_use_dense_25794, glam_args)
                end
            end
            if __active_result_25764_in_dense_25786[]
                _weight_stored_25779 = glam_nnz(weight, _weight_nnz_count_25778, 0)
                _weight_nnz_count_25778 = glam_release!(_weight_nnz_count_25778, glam_args)
                _push_pull_cost_25781 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _push_pull_cost_25782 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _push_pull_condition_25783 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                (__G_T_25769_stored_25772, __G_T_25776_stored_25777, __active_25759_alt_25801, __active_25759_in_dense_25803, __active_result_25764_alt_25784, __active_result_25764_in_dense_25786, _G_T_25769, _G_stored_25771, _active_25759, _active_result_25764, _new_rank_last_25760, _push_pull_condition_25783, _weight_prev_25758, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_06e41487a1d740b5855d57b4053e087e(_active_result_25764, _G_T_25769, __G_T_25776_stored_25777, _weight_stored_25779, G, _G_stored_25771, __G_T_25769_stored_25772, __active_25759_alt_25801, __active_25759_in_dense_25803, __active_result_25764_alt_25784, __active_result_25764_in_dense_25786, _active_25759, _new_rank_last_25760, _weight_prev_25758, degree, iter, max_iter, rank, teleport, tolerance, weight, _push_pull_cost_25781, _push_pull_cost_25782, _push_pull_condition_25783)
                _push_pull_cost_25781 = glam_release!(_push_pull_cost_25781, glam_args)
                _push_pull_cost_25782 = glam_release!(_push_pull_cost_25782, glam_args)
                _weight_stored_25779 = glam_release!(_weight_stored_25779, glam_args)
                if _push_pull_condition_25783[]
                    _push_pull_condition_25783 = glam_release!(_push_pull_condition_25783, glam_args)
                    _new_rank_new_25761 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_active_result_25764, 0), ))
                    _short_circuit_28125 = Finch.ShortCircuitScalar{0.0, Float64}()
                    (__G_T_25769_stored_25772, __G_T_25776_stored_25777, __active_25759_alt_25801, __active_25759_in_dense_25803, __active_result_25764_alt_25784, __active_result_25764_in_dense_25786, _G_T_25769, _G_stored_25771, _active_25759, _active_result_25764, _new_rank_last_25760, _new_rank_new_25761, _weight_prev_25758, G, degree, iter, max_iter, rank, teleport, tolerance, ) = kernel_8e0619d6dc7b4aeab2a28adf9034601e(_active_result_25764, _G_T_25769, weight, __G_T_25769_stored_25772, __G_T_25776_stored_25777, __active_25759_alt_25801, __active_25759_in_dense_25803, __active_result_25764_alt_25784, __active_result_25764_in_dense_25786, _G_stored_25771, _active_25759, _new_rank_last_25760, _weight_prev_25758, G, degree, iter, max_iter, rank, teleport, tolerance, _new_rank_new_25761, _short_circuit_28125, finch_size(_active_result_25764, 0), finch_size(_G_T_25769, 1))
                    _short_circuit_28125 = glam_release!(_short_circuit_28125, glam_args)
                    weight = glam_release!(weight, glam_args)
                else
                    _push_pull_condition_25783 = glam_release!(_push_pull_condition_25783, glam_args)
                    _new_rank_new_25761 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_active_result_25764, 0), ))
                    (__G_T_25769_stored_25772, __G_T_25776_stored_25777, __active_25759_alt_25801, __active_25759_in_dense_25803, __active_result_25764_alt_25784, __active_result_25764_in_dense_25786, _G_T_25769, _G_stored_25771, _active_25759, _active_result_25764, _new_rank_last_25760, _new_rank_new_25761, _weight_prev_25758, G, degree, iter, max_iter, rank, teleport, tolerance, ) = kernel_bd82f7336c2d4f0faae5034090ad0c27(_active_result_25764, G, weight, __G_T_25769_stored_25772, __G_T_25776_stored_25777, __active_25759_alt_25801, __active_25759_in_dense_25803, __active_result_25764_alt_25784, __active_result_25764_in_dense_25786, _G_T_25769, _G_stored_25771, _active_25759, _new_rank_last_25760, _weight_prev_25758, degree, iter, max_iter, rank, teleport, tolerance, _new_rank_new_25761, finch_size(_active_result_25764, 0), finch_size(G, 0))
                    weight = glam_release!(weight, glam_args)
                end
                _new_rank_merged_25762 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_active_result_25764, 0), ))
                (__G_T_25769_stored_25772, __G_T_25776_stored_25777, __active_25759_alt_25801, __active_25759_in_dense_25803, __active_result_25764_alt_25784, __active_result_25764_in_dense_25786, _G_T_25769, _G_stored_25771, _active_25759, _active_result_25764, _new_rank_merged_25762, _weight_prev_25758, G, degree, iter, max_iter, rank, teleport, tolerance, ) = kernel_016c17d38db24b3482ef9a3aac64cf92(_active_result_25764, _new_rank_new_25761, _new_rank_last_25760, __G_T_25769_stored_25772, __G_T_25776_stored_25777, __active_25759_alt_25801, __active_25759_in_dense_25803, __active_result_25764_alt_25784, __active_result_25764_in_dense_25786, _G_T_25769, _G_stored_25771, _active_25759, _weight_prev_25758, G, degree, iter, max_iter, rank, teleport, tolerance, _new_rank_merged_25762, finch_size(_active_result_25764, 0))
                _new_rank_last_25760 = glam_release!(_new_rank_last_25760, glam_args)
                _new_rank_new_25761 = glam_release!(_new_rank_new_25761, glam_args)
            else
                ___active_result_25764_alt_25784_stored_25810 = glam_dimension_size(__active_result_25764_alt_25784, 0)
                _weight_stored_25779 = glam_nnz(weight, _weight_nnz_count_25778, 0)
                _weight_nnz_count_25778 = glam_release!(_weight_nnz_count_25778, glam_args)
                _push_pull_cost_25781 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _push_pull_cost_25782 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _push_pull_condition_25783 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                (__G_T_25769_stored_25772, __G_T_25776_stored_25777, __active_25759_alt_25801, __active_25759_in_dense_25803, __active_result_25764_alt_25784, __active_result_25764_in_dense_25786, _G_T_25769, _G_stored_25771, _active_25759, _active_result_25764, _new_rank_last_25760, _push_pull_condition_25783, _weight_prev_25758, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_4dfb005a691f4e07a2c61a3c4a10ec1b(___active_result_25764_alt_25784_stored_25810, _G_T_25769, __G_T_25776_stored_25777, _weight_stored_25779, G, _G_stored_25771, __G_T_25769_stored_25772, __active_25759_alt_25801, __active_25759_in_dense_25803, __active_result_25764_alt_25784, __active_result_25764_in_dense_25786, _active_25759, _active_result_25764, _new_rank_last_25760, _weight_prev_25758, degree, iter, max_iter, rank, teleport, tolerance, weight, _push_pull_cost_25781, _push_pull_cost_25782, _push_pull_condition_25783)
                ___active_result_25764_alt_25784_stored_25810 = glam_release!(___active_result_25764_alt_25784_stored_25810, glam_args)
                _push_pull_cost_25781 = glam_release!(_push_pull_cost_25781, glam_args)
                _push_pull_cost_25782 = glam_release!(_push_pull_cost_25782, glam_args)
                _weight_stored_25779 = glam_release!(_weight_stored_25779, glam_args)
                if _push_pull_condition_25783[]
                    _push_pull_condition_25783 = glam_release!(_push_pull_condition_25783, glam_args)
                    _new_rank_new_25761 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(__active_result_25764_alt_25784, 0), ))
                    _short_circuit_28364 = Finch.ShortCircuitScalar{0.0, Float64}()
                    (__G_T_25769_stored_25772, __G_T_25776_stored_25777, __active_25759_alt_25801, __active_25759_in_dense_25803, __active_result_25764_alt_25784, __active_result_25764_in_dense_25786, _G_T_25769, _G_stored_25771, _active_25759, _active_result_25764, _new_rank_last_25760, _new_rank_new_25761, _weight_prev_25758, G, degree, iter, max_iter, rank, teleport, tolerance, ) = kernel_e92e9e6f6e294b519d8cd2703d10b194(__active_result_25764_alt_25784, _G_T_25769, weight, __G_T_25769_stored_25772, __G_T_25776_stored_25777, __active_25759_alt_25801, __active_25759_in_dense_25803, __active_result_25764_in_dense_25786, _G_stored_25771, _active_25759, _active_result_25764, _new_rank_last_25760, _weight_prev_25758, G, degree, iter, max_iter, rank, teleport, tolerance, _new_rank_new_25761, _short_circuit_28364, finch_size(__active_result_25764_alt_25784, 0), finch_size(_G_T_25769, 1))
                    _short_circuit_28364 = glam_release!(_short_circuit_28364, glam_args)
                    weight = glam_release!(weight, glam_args)
                else
                    _push_pull_condition_25783 = glam_release!(_push_pull_condition_25783, glam_args)
                    _new_rank_new_25761 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(__active_result_25764_alt_25784, 0), ))
                    (__G_T_25769_stored_25772, __G_T_25776_stored_25777, __active_25759_alt_25801, __active_25759_in_dense_25803, __active_result_25764_alt_25784, __active_result_25764_in_dense_25786, _G_T_25769, _G_stored_25771, _active_25759, _active_result_25764, _new_rank_last_25760, _new_rank_new_25761, _weight_prev_25758, G, degree, iter, max_iter, rank, teleport, tolerance, ) = kernel_1907394fd2e74ba0acd39d3d8e5e5c79(__active_result_25764_alt_25784, G, weight, __G_T_25769_stored_25772, __G_T_25776_stored_25777, __active_25759_alt_25801, __active_25759_in_dense_25803, __active_result_25764_in_dense_25786, _G_T_25769, _G_stored_25771, _active_25759, _active_result_25764, _new_rank_last_25760, _weight_prev_25758, degree, iter, max_iter, rank, teleport, tolerance, _new_rank_new_25761, finch_size(__active_result_25764_alt_25784, 0), finch_size(G, 0))
                    weight = glam_release!(weight, glam_args)
                end
                _new_rank_merged_25762 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(__active_result_25764_alt_25784, 0), ))
                (__G_T_25769_stored_25772, __G_T_25776_stored_25777, __active_25759_alt_25801, __active_25759_in_dense_25803, __active_result_25764_alt_25784, __active_result_25764_in_dense_25786, _G_T_25769, _G_stored_25771, _active_25759, _active_result_25764, _new_rank_merged_25762, _weight_prev_25758, G, degree, iter, max_iter, rank, teleport, tolerance, ) = kernel_e8e6b96f4bc34cbfba5a71ead0a683c0(__active_result_25764_alt_25784, _new_rank_new_25761, _new_rank_last_25760, __G_T_25769_stored_25772, __G_T_25776_stored_25777, __active_25759_alt_25801, __active_25759_in_dense_25803, __active_result_25764_in_dense_25786, _G_T_25769, _G_stored_25771, _active_25759, _active_result_25764, _weight_prev_25758, G, degree, iter, max_iter, rank, teleport, tolerance, _new_rank_merged_25762, finch_size(__active_result_25764_alt_25784, 0))
                _new_rank_last_25760 = glam_release!(_new_rank_last_25760, glam_args)
                _new_rank_new_25761 = glam_release!(_new_rank_new_25761, glam_args)
            end
            _new_rank_last_25760 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_new_rank_merged_25762, 0), ))
            _new_rank_25750 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_new_rank_merged_25762, 0), ))
            rank_diff = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            _condition_25757 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            (__G_T_25769_stored_25772, __G_T_25776_stored_25777, __active_25759_alt_25801, __active_25759_in_dense_25803, __active_result_25764_alt_25784, __active_result_25764_in_dense_25786, _G_T_25769, _G_stored_25771, _active_25759, _active_result_25764, _condition_25757, _new_rank_25750, _new_rank_last_25760, _weight_prev_25758, G, degree, iter, max_iter, rank, teleport, tolerance, ) = kernel_32c8c050e39d4d9f94cb287fe027c28c(_new_rank_merged_25762, teleport, rank, iter, max_iter, tolerance, __G_T_25769_stored_25772, __G_T_25776_stored_25777, __active_25759_alt_25801, __active_25759_in_dense_25803, __active_result_25764_alt_25784, __active_result_25764_in_dense_25786, _G_T_25769, _G_stored_25771, _active_25759, _active_result_25764, _weight_prev_25758, G, degree, _new_rank_last_25760, _new_rank_25750, rank_diff, _condition_25757, finch_size(_new_rank_merged_25762, 0))
            _new_rank_merged_25762 = glam_release!(_new_rank_merged_25762, glam_args)
            rank_diff = glam_release!(rank_diff, glam_args)
        end
        _condition_25757 = glam_release!(_condition_25757, glam_args)
        __active_result_25764_in_alt_25800 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        (__active_25759_in_dense_25803, __active_result_25764_in_alt_25800, rank, ) = kernel_a63fbab221114c0296a5d50853b4326a(__active_result_25764_in_dense_25786, __active_25759_in_dense_25803, rank, __active_result_25764_in_alt_25800)
        __G_T_25769_stored_25772 = glam_release!(__G_T_25769_stored_25772, glam_args)
        __G_T_25776_stored_25777 = glam_release!(__G_T_25776_stored_25777, glam_args)
        __active_25759_alt_25801 = glam_release!(__active_25759_alt_25801, glam_args)
        __active_25759_nnz_count_25804 = glam_release!(__active_25759_nnz_count_25804, glam_args)
        __active_result_25764_alt_25784 = glam_release!(__active_result_25764_alt_25784, glam_args)
        __active_result_25764_in_dense_25786 = glam_release!(__active_result_25764_in_dense_25786, glam_args)
        _G_T_25769 = glam_release!(_G_T_25769, glam_args)
        _G_stored_25771 = glam_release!(_G_stored_25771, glam_args)
        _active_25759 = glam_release!(_active_25759, glam_args)
        _active_result_25764 = glam_release!(_active_result_25764, glam_args)
        _new_rank_25750 = glam_release!(_new_rank_25750, glam_args)
        _new_rank_last_25760 = glam_release!(_new_rank_last_25760, glam_args)
        _weight_prev_25758 = glam_release!(_weight_prev_25758, glam_args)
        degree = glam_release!(degree, glam_args)
        iter = glam_release!(iter, glam_args)
        teleport = glam_release!(teleport, glam_args)
        if __active_result_25764_in_alt_25800[]
            __active_result_25764_in_alt_25800 = glam_release!(__active_result_25764_in_alt_25800, glam_args)
        else
            __active_result_25764_in_alt_25800 = glam_release!(__active_result_25764_in_alt_25800, glam_args)
        end
        __active_25759_in_alt_25809 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        (__active_25759_in_alt_25809, rank, ) = kernel_2669c73db5b848e4b27b72308f77b1ad(__active_25759_in_dense_25803, rank, __active_25759_in_alt_25809)
        __active_25759_in_dense_25803 = glam_release!(__active_25759_in_dense_25803, glam_args)
        if __active_25759_in_alt_25809[]
            __active_25759_in_alt_25809 = glam_release!(__active_25759_in_alt_25809, glam_args)
        else
            __active_25759_in_alt_25809 = glam_release!(__active_25759_in_alt_25809, glam_args)
        end
        break
    end
    _condition_25757 = glam_release!(_condition_25757, glam_args)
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
